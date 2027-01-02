#!/usr/bin/env python3
"""Audit and summarize the five-seed post-hoc matched direct-Hill/Neural-ODE run."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np

METHODS = [
    "linear_unweighted",
    "linear_confidence_weighted",
    "neural_ode_hidden64",
    "neural_mlp_hidden16",
    "direct_hill_unweighted",
    "direct_hill_confidence_weighted",
    "neural64_then_hill_distillation",
]
PRIMARY_PAIRS = [
    ("direct_hill_unweighted", "neural_ode_hidden64"),
    ("direct_hill_confidence_weighted", "neural_ode_hidden64"),
    ("neural_mlp_hidden16", "neural_ode_hidden64"),
    ("neural64_then_hill_distillation", "neural_ode_hidden64"),
    ("linear_unweighted", "neural_ode_hidden64"),
    ("linear_confidence_weighted", "neural_ode_hidden64"),
    ("direct_hill_confidence_weighted", "direct_hill_unweighted"),
]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="real_data/results/real")
    ap.add_argument("--tag", default="fair_v1")
    ap.add_argument("--config", default="real_pancreas")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4])
    args = ap.parse_args()
    root = Path(args.results_dir)
    files = [root / f"{args.tag}_{args.config}_seed{s}.json" for s in args.seeds]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise SystemExit("Missing result files:\n" + "\n".join(missing))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if [r.get("seed") for r in rows] != args.seeds:
        raise SystemExit(f"Seed order/mismatch: {[r.get('seed') for r in rows]}")
    if any(r.get("status") != "POST_HOC_NOT_PREREGISTERED" for r in rows):
        raise SystemExit("Unexpected status: every run must be explicitly tagged POST_HOC_NOT_PREREGISTERED.")
    if len({r.get("config_sha256") for r in rows}) != 1:
        raise SystemExit("Configuration SHA-256 mismatch across seeds.")
    for r in rows:
        sizes = (r.get("n_fit_common"), r.get("n_validation_common"), r.get("n_test_common"))
        if any(x is None or int(x) <= 0 for x in sizes):
            raise SystemExit(f"Invalid common split sizes in seed {r['seed']}: {sizes}")
        metrics = r.get("metrics", {})
        absent = [m for m in METHODS if m not in metrics]
        if absent:
            raise SystemExit(f"Seed {r['seed']} missing methods: {absent}")
        for name in METHODS:
            for key in ("test_cosine_vs_scvelo", "test_nrmse_vs_scvelo"):
                v = metrics[name].get(key)
                if not isinstance(v, (float,int)) or not math.isfinite(float(v)):
                    raise SystemExit(f"Non-finite/missing metric: seed={r['seed']} {name}.{key}={v}")
    print("AUDIT: PASS")
    print(f"status: {rows[0]['status']}")
    print(f"config_sha256: {rows[0]['config_sha256']}")
    print("common split sizes (fit / validation / test):",
          rows[0]["n_fit_common"], rows[0]["n_validation_common"], rows[0]["n_test_common"])
    print("\nMean ± population SD across seeds")
    print("| Method | Test cosine | Test NRMSE |")
    print("|---|---:|---:|")
    values={}
    for name in METHODS:
        c=np.array([r["metrics"][name]["test_cosine_vs_scvelo"] for r in rows],float)
        e=np.array([r["metrics"][name]["test_nrmse_vs_scvelo"] for r in rows],float)
        values[name]=c
        print(f"| {name} | {c.mean():.4f} ± {c.std(ddof=0):.4f} | {e.mean():.4f} ± {e.std(ddof=0):.4f} |")
    print("\nPaired differences in test cosine (first method minus second; descriptive only)")
    print("| Comparison | Mean difference | Population SD | Per-seed differences |")
    print("|---|---:|---:|---|")
    for a,b in PRIMARY_PAIRS:
        delta=values[a]-values[b]
        print(f"| {a} − {b} | {delta.mean():+.4f} | {delta.std(ddof=0):.4f} | {', '.join(f'{x:+.4f}' for x in delta)} |")
    print("\nCAUTION: five-seed descriptive audit only. This is a post-hoc experiment, not preregistered; "
          "do not infer statistical significance or biological causality from these summaries.")

if __name__ == "__main__":
    main()
