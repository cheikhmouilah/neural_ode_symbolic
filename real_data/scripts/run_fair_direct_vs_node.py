#!/usr/bin/env python3
"""Post-hoc matched comparison: direct Hill, Neural ODE, small MLP and linear baselines.

Run from the repository root after prepared.npz exists. This is not a
preregistered experiment; all result JSON files are tagged POST_HOC.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve()
REAL_ROOT = HERE.parents[1]
REPO_ROOT = REAL_ROOT.parent
sys.path.insert(0, str(REAL_ROOT / "src"))
from real_data import load_prepared
from real_node import train_vel_node, field_np
from real_identify import build_candidates, select_structure, predict_all, describe

def cosine(a, b, eps=1e-9):
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    keep = (na > eps) & (nb > eps)
    if not np.any(keep): return 0.0
    x = np.sum(a[keep] * b[keep], axis=1) / (na[keep] * nb[keep])
    return float(np.mean(x[np.isfinite(x)]))

def nrmse(a, b):
    span = float(np.max(b) - np.min(b))
    return float(np.sqrt(np.mean((a-b)**2)) / span) if span > 0 else float("nan")

def linear_predict(Z, V, W, fit, test, weighted):
    A = np.column_stack((Z[fit], np.ones(len(fit))))
    y = V[fit]
    if weighted:
        sw = np.sqrt(np.clip(W[fit], 0, None))[:, None]
        A, y = A * sw, y * sw
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return np.column_stack((Z[test], np.ones(len(test)))) @ coef

def fit_hill(Zf, Vf, Zv, Vv, Wf, Wv, lib, genes, seed):
    rng = np.random.default_rng(seed)
    cand = build_candidates(Zf, lib["K_grid"], lib["n_grid"])
    models, info = [], []
    for i in range(Zf.shape[1]):
        chosen, pareto = select_structure(
            Zf, Vf[:, i], Zv, Vv[:, i], i, lib, rng, cand=cand,
            weights_train=Wf, weights_val=Wv)
        models.append(chosen["model"])
        info.append({"omega": int(chosen["omega"]),
                     "validation_mse": float(chosen["mse_val"]),
                     "candidate_count": len(pareto)})
    return models, {"equations": describe(models, genes), "per_gene": info}

def sample_df(Ztrain, rng, cfg):
    M, k = int(cfg["M"]), int(cfg["knn"])
    nn = NearestNeighbors(n_neighbors=k+1).fit(Ztrain)
    kth = nn.kneighbors(Ztrain)[0][:, -1]
    threshold = float(np.quantile(kth, cfg["reject_quantile"]))
    half = M // 2
    observed = Ztrain[rng.choice(len(Ztrain), half, replace=True)]
    idx = rng.choice(len(Ztrain), M, replace=True)
    scale = float(cfg["jitter_frac"]) * kth[idx] / np.sqrt(Ztrain.shape[1])
    jitter = Ztrain[idx] + rng.normal(size=(M, Ztrain.shape[1])) * scale[:, None]
    jitter = np.maximum(jitter, 0.0)
    keep = nn.kneighbors(jitter, n_neighbors=1)[0][:, 0] <= threshold
    extra = jitter[keep][:M-half]
    return np.vstack((observed, extra)), {
        "observed_samples": int(len(observed)), "jittered_kept": int(len(extra)),
        "jittered_rejected": int((~keep).sum()), "reject_threshold": threshold}

def run_one(seed, cfg, P, cfg_sha, device, small_hidden):
    t0 = time.time()
    Z, V, W = np.asarray(P["Z"], float), np.asarray(P["V"], float), np.asarray(P["w"], float).reshape(-1)
    genes = [str(g) for g in P["genes"]]
    split = np.asarray(P["split"])
    tr, va, te = [np.where(split == q)[0] for q in (0, 1, 2)]
    fraction = float(cfg["node"].get("train_subsample", 0.8))
    rng = np.random.default_rng(seed)
    fit = np.asarray(rng.choice(tr, max(1, int(fraction*len(tr))), replace=False), dtype=int)
    fit_hash = hashlib.sha256(np.asarray(fit, dtype="<i8").tobytes()).hexdigest()
    node_cfg = dict(cfg["node"]); node_cfg["train_subsample"] = 1.0
    f64, i64 = train_vel_node(Z, V, W, fit, va, node_cfg, seed,
        lam_reg=float(cfg["node"]["lam_reg"]), device=device,
        log=lambda x: print(f"[{seed}/64] {x}", flush=True))
    F64 = field_np(f64, Z)
    small_cfg = dict(node_cfg); small_cfg["hidden"] = int(small_hidden)
    fsmall, ism = train_vel_node(Z, V, W, fit, va, small_cfg, seed,
        lam_reg=float(cfg["node"]["lam_reg"]), device=device,
        log=lambda x: print(f"[{seed}/{small_hidden}] {x}", flush=True))
    Fsmall = field_np(fsmall, Z)

    # Both direct-Hill versions use the same fit indices, external validation
    # cells and untouched test cells as the neural models.
    direct_u, info_du = fit_hill(Z[fit], V[fit], Z[va], V[va], None, None,
                                  cfg["library"], genes, seed+1000)
    direct_w, info_dw = fit_hill(Z[fit], V[fit], Z[va], V[va], W[fit], W[va],
                                  cfg["library"], genes, seed+2000)
    Fu, Fw = predict_all(direct_u, Z[te]), predict_all(direct_w, Z[te])

    # Distil the 64-unit neural field using the existing supported-state recipe.
    d_rng = np.random.default_rng(seed+3000)
    Zdf, df_info = sample_df(Z[fit], d_rng, cfg["distillation"])
    Fdf = field_np(f64, Zdf)
    perm = d_rng.permutation(len(Zdf))
    nval = int(float(cfg["distillation"]["val_fraction"]) * len(Zdf))
    dval, dfit = perm[:nval], perm[nval:]
    distilled, info_dist = fit_hill(Zdf[dfit], Fdf[dfit], Zdf[dval], Fdf[dval],
                                     None, None, cfg["library"], genes, seed+4000)
    Fdist = predict_all(distilled, Z[te])

    lu = linear_predict(Z, V, W, fit, te, False)
    lw = linear_predict(Z, V, W, fit, te, True)
    return {
      "protocol": "posthoc_matched_fit_validation_test_v1",
      "status": "POST_HOC_NOT_PREREGISTERED",
      "seed": int(seed), "config_sha256": cfg_sha, "fit_indices_sha256": fit_hash,
      "partition_sizes": {"original_train": len(tr), "common_fit": len(fit),
                          "common_validation": len(va), "common_test": len(te)},
      "validation": "same external Voronoi-block validation cells for every supervised method",
      "test": "same untouched Voronoi-block test cells for every method",
      "metrics": {
        "neural_ode_hidden64": {"test_cosine": cosine(F64[te], V[te]), "test_nrmse": nrmse(F64[te], V[te]), "training": i64},
        f"neural_mlp_hidden{small_hidden}": {"test_cosine": cosine(Fsmall[te], V[te]), "test_nrmse": nrmse(Fsmall[te], V[te]), "training": ism},
        "linear_unweighted": {"test_cosine": cosine(lu, V[te]), "test_nrmse": nrmse(lu, V[te])},
        "linear_confidence_weighted": {"test_cosine": cosine(lw, V[te]), "test_nrmse": nrmse(lw, V[te])},
        "direct_hill_unweighted": {"test_cosine": cosine(Fu, V[te]), "test_nrmse": nrmse(Fu, V[te]), "fit": info_du},
        "direct_hill_confidence_weighted": {"test_cosine": cosine(Fw, V[te]), "test_nrmse": nrmse(Fw, V[te]), "fit": info_dw},
        "neural64_then_hill_distillation": {"test_cosine": cosine(Fdist, V[te]),
          "test_cosine_vs_neural64": cosine(Fdist, F64[te]), "test_nrmse": nrmse(Fdist, V[te]),
          "support_sampling": df_info, "fit": info_dist}
      },
      "warning": "Post-hoc experiment. It does not remove dependence between scVelo velocity targets and the spliced state, and does not establish biological causality.",
      "seconds_total": float(time.time()-t0)
    }

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="real_pancreas.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--tag", default="fair_v1")
    ap.add_argument("--device", default=None)
    ap.add_argument("--small-hidden", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.device is not None and args.device.lower().startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but torch.cuda.is_available() is False; select a GPU runtime or use --device cpu.")
    if args.small_hidden < 1:
        raise SystemExit("--small-hidden must be a positive integer.")
    cfg_path = REAL_ROOT / "configs" / args.config
    cfg_bytes = cfg_path.read_bytes()
    cfg = json.loads(cfg_bytes)
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    if cfg.get("state", {}).get("space", "gene") != "gene":
        raise ValueError("Matched comparison currently supports gene space only.")
    out_dir = REAL_ROOT / "results" / "real"
    prepared = out_dir / cfg.get("data", {}).get("prepared_name", "prepared.npz")
    if not prepared.exists():
        raise FileNotFoundError(f"{prepared} missing; run official preparation first.")
    P = load_prepared(str(prepared))
    seeds = args.seeds if args.seeds is not None else cfg.get("stability", {}).get("seeds", [0,1,2,3,4])
    print(f"Config={cfg_path}; data={prepared}; device={args.device or 'auto'}; seeds={seeds}")
    for seed in seeds:
        output = out_dir / f"{args.tag}_{Path(args.config).stem}_seed{seed}.json"
        if output.exists() and not args.force:
            print(f"[skip] {output}"); continue
        result = run_one(seed, cfg, P, cfg_sha, args.device, args.small_hidden)
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp.replace(output)
        print(f"[saved] {output} | NODE64={result['metrics']['neural_ode_hidden64']['test_cosine']:.3f} "
              f"direct-Hill={result['metrics']['direct_hill_unweighted']['test_cosine']:.3f}", flush=True)

if __name__ == "__main__":
    main()
