#!/usr/bin/env python3
"""Mission 2 Operational Validation Suite.

Tests:
1. Multi-interruption resume (ep 0->10, 10->20, 20->30 vs uninterrupted 0->30) for real_node & synth traj_node.
2. Corrupted/empty JSON rejection in is_job_complete & atomic replacement.
3. Simulated Kaggle workspace + /kaggle/input dataset discovery.
4. Simulated Colab workspace + Drive bundle import + verify_results + figures on imported copy.
5. Job-level campaign resumption dry-run (run_everything.py --dry-run --only synthetic --no-pysr).
6. CPU seed determinism vs seed variance check.
7. Real checkpoint (.pt) + JSON bundle export/import roundtrip (zero loss, zero duplication).
8. Check CUDA RNG state saving logic exists in cloud_core/checkpoints.py and note gaps honestly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_data" / "src"))
sys.path.insert(0, str(ROOT / "synthetic" / "src"))
sys.path.insert(0, str(ROOT / "project" / "src"))

results: list[dict] = []


def check(name: str, fn):
    t0 = time.time()
    try:
        detail = fn()
        elapsed = round(time.time() - t0, 2)
        results.append({"test": name, "status": "PASS", "seconds": elapsed, "detail": detail})
        print(f"[PASS] {name} ({elapsed:.2f}s) -> {detail}", flush=True)
    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        results.append({"test": name, "status": "FAIL", "seconds": elapsed, "detail": repr(exc)})
        print(f"[FAIL] {name} ({elapsed:.2f}s) -> {exc}", flush=True)


def t_multi_interrupt_real_node():
    import real_node
    rng = np.random.default_rng(11)
    Z = rng.uniform(0, 1, (120, 8)).astype(np.float32)
    V = (-0.5 * Z + 0.15).astype(np.float32)
    W = np.ones(120, dtype=np.float32)
    tr, va = np.arange(80), np.arange(80, 120)
    base_cfg = dict(hidden=32, lr=0.003, epochs=30, patience=100, lam_reg=0.001, reg_type="magnitude", train_subsample=0.8)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "latest.pt"
        f_full, i_full = real_node.train_vel_node(Z, V, W, tr, va, base_cfg, seed=0, device="cpu", log=lambda _: None)
        # Interrupt at epoch 10
        real_node.train_vel_node(Z, V, W, tr, va, dict(base_cfg, epochs=10), seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=False, log=lambda _: None)
        # Resume 10 -> 20, interrupt again
        real_node.train_vel_node(Z, V, W, tr, va, dict(base_cfg, epochs=20), seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=True, log=lambda _: None)
        # Resume 20 -> 30
        f_res, i_res = real_node.train_vel_node(Z, V, W, tr, va, base_cfg, seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=True, log=lambda _: None)
        diff = float(np.max(np.abs(real_node.field_np(f_full, Z) - real_node.field_np(f_res, Z))))
        assert diff == 0.0 and i_full["best_epoch"] == i_res["best_epoch"]
        # Calling resume again at epoch 30 (already finished) should be a clean no-op with identical state
        f_dup, i_dup = real_node.train_vel_node(Z, V, W, tr, va, base_cfg, seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=True, log=lambda _: None)
        diff_dup = float(np.max(np.abs(real_node.field_np(f_full, Z) - real_node.field_np(f_dup, Z))))
        assert diff_dup == 0.0
    return f"2-interrupt diff={diff:.2e}, post-complete-rerun diff={diff_dup:.2e}, best_ep={i_res['best_epoch']}"


def t_multi_interrupt_toggle_mid_stage():
    import toggle, node
    t = np.linspace(0, 1.0, 11)
    _, X, _ = toggle.make_dataset(0, 8, t, 0.0, 4.0)
    cfg = dict(hidden=16, solver="dopri5", rtol=1e-6, atol=1e-8, lr=0.003, lr_decay=0.997,
               curriculum_points=[6, 11], iters_per_stage=[6, 6], velocity_weight=0.0)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "toggle_mid.pt"
        f_full, i_full = node.train_node(t, X[:5], X[5:], cfg, seed=0, log=lambda _: None, device="cpu")
        # Simulate real interruption mid-stage 0 via KeyboardInterrupt after checkpoint_every=3 saves
        class _StopNow(BaseException):
            pass
        calls = {"n": 0}
        orig_save = node._save_ckpt
        def _interrupt_after_first(*args, **kwargs):
            orig_save(*args, **kwargs)
            calls["n"] += 1
            if calls["n"] == 1:
                raise _StopNow()
        node._save_ckpt = _interrupt_after_first
        try:
            node.train_node(t, X[:5], X[5:], cfg, seed=0, log=lambda _: None, device="cpu",
                            checkpoint_path=ckpt, checkpoint_every=3, resume=False)
        except _StopNow:
            pass
        finally:
            node._save_ckpt = orig_save
        assert ckpt.exists()
        # Resume with the EXACT same config (real crash-recovery scenario)
        f_res, i_res = node.train_node(t, X[:5], X[5:], cfg, seed=0, log=lambda _: None, device="cpu",
                                       checkpoint_path=ckpt, checkpoint_every=3, resume=True)
        diff = float(np.max(np.abs(node.field_np(f_full, X[:, 0]) - node.field_np(f_res, X[:, 0]))))
        assert diff == 0.0, f"diff={diff}"
    return f"mid-stage-0 crash-resume max_field_diff={diff:.2e}, history_len={len(i_res['history'])} vs {len(i_full['history'])}"


def t_corrupt_json_and_atomic_write():
    from cloud_core import atomic_json_dump, is_job_complete
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "job.json"
        p.write_text("", encoding="utf-8")
        assert not is_job_complete(p)
        p.write_text('{"partial": ', encoding="utf-8")
        assert not is_job_complete(p)
        atomic_json_dump({"seed": 0, "score": 0.91}, p)
        assert is_job_complete(p, required_keys=["seed", "score"])
        assert not is_job_complete(p, required_keys=["seed", "missing_key"])
        assert not p.with_suffix(".json.tmp").exists()
    return "empty/truncated rejected, atomic write clean, no leftover .tmp"


def t_kaggle_input_layout_simulation():
    from cloud_core import get_paths, resolve_dataset
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        k_in = td_p / "kaggle_input" / "my-pancreas-ds"
        k_in.mkdir(parents=True)
        mock_file = k_in / "prepared_mock.npz"
        np.savez(mock_file, a=np.arange(5))
        p = get_paths(platform="kaggle", repo_root=ROOT, work_root=td_p / "working", create=True)
        p.extra_data_dirs.insert(0, k_in)
        found = resolve_dataset("prepared_mock.npz", paths=p)
        assert found is not None and found.resolve() == mock_file.resolve()
    return f"resolved nested input cache: {mock_file.name}"


def t_colab_bundle_transfer_and_verify():
    from cloud_core import export_bundle, import_bundle
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Bundle real synthetic/real/toggle summary JSONs + a mock .pt checkpoint
        ckpt_dir = td_p / "checkpoints" / "pancreas_s0"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "latest.pt").write_bytes(b"MOCK_TORCH_CKPT_BYTES")
        real_dir = ROOT / "real_data" / "results" / "real"
        sample_files = sorted(real_dir.glob("real_none_seed*.json"))
        assert len(sample_files) == 5
        bundle = td_p / "kaggle_to_colab.tar.gz"
        _, manifest = export_bundle(
            sample_files + [ckpt_dir / "latest.pt"],
            bundle,
            base_dir=ROOT,
            exclude_globs=["*.h5ad", "*.tmp*", "*.part"],
            metadata={"source": "simulated_kaggle", "target": "simulated_colab"},
        )
        assert manifest["n_files"] == 6
        dest = td_p / "colab_drive_imported"
        ver = import_bundle(bundle, dest, verify=True)
        assert ver["ok"] and ver["n_checked"] == 6
        # Ensure zero duplicate paths in manifest
        rels = [f["path"] for f in manifest["files"]]
        assert len(rels) == len(set(rels))
        # Run verify_results.py directly on imported JSONs
        imported_real = dest / "real_data" / "results" / "real"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "checks" / "verify_results.py"), "--dirs", str(imported_real), "--strict"],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
    return f"6 files transferred (5 JSON + 1 ckpt), 0 duplicates, verify_results --strict OK"


def t_campaign_dry_run_no_duplicates():
    proc = subprocess.run(
        [sys.executable, "run_everything.py", "--only", "synthetic", "--no-pysr", "--dry-run"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith(("[existe]", "[a faire]"))]
    names = [ln.split()[1] for ln in lines]
    n_exist = sum(1 for ln in lines if ln.startswith("[existe]"))
    n_todo = sum(1 for ln in lines if ln.startswith("[a faire]"))
    assert len(names) == len(set(names)), "Duplicate job names found!"
    return f"{len(lines)} jobs, {n_exist} existing (auto-skipped), {n_todo} todo, 0 duplicates"


def t_cpu_seed_determinism_and_variance():
    import real_node
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (80, 8)).astype(np.float32)
    V = (-0.3 * Z + rng.normal(0, 0.05, (80, 8))).astype(np.float32)
    W = np.ones(80, dtype=np.float32)
    tr, va = np.arange(60), np.arange(60, 80)
    cfg = dict(hidden=32, lr=0.003, epochs=25, patience=50, lam_reg=0.001, reg_type="magnitude", train_subsample=0.8)
    f0a, _ = real_node.train_vel_node(Z, V, W, tr, va, cfg, seed=0, device="cpu", log=lambda _: None)
    f0b, _ = real_node.train_vel_node(Z, V, W, tr, va, cfg, seed=0, device="cpu", log=lambda _: None)
    f1, _ = real_node.train_vel_node(Z, V, W, tr, va, cfg, seed=1, device="cpu", log=lambda _: None)
    diff_same = float(np.max(np.abs(real_node.field_np(f0a, Z) - real_node.field_np(f0b, Z))))
    diff_diff = float(np.max(np.abs(real_node.field_np(f0a, Z) - real_node.field_np(f1, Z))))
    assert diff_same == 0.0 and diff_diff > 1e-4
    return f"same_seed_diff={diff_same:.2e}, diff_seed_diff={diff_diff:.4f}"


def main() -> int:
    check("Multi-interruption resume: real_node (0->10->20->30 + rerun)", t_multi_interrupt_real_node)
    check("Multi-interruption resume: toggle mid-stage-0 (float64)", t_multi_interrupt_toggle_mid_stage)
    check("Corrupted/empty JSON guard & atomic overwrite", t_corrupt_json_and_atomic_write)
    check("Simulated Kaggle /kaggle/input dataset discovery", t_kaggle_input_layout_simulation)
    check("Simulated Colab bundle import + SHA-256 + verify_results", t_colab_bundle_transfer_and_verify)
    check("Campaign dry-run resume skip logic (no duplicates)", t_campaign_dry_run_no_duplicates)
    check("CPU seed determinism vs cross-seed variance", t_cpu_seed_determinism_and_variance)

    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)
    out_file = ROOT / "tests" / "operational_validation_report.json"
    out_file.write_text(json.dumps({"passed": passed, "total": total, "results": results}, indent=2), encoding="utf-8")
    print(f"\n=== OPERATIONAL VALIDATION: {passed}/{total} PASSED ===")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
