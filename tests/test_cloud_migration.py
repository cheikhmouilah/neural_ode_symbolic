#!/usr/bin/env python3
"""Systematic technical validation & numerical equivalence test suite for cloud migration.

Verifies:
1. All cloud_core & scientific modules import cleanly.
2. Portable path resolution works across local / kaggle / colab / oci profiles.
3. Resource detection & CUDA fallback work cleanly.
4. Checkpointing & mid-training resumption match uninterrupted runs numerically
   across all 4 Neural ODE trainers (toggle float64, real_node float32, synth rk4, coupled u/s).
5. Bundle export, import, and SHA-256 tamper detection work cleanly.
6. Real prepared.npz dataset loads and runs cleanly through real_node & real_identify.
7. All 15 Kaggle & Colab notebooks parse as valid nbformat v4.5 JSON with valid Python syntax.
"""

from __future__ import annotations

import ast
import json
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


def run_test(name: str, fn):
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


def t_imports():
    import cloud_core
    import real_data, real_node, real_identify, real_dyn, coupled_us_system, perturb_seq_benchmark
    import synth_system, synth_methods
    import toggle, guards, node, identify
    return "all 13 modules imported cleanly"


def t_paths_and_configs():
    from cloud_core import get_paths, load_platform_config
    with tempfile.TemporaryDirectory() as td:
        for plat in ("local", "kaggle", "colab", "oci"):
            p = get_paths(platform=plat, repo_root=ROOT, work_root=Path(td) / plat, create=True)
            cfg = load_platform_config(plat, p)
            assert p.data_dir.exists() and p.checkpoints_dir.exists() and p.logs_dir.exists()
            assert cfg["platform"] == plat
    return "local/kaggle/colab/oci profiles verified"


def t_resources_and_device_fallback():
    from cloud_core import detect_hardware, build_resource_plan, resolve_device
    hw = detect_hardware(ROOT)
    assert hw.cpu_count >= 1 and hw.disk_free_gb > 0
    dev_auto = resolve_device("auto")
    dev_cpu = resolve_device("cpu")
    dev_cuda_fallback = resolve_device("cuda")
    assert dev_cpu == "cpu"
    if not hw.cuda_available:
        assert dev_auto == "cpu" and dev_cuda_fallback == "cpu"
    plan = build_resource_plan(hw, platform_name="oci")
    assert plan.workers >= 1
    return f"cpu={hw.cpu_count}, ram_avail={hw.ram_available_gb}GB, cuda={hw.cuda_available}, fallback={dev_cuda_fallback}"


def t_resume_real_node():
    import real_node
    rng = np.random.default_rng(7)
    Z = rng.uniform(0, 1, size=(100, 8)).astype(np.float32)
    V = (-0.4 * Z + 0.1).astype(np.float32)
    W = np.ones(100, dtype=np.float32)
    tr, va = np.arange(70), np.arange(70, 100)
    cfg = dict(hidden=32, lr=0.003, epochs=30, patience=100, lam_reg=0.001, reg_type="magnitude", train_subsample=0.8)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "real_node.pt"
        f_full, i_full = real_node.train_vel_node(Z, V, W, tr, va, cfg, seed=0, device="cpu", log=lambda _: None)
        cfg_half = dict(cfg, epochs=15)
        real_node.train_vel_node(Z, V, W, tr, va, cfg_half, seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=False, log=lambda _: None)
        assert ckpt.exists()
        f_res, i_res = real_node.train_vel_node(Z, V, W, tr, va, cfg, seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=True, log=lambda _: None)
        diff = float(np.max(np.abs(real_node.field_np(f_full, Z) - real_node.field_np(f_res, Z))))
        val_diff = abs(i_full["best_val"] - i_res["best_val"])
        assert diff < 1e-6 and val_diff < 1e-6, f"diff={diff}, val_diff={val_diff}"
    return f"max_field_diff={diff:.2e}, best_val_diff={val_diff:.2e}"


def t_resume_synth_traj():
    import synth_system, synth_methods
    eqs = synth_system.gen_system(3, 0)
    cfg = dict(n_traj=12, n_times=6, horizon=1.0, sigma_rel=0.02, dropout=0.0, time_mode="true", pseudo_gamma=1.0, ic_mode="full")
    D = synth_system.make_data(eqs, cfg, 1000)
    X, t = D["X"], D["t_obs"]
    ncfg = dict(hidden=16, lr=0.003, epochs=20, lam_reg=1e-4, step_size=0.1, adjoint=False)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "synth.pt"
        f_full, i_full = synth_methods.train_traj_node(X[:8], X[8:], t, ncfg, seed=0, device="cpu")
        synth_methods.train_traj_node(X[:8], X[8:], t, dict(ncfg, epochs=10), seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=False)
        f_res, i_res = synth_methods.train_traj_node(X[:8], X[8:], t, ncfg, seed=0, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=True)
        diff = float(np.max(np.abs(synth_methods.field_np(f_full, X[:, 0]) - synth_methods.field_np(f_res, X[:, 0]))))
        assert diff < 1e-6, f"diff={diff}"
    return f"max_field_diff={diff:.2e}, best_val_diff={abs(i_full['best_val'] - i_res['best_val']):.2e}"


def t_resume_toggle_float64():
    import toggle, node
    t = np.linspace(0, 1.0, 11)
    _, X, _ = toggle.make_dataset(0, 10, t, 0.0, 4.0)
    cfg = dict(hidden=16, solver="dopri5", rtol=1e-6, atol=1e-8, lr=0.003, lr_decay=0.997, curriculum_points=[6, 11], iters_per_stage=[6, 6], velocity_weight=0.0)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "toggle.pt"
        f_full, i_full = node.train_node(t, X[:7], X[7:], cfg, seed=0, log=lambda _: None, device="cpu")
        # Save checkpoint partway through stage 0 via curriculum copy? Test stage 0 complete -> stage 1 resume
        cfg_s0 = dict(cfg, curriculum_points=[6], iters_per_stage=[6])
        node.train_node(t, X[:7], X[7:], cfg_s0, seed=0, log=lambda _: None, device="cpu", checkpoint_path=ckpt, checkpoint_every=3, resume=False)
        f_res, i_res = node.train_node(t, X[:7], X[7:], cfg, seed=0, log=lambda _: None, device="cpu", checkpoint_path=ckpt, checkpoint_every=3, resume=True)
        diff = float(np.max(np.abs(node.field_np(f_full, X[:, 0]) - node.field_np(f_res, X[:, 0]))))
        assert next(f_full.parameters()).dtype == np.float64 or str(next(f_full.parameters()).dtype) == "torch.float64"
        assert diff < 1e-10, f"diff={diff}"
    return f"dtype=float64, max_field_diff={diff:.2e}, best_val_diff={abs(i_full['best_val'] - i_res['best_val']):.2e}"


def t_resume_coupled_us():
    import coupled_us_system
    rng = np.random.default_rng(3)
    U = rng.uniform(0, 1, (60, 8)).astype(np.float32)
    S = rng.uniform(0, 1, (60, 8)).astype(np.float32)
    V = (U - S).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "coupled.pt"
        _, i_full = coupled_us_system.train_coupled_us_node(U, S, V, {"hidden": 16}, seed=0, epochs=20, device="cpu")
        coupled_us_system.train_coupled_us_node(U, S, V, {"hidden": 16}, seed=0, epochs=10, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=False)
        _, i_res = coupled_us_system.train_coupled_us_node(U, S, V, {"hidden": 16}, seed=0, epochs=20, device="cpu", checkpoint_path=ckpt, checkpoint_every=5, resume=True)
        diff = float(np.max(np.abs(i_full["beta"] - i_res["beta"])))
        assert diff < 1e-6, f"beta diff={diff}"
    return f"max_beta_diff={diff:.2e}, best_loss_diff={abs(i_full['best_loss'] - i_res['best_loss']):.2e}"


def t_bundle_sync_and_tamper():
    from cloud_core import export_bundle, import_bundle, verify_manifest
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "src"
        src.mkdir()
        (src / "a.json").write_text('{"score": 0.95}', encoding="utf-8")
        (src / "b.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        (src / "skip.h5ad").write_bytes(b"BIGDATA")
        bundle = td_p / "test_bundle.tar.gz"
        _, manifest = export_bundle([src], bundle, base_dir=td_p, exclude_globs=["*.h5ad"])
        assert manifest["n_files"] == 2
        dest = td_p / "dest"
        res = import_bundle(bundle, dest, verify=True)
        assert res["ok"] is True and res["n_checked"] == 2
        assert not (dest / "src" / "skip.h5ad").exists()
        # Tamper detection test
        (dest / "src" / "a.json").write_text('{"score": 0.99}', encoding="utf-8")
        bad = verify_manifest(dest)
        assert bad["ok"] is False and "src/a.json" in bad["mismatched"]
    return "export/import ok, .h5ad excluded, tamper detected"


def t_real_prepared_load_and_run():
    from cloud_core import resolve_dataset, get_paths
    import real_data, real_node
    p = get_paths()
    prep = resolve_dataset("prepared.npz", paths=p)
    assert prep is not None, "prepared.npz not found"
    P = real_data.load_prepared(str(prep))
    cfg = json.loads((ROOT / "real_data" / "configs" / "real_pancreas.json").read_text(encoding="utf-8"))
    mini_cfg = dict(cfg["node"], epochs=5, patience=5)
    tr, va = [np.where(P["split"] == k)[0] for k in (0, 1)]
    f, info = real_node.train_vel_node(P["Z"], P["V"], P["w"], tr, va, mini_cfg, seed=0, device="cpu", log=lambda _: None)
    F = real_node.field_np(f, P["Z"])
    assert F.shape == P["V"].shape and np.isfinite(F).all()
    return f"loaded {prep.name} ({P['n_cells']} cells), 5-epoch val={info['best_val']:.4f}"


def t_notebooks_valid():
    nbs = sorted((ROOT / "notebooks").rglob("*.ipynb"))
    assert len(nbs) == 15, f"Expected 15 notebooks, found {len(nbs)}"
    code_cells = 0
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 2
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"{nb_path.name}:{cell.get('id', '?')}")
                code_cells += 1
    return f"15 notebooks, {code_cells} code cells AST-valid"


def main() -> int:
    run_test("Module imports (cloud_core + chains A/C/D)", t_imports)
    run_test("Portable paths & platform configs (4 platforms)", t_paths_and_configs)
    run_test("Hardware detection & CUDA fallback", t_resources_and_device_fallback)
    run_test("Checkpoint & exact resume: real_node (float32)", t_resume_real_node)
    run_test("Checkpoint & exact resume: synth traj_node (rk4)", t_resume_synth_traj)
    run_test("Checkpoint & exact resume: toggle node (float64 dopri5)", t_resume_toggle_float64)
    run_test("Checkpoint & exact resume: coupled (u,s) node", t_resume_coupled_us)
    run_test("Bundle export/import & SHA-256 tamper detection", t_bundle_sync_and_tamper)
    run_test("Real Pancreas prepared.npz load & mini-train", t_real_prepared_load_and_run)
    run_test("All 15 Kaggle/Colab notebooks JSON + AST validation", t_notebooks_valid)

    passed = sum(1 for r in results if r["status"] == "PASS")
    total = len(results)
    out_file = ROOT / "tests" / "cloud_migration_test_report.json"
    out_file.write_text(json.dumps({"passed": passed, "total": total, "results": results}, indent=2), encoding="utf-8")
    print(f"\n=== CLOUD MIGRATION VALIDATION: {passed}/{total} PASSED ===")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
