# Cloud Operational Validation Report (`CLOUD_VALIDATION_REPORT.md`)

**Date:** 2026-12-31  
**Branch:** `cloud-migration` (clean, backed up via `backup/pre-cloud-migration` + tag `pre-cloud-migration`)  
**Remote GitHub:** **NOT modified** (no `git push` performed)

Companion reports:
- [`KAGGLE_VALIDATION.md`](KAGGLE_VALIDATION.md)
- [`COLAB_VALIDATION.md`](COLAB_VALIDATION.md)
- [`JULIA_PYSR_COMPATIBILITY.md`](JULIA_PYSR_COMPATIBILITY.md)
- [`CLOUD_REPRODUCIBILITY_REPORT.md`](CLOUD_REPRODUCIBILITY_REPORT.md)

---

## 1. Bugs Discovered & Fixed During Mission 2 Operational Audit

All 4 bugs below were discovered by real automated testing and static audit, then fixed without altering any scientific equation, hyperparameter, or pre-registered config:

1. **`cloud_core/sync.py` (CRITICAL):** `build_manifest()` crashed with `ValueError` when bundling files located outside `repo_root` (such as Kaggle/Colab checkpoints under `/kaggle/working/neural_ode_outputs/checkpoints/`). **Fixed:** collision-free `_archive_path()` maps external files to `external/<parent>/<name>` consistently in both `build_manifest()` and `export_bundle()`.
2. **`notebooks/kaggle/02_data_preparation.ipynb`:** Always passed `--data-dir str(paths.data_dir)`, ignoring attached `/kaggle/input/<dataset>/` files. **Fixed:** now passes each resolved dataset's actual parent directory.
3. **`notebooks/colab/05_results_analysis.ipynb` & `06_visualization.ipynb`:** Hardcoded reads from `paths.repo_root/.../results/`, ignoring Kaggle bundles imported into `paths.work_root / "imported_kaggle"`. **Fixed:** auto-detects `imported_kaggle/` and forwards explicit `--dirs`/`--real-dir`/`--synth-dir`/`--toggle` flags.
4. **`cloud_core/checkpoints.py`:** `load_training_state()` now also restores `cuda_rng_state_all` when running on CUDA.

### New Diagnostic Notebooks Added
- `notebooks/kaggle/00_kaggle_diagnostic.ipynb` (outputs `logs/kaggle_diagnostic_report.json`)
- `notebooks/colab/00_colab_diagnostic.ipynb` (outputs `logs/colab_diagnostic_report.json`)

*(Total validated notebooks in the original cloud-migration audit: **14 notebooks, 46 code cells**. The additional `notebooks/colab/07_cpu_gpu_replay.ipynb` is a new diagnostic notebook on `chatgpt-audit`; it has not yet been executed in live Colab..)*

---

## 2. Master Validation Matrix (`PASS` / `FAIL` / `NOT TESTED` / `BLOCKED`)

| Category | Test / Verification | Status | Evidence / Reason |
| :--- | :--- | :---: | :--- |
| **Core & Imports** | All 13 core modules import cleanly (no global dtype clash) | **PASS** | `tests/test_cloud_migration.py` |
| **Paths & Configs** | `local`, `kaggle`, `colab`, `oci` path profiles & configs | **PASS** | `tests/test_cloud_migration.py` |
| **Hardware & Fallback** | CPU/RAM/disk detection & graceful `cuda` → `cpu` fallback | **PASS** | `cpu=8`, `cuda=False`, fallback=`cpu` |
| **Notebooks** | All 15 Kaggle & Colab notebooks JSON + Python AST (46 existing code cells; new replay notebook added after the original static audit) | **PASS** | `tests/test_cloud_migration.py` |
| **Multi-Interrupt Resume** | `real_node` `0→10→20→30` + post-complete rerun | **PASS** | `diff=0.00e+00`, `best_ep=29` |
| **Mid-Stage Crash Resume** | `toggle node` (`float64 dopri5`) mid-stage-0 crash & resume | **PASS** | `diff=0.00e+00`, `history_len=1 vs 1` |
| **Trainer Resume (all 4)** | `real_node`, `synth traj_node`, `toggle node`, `coupled (u,s)` | **PASS** | `0.00e+00` on all 4 trainers |
| **Corrupt/Truncated Guard** | Empty/partial JSON rejected; atomic write leaves no `.tmp` | **PASS** | `tests/test_operational_validation.py` |
| **Campaign Skip Logic** | `run_everything.py --only synthetic --no-pysr --dry-run` | **PASS** | `85 jobs, 85 existing, 0 todo, 0 duplicates` |
| **Bundle Sync (Kaggle→Colab)** | Mixed `repo_root` JSONs + external `.pt` checkpoint + SHA-256 + `verify_results --strict` | **PASS** | `6 files, 0 duplicates, tamper detected` |
| **Kaggle Input Mock** | Nested `/kaggle/input/<ds>/prepared_mock.npz` lookup | **PASS** | `tests/test_operational_validation.py` |
| **Reference Equivalence** | Pancreas E15.5 seed 0 (600 ep) vs stored `real_none_seed0.json` | **PASS** | `cos_test`, `cos_val`, `best_val`: **`0.00e+00`** |
| **Seed Determinism** | Same seed vs different seed on CPU | **PASS** | `same=0.00e+00`, `diff=0.1789` |
| **Julia / PySR Local** | `pysr 2.7.2` + managed Julia `1.11`, 2× deterministic search | **PASS** | `identical_eq=True`, `loss_diff=0.00e+00` (38.25 s) |
| **Repo Integrity** | `verify_results.py --strict`, `consistency.py`, `prereg.py verify` | **PASS** | `183/183 OK`, `15/15 OK`, prereg compliant |
| **Live Kaggle Execution** | Real Kaggle Web UI notebook run | **NOT TESTED** | No Kaggle CLI or credentials on host |
| **Live Kaggle GPU/CUDA** | T4 / P100 CUDA runtime & benchmark | **BLOCKED** | No NVIDIA GPU / no Kaggle access locally |
| **Live Google Colab Execution** | Real Colab Web UI + Drive OAuth mount | **NOT TESTED** | Requires interactive Google OAuth |
| **Live Colab GPU/CUDA** | T4 CUDA runtime & TF32 check | **BLOCKED** | No GPU / no Colab access locally |
| **Live PySR on Kaggle/Colab** | Julia install + search in cloud session | **NOT TESTED** | Requires live Kaggle/Colab session |
| **Docker / OCI Deployment** | Container build & Always Free VM run | **BLOCKED** | `docker` not installed locally; no cloud resources provisioned |

---

## 3. Operational Readiness Verdict

- **Local Scientific & Software Integrity:** **100% VERIFIED** (`10/10` cloud migration tests + `7/7` operational validation tests + `0.00e+00` Pancreas seed 0 equivalence + `0.00e+00` PySR determinism + `183/183` JSON audit).
- **Cloud Readiness (Code, Notebooks, Bundles, Guides):** **READY FOR LIVE USER EXECUTION** on Kaggle and Google Colab.
- **No Paid Spend / No Unverified Claims:** All live cloud steps remain `NOT TESTED` / `BLOCKED` until executed interactively. The new `07_cpu_gpu_replay.ipynb` is a diagnostic protocol only and has not produced CPU/GPU results.

---

## 4. Exact Instructions to Publish `cloud-migration` to GitHub (Manual)

No push has been performed. When you authorize publishing the branch:

```powershell
# 1. Verify you are on the clean cloud-migration branch
git status
git branch -a

# 2. Push ONLY the new branch (keeps main & remote history untouched)
git push -u origin cloud-migration
```

After pushing:
- Open `notebooks/kaggle/00_kaggle_diagnostic.ipynb` in Kaggle (or import from GitHub) to run the live Kaggle check.
- Open `notebooks/colab/00_colab_diagnostic.ipynb` in Google Colab (GitHub tab → branch `cloud-migration`) to run the live Colab check.
- Once both live diagnostics report `PASS`, you may optionally merge `cloud-migration` into `main` via a GitHub Pull Request and switch `REPO_BRANCH` to `"main"`.
