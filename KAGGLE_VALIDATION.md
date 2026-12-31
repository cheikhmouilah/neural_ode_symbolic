# Kaggle Operational Validation (`KAGGLE_VALIDATION.md`)

**Date:** 2026-12-31  
**Branch:** `cloud-migration`  
**Kaggle CLI / Live Account Access:** **Unavailable on this workstation** (`kaggle` CLI not installed, no API credentials provided).  
Therefore, **live cloud execution inside Kaggle Web UI is explicitly marked `NOT TESTED` / `BLOCKED`** — never claimed as passed.

---

## 1. Per-Notebook Static & Simulated Audit

| Notebook | JSON & AST | Dependencies | Data Handling | GPU / CUDA | Checkpoints / Resume | Live Kaggle Execution |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| `00_kaggle_diagnostic.ipynb` *(NEW)* | **PASS** | Non-destructive check (`requirements/kaggle.txt` + optional PySR) | Checks `/kaggle/input` mount | Reports GPU, VRAM, CUDA, `tf32_cudnn`, `tf32_matmul` | Runs 12-ep CPU resume equivalence test | **NOT TESTED** |
| `01_environment_setup.ipynb` | **PASS** | Installs `requirements/kaggle.txt` (preserves Kaggle CUDA PyTorch) | Creates `/kaggle/working/neural_ode_outputs` | Auto-detects `cuda`/`cpu` + tensor matmul check | Saves `logs/kaggle_env_snapshot.json` | **NOT TESTED** |
| `02_data_preparation.ipynb` *(FIXED)* | **PASS** | Uses `requirements/kaggle.txt` | Uses `ensure_all_datasets()` + **fixed** per-dataset `--data-dir` so `/kaggle/input/<ds>/` is reused | CPU-only (`scVelo` + `sklearn` BallTree) | Saves compact `prepared*.npz` (< 2 MB) | **NOT TESTED** |
| `03_neural_ode_training.ipynb` | **PASS** | `real_node.train_vel_node` (`float32`) | Loads `prepared.npz` | `device=plan.device`, optional CPU vs CUDA benchmark | Atomic `latest.pt` + `RESUME=True` | **NOT TESTED** |
| `04_experimental_campaigns.ipynb` | **PASS** | `run_everything.py`, `run_phase1_dropout.py`, `lambda_sweep`, `misspec` | Preserves `PREREGISTRATION.json` checks | Passes `NEURAL_ODE_DEVICE` to subprocesses | Job-level skip-if-done + exports `.tar.gz` bundle | **NOT TESTED** |
| `05_symbolic_distillation.ipynb` | **PASS** | `real_identify` + `NearestNeighbors` | Loads `prepared.npz` & `latest.pt` | Runs `field_np` on model device; SciPy on CPU | Saves `<run_id>_distilled.json` | **NOT TESTED** |
| `06_evaluation_and_results.ipynb` | **PASS** | `checks/` + `make_figures.py` + `bundle_cli.py` | Audits & exports repo results + checkpoints | CPU-only | Exports SHA-256 `kaggle_full_results_bundle.tar.gz` | **NOT TESTED** |

### Bug Fixed During Mission 2 Audit
- **`02_data_preparation.ipynb`:** Previously always passed `--data-dir str(paths.data_dir)` to `run_real.py`, which would ignore an attached `/kaggle/input/<dataset>/` file and re-download from GitHub. **Fixed:** now resolves `--data-dir` to `str(Path(resolved[ds_key]).parent)` for each dataset.
- **`cloud_core/sync.py`:** Previously raised `ValueError` when bundling files from outside `repo_root` (such as `/kaggle/working/neural_ode_outputs/checkpoints/`). **Fixed:** collision-free `external/<parent>/<name>` mapping in both `build_manifest()` and `export_bundle()`.

---

## 2. Live Kaggle Validation Protocol (To Execute in Browser)

Once `cloud-migration` is pushed to GitHub (see `CLOUD_VALIDATION_REPORT.md` §5):

1. Open [https://www.kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook**.
2. In **Session Options**:
   - **Internet:** `ON`
   - **Accelerator:** `GPU T4 x2` (for tests 00, 01, 03) — switch to `None (CPU)` for 02, 04, 05, 06 to preserve GPU quota.
   - **Persistence:** `Variables and Files`.
3. Run in exact order:
   1. `00_kaggle_diagnostic.ipynb` → confirm `kaggle_diagnostic_report.json` shows `PASS` on CUDA, deps, `prereg.py verify`, and resume test.
   2. `01_environment_setup.ipynb` → confirm no PyTorch CUDA downgrade occurs.
   3. `02_data_preparation.ipynb` → confirm SHA-256 passes for Pancreas and Dentate Gyrus and `prepared*.npz` are written.
   4. `03_neural_ode_training.ipynb` → record `kaggle_device_benchmark.json` (**real CPU vs CUDA timing & cosine diff**).
   5. `04_experimental_campaigns.ipynb` with `CAMPAIGN="synthetic"`, `DRY_RUN=True` first (verify 85 jobs listed), then `DRY_RUN=False` on a subset or full campaign.
   6. `05_symbolic_distillation.ipynb` → verify distilled equations & fidelity JSON.
   7. `06_evaluation_and_results.ipynb` → download `kaggle_full_results_bundle.tar.gz` and upload to Google Drive for Colab verification.

---

## 3. Summary Status Matrix

| Validation Item | Status | Evidence / Reason |
| :--- | :---: | :--- |
| All 7 Kaggle notebooks JSON + Python AST syntax | **PASS** | Validated by `tests/test_cloud_migration.py` |
| Simulated `/kaggle/input` nested dataset discovery | **PASS** | Validated by `tests/test_operational_validation.py` |
| External checkpoint bundle export (`work_root` + `repo_root`) | **PASS** | Fixed in `cloud_core/sync.py` and re-verified |
| Live Kaggle Web UI import & execution | **NOT TESTED** | No Kaggle access/credentials on this host |
| Live Kaggle T4 / P100 CUDA compatibility & benchmark | **BLOCKED** | No GPU / no Kaggle access locally |
| Live Kaggle 12h session Save Version persistence | **NOT TESTED** | Requires live Kaggle session |
