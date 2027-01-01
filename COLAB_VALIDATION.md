# Google Colab Operational Validation (`COLAB_VALIDATION.md`)

**Date:** 2026-12-31  
**Branch:** `cloud-migration`  
**Live Colab / Google Drive Access:** **Unavailable on this workstation** (requires interactive browser OAuth to Google Drive & Colab runtime).  
Therefore, **live cloud execution inside Google Colab is explicitly marked `NOT TESTED` / `BLOCKED`**.

---

## 1. Per-Notebook Static & Simulated Audit

| Notebook | JSON & AST | Google Drive Persistence | Data / Bundle Handling | GPU / CPU | Live Colab Execution |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `00_colab_diagnostic.ipynb` *(NEW)* | **PASS** | Detects `/content/drive/MyDrive` mount | Checks `kaggle_full_results_bundle.tar.gz` presence | Reports CPU, RAM, GPU, CUDA, TF32 | **NOT TESTED** |
| `01_colab_environment.ipynb` | **PASS** | `USE_DRIVE=True` → `/content/drive/MyDrive/neural_ode_symbolic` | Clones GitHub repo into `/content/neural_ode_symbolic` | Preserves Colab CUDA PyTorch via `requirements/colab.txt` | **NOT TESTED** |
| `02_data_preparation.ipynb` | **PASS** | Imports bundle from Drive into `imported_kaggle/` | Verifies SHA-256 `MANIFEST.json`; falls back to `datasets.json` download | CPU-only | **NOT TESTED** |
| `03_neural_ode_testing.ipynb` | **PASS** | Saves debug checkpoint to Drive/work_root | Synthetic mini-batch + `smoke_test.py --skip-pysr --skip-real` | `plan.device` (`cuda`/`cpu`) | **NOT TESTED** |
| `04_symbolic_distillation.ipynb` | **PASS** | Reads repo results | Runs `test_discrete_n.py` and inspects Pancreas equations | CPU-only | **NOT TESTED** |
| `05_results_analysis.ipynb` *(FIXED)* | **PASS** | Reads `imported_kaggle/` automatically if present | Passes explicit `--dirs` / `--real` / `--synth` / `--toggle` to `checks/` | CPU-only | **NOT TESTED** |
| `06_visualization.ipynb` *(FIXED)* | **PASS** | Writes PNG/PDF to Drive `figures_article/` | Reads `imported_kaggle/` automatically if present (`make_figures.py`) | CPU-only | **NOT TESTED** |\n| `07_cpu_gpu_replay.ipynb` *(NEW; chatgpt-audit branch)* | **JSON VALID; PYTHON AST NOT YET EXECUTED** | Saves logs, JSON metrics and manifest under Drive `cpu_gpu_replay_seed0/` | Finds persisted Drive `prepared.npz` or audit_inputs fallback; pinned SHA-256; isolated CPU/CUDA clones | Explicit `cpu` then `cuda` | **NOT TESTED** |

### Bug Fixed During Mission 2 Audit
- **`05_results_analysis.ipynb` & `06_visualization.ipynb`:** Previously hardcoded reads from `paths.repo_root/.../results/`, ignoring any Kaggle bundle imported by `02_data_preparation.ipynb` into `paths.work_root / "imported_kaggle"`. **Fixed:** both notebooks now auto-select `imported_kaggle/` when present (without modifying tracked repository files) and fall back to repository results otherwise.

---

## 2. Live Colab Validation Protocol (To Execute in Browser)

1. Open [https://colab.research.google.com](https://colab.research.google.com) → **GitHub** tab → `https://github.com/cheikhmouilah/neural_ode_symbolic` → branch `cloud-migration`.
2. Run `notebooks/colab/00_colab_diagnostic.ipynb`:
   - Authorize Google Drive mount when prompted (`USE_DRIVE = True`).
   - Confirm `logs/colab_diagnostic_report.json` is persisted on Drive.
   - Check `Core Python dependencies` (note: if `numba`/`numpy`/`pandas` version warning appears after `pip install`, do **Runtime → Restart session** once).
3. Test `Runtime → Change runtime type → T4 GPU`, re-run `00_colab_diagnostic.ipynb`, verify `CUDA GPU compute` reports `PASS` and inspect `tf32_cudnn` / `tf32_matmul`.
4. Run `02_data_preparation.ipynb` with a Kaggle bundle placed at `MyDrive/neural_ode_symbolic/bundles/kaggle_full_results_bundle.tar.gz`.
5. Run `03_neural_ode_testing.ipynb` → confirm checkpoint resume & smoke tests pass.
6. Run `05_results_analysis.ipynb` and `06_visualization.ipynb` → confirm tables & figures render inline and are stored on Drive.

---

## 3. Summary Status Matrix

| Validation Item | Status | Evidence / Reason |
| :--- | :---: | :--- |
| All 8 Colab notebooks JSON structure | **PASS** | JSON parsed; replay code-cell AST still requires execution of the updated test suite |
| Simulated bundle import + SHA-256 + `verify_results --strict` on imported dir | **PASS** | Validated by `tests/test_operational_validation.py` |
| Auto-detection of `imported_kaggle/` in Colab 05 & 06 | **PASS** | Fixed & AST-validated |
| Live Google Drive OAuth mount & persistence | **NOT TESTED** | Requires interactive Google account |
| Live Colab T4 GPU runtime execution | **BLOCKED** | No GPU / no Colab access locally |
| Live Colab dependency conflict check (`numpy`/`pandas`/`scvelo`) | **NOT TESTED** | Requires live Colab session |
