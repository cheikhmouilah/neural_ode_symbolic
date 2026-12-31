# Cloud Migration Report (`MIGRATION_REPORT.md`)

**Date:** 2026-12-31  
**Working Branch:** `cloud-migration`  
**Backup Branch & Tag:** `backup/pre-cloud-migration` / tag `pre-cloud-migration`  
**Remote Repository:** **NOT modified** (no `git push` performed without explicit authorization)

---

## 1. Scientific Integrity Statement

No scientific equation, neural network architecture, loss function, optimizer, solver, tolerance, random seed, Hill library grid, discrete stoichiometry set ($n \in \{1, 2, 4\}$), Voronoi split, or pre-registered threshold was altered.

Verification: `git diff -- project/configs real_data/configs synthetic/configs PREREGISTRATION.json` is **empty**. All 183 stored JSON results remain intact and pass strict verification.

---

## 2. Problems Detected During Audit

Full details are documented in [`AUDIT_REPORT.md`](AUDIT_REPORT.md). Summary of key findings:

1. **Restrictive dependency pins (`requirements.txt`):** Tied to local Python 3.14 (`torch>=2.14`, `numpy>=2.4`, `pandas>=3.0`, `scipy>=1.17`), incompatible with standard Kaggle/Colab/OCI Python 3.10–3.12 CUDA environments.
2. **Windows-hardcoded paths:**
   - `run_phase1_dropout.py` and `run_phase2_erythroid.py` hardcoded `.venv\Scripts\python.exe`.
   - `test_improvements.py` hardcoded `r"c:\neural_ode_symbolic\real_data\results\real"`.
3. **Latent runtime bugs:**
   - `run_phase2_erythroid.py` passed `--dataset erythroid` to `run_real_erythroid.py`, which did not define `--dataset` (and previously ignored `--seed`).
   - `run_advanced_benchmarks.py` checked `if gname in hill_models:` where `hill_models` is a `list[dict]`, so the transcription nullcline curve was never plotted. It also used relative paths and passed `a.var['highly_variable']` instead of the `tmp.copy()` `log1p` pattern used by `real_data.py`.
4. **No GPU/CUDA abstraction:** All four Neural ODE modules (`project/src/node.py`, `real_data/src/real_node.py`, `synthetic/src/synth_methods.py`, `real_data/src/coupled_us_system.py`) were hardcoded to CPU tensors.
5. **Global dtype side effect:** `project/src/node.py` called `torch.set_default_dtype(torch.float64)` at import time, causing `Float vs Double` crashes when imported in the same Python process/notebook as `float32` modules (`real_node`, `synth_methods`, `coupled_us_system`). *(Caught directly by our automated validation suite!)*
6. **No mid-training checkpoints/resumption:** Interruption during a session previously lost all in-progress epochs for the running seed.
7. **No portable bundle transfer:** No SHA-256-verified archive mechanism existed for syncing results/checkpoints between Kaggle, Colab, OCI, and local storage without committing large binaries to Git.

---

## 3. Modifications & Additions Performed

### 3.1 Shared Portable Core (`cloud_core/`)
- `cloud_core/paths.py` — `pathlib`-based `ProjectPaths`, auto-detects `local`, `kaggle`, `colab`, `oci` (supports `/kaggle/input`, Google Drive mount, env overrides).
- `cloud_core/resources.py` — Hardware profiler (`CPU`, `RAM` via `psutil` or `/proc/meminfo` / Windows API fallback, `disk`, `PyTorch`, `CUDA`, `GPU VRAM`), `resolve_device("auto"|"cpu"|"cuda")`, and `build_resource_plan()` (never mutates scientific hyperparameters).
- `cloud_core/checkpoints.py` — Atomic writes (`json`, `npz`, `torch.save` via `.tmp` + `os.replace`), `CheckpointManager`, `is_job_complete()`.
- `cloud_core/config.py` — Platform config loader + git commit helper.
- `cloud_core/logging_utils.py` — Dual text + JSONL structured logger & deterministic `run_id` generator.
- `cloud_core/sync.py` — `.tar.gz` bundle export/import with `MANIFEST.json` SHA-256 verification and path-traversal protection.
- `cloud_core/data_manager.py` — Multi-location dataset resolver + atomic download with SHA-256 verification.
- `cloud_core/runner.py` — Subprocess wrapper with env pinning, logging, and skip-if-done.

### 3.2 Minimal Backwards-Compatible Edits to Existing Modules
| File | Change | Scientific Impact |
| :--- | :--- | :--- |
| `project/src/node.py` | Optional `device`, `checkpoint_path`, `checkpoint_every`, `resume`; explicit `dtype=torch.float64` on `nn.Linear` instead of global `torch.set_default_dtype` | **None** (`0.00e+00` diff on resume test; RNG stream preserved) |
| `real_data/src/real_node.py` | Optional `device`, `checkpoint_path`, `checkpoint_every`, `resume`; explicit `dtype=torch.float32` on model init | **None** (`0.00e+00` diff vs stored `real_none_seed0.json`) |
| `synthetic/src/synth_methods.py` | Optional `device`, `checkpoint_path`, `checkpoint_every`, `resume`; explicit `dtype=torch.float32` on model init | **None** (`0.00e+00` diff on resume test) |
| `real_data/src/coupled_us_system.py` | Optional `device`, `checkpoint_path`, `checkpoint_every`, `resume`; explicit `dtype=torch.float32` on model init | **None** (`0.00e+00` diff on resume test) |
| `real_data/src/real_data.py` | `REAL_DATA_KNN_JOBS` env override (defaults to `min(4, os.cpu_count() or 1)`) | **None** |
| `run_phase1_dropout.py` | Replaced `.venv\Scripts\python.exe` with `sys.executable` + `pathlib` + UTF-8 env | **Bug fix (portability)** |
| `run_phase2_erythroid.py` | Replaced `.venv\Scripts\python.exe` with `sys.executable`; removed invalid `--dataset erythroid` flag | **Bug fix (portability & CLI)** |
| `real_data/scripts/run_real_erythroid.py` | `--seed` now actually filters to a single seed when provided (omitting runs all configured seeds) | **Bug fix (CLI)** |
| `test_improvements.py` | Replaced hardcoded `c:\neural_ode_symbolic\...` with `pathlib` + env override | **Bug fix (portability)** |
| `run_advanced_benchmarks.py` | Portable `pathlib` paths; `log1p` copy before `highly_variable_genes`; fixed `hm = next((m for m in hill_models if m['gene'] == gname), None)` for transcription nullcline plotting | **Bug fix (plot & portability)** |
| `.gitignore` | Ignores `checkpoints/`, `bundles/`, `oci_workspace/`, `neural_ode_outputs/`, `*.pt`, `*.tar.gz`, `*.jsonl`, `.git_backup/` | **Hygiene** |

### 3.3 Platform Configs, Requirements, Notebooks, OCI & Tooling
- `configs/platforms/{local,kaggle,colab,oci}.json`
- `requirements/{base,kaggle,colab,oci}.txt` *(original `requirements.txt` preserved untouched)*
- `scripts_cloud/{check_env.py,bundle_cli.py,generate_notebooks.py}`
- **Kaggle Notebooks (`notebooks/kaggle/`):**
  - `01_environment_setup.ipynb`
  - `02_data_preparation.ipynb`
  - `03_neural_ode_training.ipynb`
  - `04_experimental_campaigns.ipynb`
  - `05_symbolic_distillation.ipynb`
  - `06_evaluation_and_results.ipynb`
- **Google Colab Notebooks (`notebooks/colab/`):**
  - `01_colab_environment.ipynb`
  - `02_data_preparation.ipynb`
  - `03_neural_ode_testing.ipynb`
  - `04_symbolic_distillation.ipynb`
  - `05_results_analysis.ipynb`
  - `06_visualization.ipynb`
- **Oracle Cloud (`deploy/oci/`):** `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `install_oci.sh`, `run_campaign_oci.sh`, `neural-ode.service`
- **Guides:** `GUIDE_KAGGLE.md`, `GUIDE_COLAB.md`, `GUIDE_ORACLE_CLOUD.md`

---

## 4. Dependencies Added / Adapted

- **`requirements/{kaggle,colab}.txt`:** omit `torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib` so pre-installed CUDA-enabled cloud builds are **never overwritten**.
- **`requirements/oci.txt`:** expects CPU-only PyTorch wheel first (`--index-url https://download.pytorch.org/whl/cpu`), saving ~2.5 GB of disk.
- **`psutil>=5.9`:** added to cloud requirements for exact RAM detection (`cloud_core.resources` also includes `/proc/meminfo` and Windows API fallbacks when `psutil` is absent, as on the local venv).
- **`pysr>=2.7`:** kept **optional** (commented out) in cloud requirement files to avoid a mandatory 1.5–2 GB Julia download on every session startup.

---

## 5. Tests Actually Executed (Local Machine: Windows 11, Python 3.14.2, CPU-only)

### 5.1 Cloud Migration Validation Suite (`tests/test_cloud_migration.py`) — **10/10 PASS**
*(First run caught the global `torch.set_default_dtype(torch.float64)` bug: 6/10. After fixing explicit per-model dtypes: **10/10 PASS**.)*

| Test | Status | Measured Result |
| :--- | :---: | :--- |
| Module imports (`cloud_core` + chains A/C/D) | **PASS** | All 13 modules imported cleanly |
| Portable paths & platform configs (4 platforms) | **PASS** | `local`/`kaggle`/`colab`/`oci` verified |
| Hardware detection & CUDA fallback | **PASS** | `cpu=8, ram_avail=3.62GB, cuda=False, fallback=cpu` |
| Checkpoint & exact resume: `real_node` (`float32`) | **PASS** | `max_field_diff=0.00e+00`, `best_val_diff=0.00e+00` |
| Checkpoint & exact resume: `synth traj_node` (`rk4`) | **PASS** | `max_field_diff=0.00e+00`, `best_val_diff=0.00e+00` |
| Checkpoint & exact resume: `toggle node` (`float64 dopri5`) | **PASS** | `dtype=float64`, `max_field_diff=0.00e+00`, `best_val_diff=0.00e+00` |
| Checkpoint & exact resume: `coupled (u,s) node` | **PASS** | `max_beta_diff=0.00e+00`, `best_loss_diff=0.00e+00` |
| Bundle export/import & SHA-256 tamper detection | **PASS** | `.h5ad` excluded, modified file detected |
| Real Pancreas `prepared.npz` load & mini-train | **PASS** | 3,696 cells loaded, 5-epoch val=`7.0964` |
| All 12 Kaggle/Colab notebooks JSON + AST validation | **PASS** | 12 notebooks, 42 code cells AST-valid |

### 5.2 Exact Numerical Equivalence vs Stored Published Result (Pancreas E15.5, seed 0, 600 epochs)
| Metric | Adapted `train_vel_node` (CPU) | Stored `real_none_seed0.json` | Absolute Diff |
| :--- | ---: | ---: | ---: |
| `node_cos_test` | `0.480637` | `0.480637` | **`0.00e+00`** |
| `node_cos_val` | `0.606850` | `0.606850` | **`0.00e+00`** |
| `best_val` | `0.691566` | `0.691566` | **`0.00e+00`** |
| `best_epoch` | `599` | `599` | **`0`** |
| Train wall time | `1.72 s` | — | — |

### 5.3 Existing Repository Verification Suites
- `checks/verify_results.py --strict` → **183/183 OK, 0 warnings, 0 failures**
- `checks/consistency.py` → **15/15 OK, 0 failures**
- `checks/prereg.py verify` → **100% compliant** (2 documented amendments)
- `py_compile` on all edited/added Python scripts → **OK**
- `test_improvements.py` (portable path fix) → **OK**
- `test_discrete_n.py` → **OK** (median error `0.6%`)
- `scripts_cloud/check_env.py` → **OK** (correctly warned about `3.75 GB` free RAM < `5 GB` for raw erythroid `.h5ad`)

---

## 6. Tests NOT Executed (Honest Disclosure)

The following tests could **not** be executed on this local workstation and must be verified on the target platforms once deployed:

1. **Live CUDA / GPU execution** (no NVIDIA GPU on local machine — verify using Notebook 03 on Kaggle T4/P100 or Colab T4).
2. **Live execution inside Kaggle Web UI** (requires user Kaggle account + pushing `cloud-migration` branch).
3. **Live execution inside Google Colab Web UI & Google Drive mount** (requires user Google account).
4. **Live Docker build / container run & Oracle Cloud VM deployment** (Docker/OCI not run; no cloud resources provisioned).
5. **ARM64 (`aarch64`) wheel compatibility on OCI Ampere A1** (to be verified during `install_oci.sh`).
6. **Full `run_advanced_benchmarks.py` end-to-end execution** (skipped locally to preserve current `figures_article/` and `docs/perturb_seq_results.json`).
7. **PySR/Julia execution in Kaggle/Colab** (optional; disabled by default).

---

## 7. Free-Tier Limitations & Practical Recommendations

- **Kaggle:** ~30 h/week GPU quota, ~12 h max session, ~20 GB `/kaggle/working`. **Recommendation:** run `04_experimental_campaigns.ipynb` with CPU workers (saving GPU quota) for SciPy/`trf`/scVelo-heavy runs; use GPU only when benchmarking or running larger Neural ODE batches.
- **Google Colab:** ~2 vCPU, ~12.7 GB RAM, intermittent T4 GPU, ~90 min idle timeout. **Recommendation:** keep `USE_DRIVE = True`; use Colab primarily for debugging, bundle inspection, analysis, and figure rendering.
- **Oracle Cloud Always Free:** CPU-only; `VM.Standard.E2.1.Micro` has only 1 GB RAM. **Recommendation:** request `VM.Standard.A1.Flex` (Ampere, up to 24 GB RAM) whenever available; on 1 GB micro VMs, transfer `prepared*.npz` caches (< 2 MB) instead of raw `.h5ad` files and add a 4 GB swapfile.
- **GitHub Hygiene:** Push **code, configs, notebooks, and docs** to GitHub; exchange **checkpoints, `.npz` caches, figures, and large JSON collections** via `scripts_cloud/bundle_cli.py` (`.tar.gz` + `MANIFEST.json` SHA-256).

---

## 8. Next Step for the User (Manual Authorization Required)

Review the changes on branch `cloud-migration`, then when ready to make them accessible to Kaggle, Colab, and OCI:

```bash
git status
git push -u origin cloud-migration
```
*(Or merge into `main` first if you want notebooks to clone `main` directly.)*
