# Phase 1 — Technical Audit Report (`Neural ODE + Symbolic Distillation`)

**Audit Date:** 2026-12-31  
**Base Commit (Backup):** `main` / branch `backup/pre-cloud-migration` / tag `pre-cloud-migration`  
**Local Machine Inspected:** Windows 11 (10.0.22631), 8 CPU cores, Python 3.14.2, CPU-only (`torch 2.15.0+cpu`, CUDA unavailable)

> This audit was completed **before modifying any project file**, in accordance with the scientific integrity and rollback rules.

---

## 1. Executive Summary

The repository implements four experimental chains (**A: Toggle 2D**, **B: SERGIO 100G**, **C: Real scRNA-seq** on Pancreas E15.5, Dentate Gyrus, and Erythroid Gastrulation, **D: Synthetic multi-gene benchmark** with 17 configured variants) plus two advanced benchmarks (coupled `(u, s)` dynamics and autonomous CRISPR Perturb-seq proof of concept), a pre-registration ledger (`PREREGISTRATION.json`), and a strict verification suite (`checks/`).

**Key Finding:** The mathematical core and pre-registered experimental protocols are well-isolated and sound, **but the project currently cannot run portably on Kaggle, Google Colab, or Oracle Cloud** due to:
1. Overly restrictive dependency pins in `requirements.txt` tied to Python 3.14.
2. Hardcoded Windows paths and `.venv\Scripts\python.exe` in auxiliary runner/test scripts.
3. Complete absence of CUDA/device abstraction (CPU-only hardcoded everywhere).
4. Absence of periodic mid-training checkpointing and interrupted training resumption.
5. Latent runtime bugs in `run_phase2_erythroid.py` and `run_advanced_benchmarks.py`.
6. Nearly 2.2 GB of duplicated/large local `.h5ad` files not separated cleanly from the portable code layout.

---

## 2. Inventory of Executable Scripts & Entry Points

### 2.1 Root Orchestrators & Experiment Scripts
| Script | Purpose | Dependencies | Entry Point / Notes |
| :--- | :--- | :--- | :--- |
| `setup_all.py` | Creates venv, installs deps, downloads Pancreas/DG, clones SERGIO + applies numpy patch | `urllib`, `git`, `pip`, `datasets.json` | Supports `--no-venv`, `--no-pysr`, `--cuda-torch`, `--skip-pip`, `--check` |
| `run_everything.py` | Parallel multi-core launcher (chains A, B, C, D + PySR + analyses + checks) | `subprocess`, `prereg.py`, `setup_all.py` | Job-level resume (skips existing output JSON) |
| `run_all.py` | Sequential multi-platform launcher (`toggle`, `sergio`, `real`, `analyze`) | `subprocess` | `--quick` compares against `reference_results/toggle/` |
| `smoke_test.py` | Negative guard tests + `--quick` end-to-end tests | All chains + `make_figures.py` | Writes `smoke_report.json` |
| `run_phase1_dropout.py` | Runs `drop10, drop20, drop40, drop60` × 5 seeds | `synthetic/scripts/run_synth.py` | **Windows bug:** hardcodes `.venv\Scripts\python.exe` |
| `run_phase2_erythroid.py` | Runs erythroid dataset × 5 seeds | `real_data/scripts/run_real_erythroid.py` | **Bugs:** hardcodes `.venv\Scripts\python.exe` AND passes invalid flag `--dataset erythroid` |
| `run_advanced_benchmarks.py` | Coupled `(u, s)` ODE on Pancreas + Perturb-seq 8-TF PoC | `scanpy`, `scvelo`, `coupled_us_system`, `perturb_seq_benchmark` | **Issues:** relative paths, no BallTree workaround, `if gname in hill_models:` checks list of dicts |
| `experiment_lambda_sweep_5seeds.py` | 5-seed λ sweep on Pancreas (`[0, 1e-3, 1e-2, 0.1, 1.0]`) | `real_data/src/*` | Reads `prepared.npz`; duplicates `cosine`, `nrmse`, `sample_Df` |
| `experiment_discrete_n_misspecification.py` | Discrete `n ∈ {1,2,4}` vs continuous under `n_true ∈ {3.0, 1.5, 2.0}` | `synthetic/src/*`, `real_data/src/*` | Uses `synth.json` base config |
| `make_figures.py` | Regenerates PNG/PDF figures & CSV/TEX tables | `matplotlib`, `numpy`, JSON results | Reads `docs/lambda_sweep_5seeds_summary.json` via relative path |
| `generate_architecture_figures.py` | Generates architecture diagrams (Fig 1–3) | `matplotlib` | Standalone |
| `test_discrete_n.py` | Standalone discrete vs continuous `n` demo | `numpy`, `scipy` | Runnable anywhere |
| `test_improvements.py` | Prints λ-sweep & multi-space summaries | `numpy`, `json` | **Windows bug:** hardcodes `r"c:\neural_ode_symbolic\real_data\results\real"` |
| `LANCER_WINDOWS.bat` | Windows double-click wrapper | cmd | Windows-only helper (kept untouched) |

### 2.2 Chain Sub-Projects
- **Chain A (`project/`):** `scripts/run_phase1.py`, `run_phase6.py`, `run_misspec.py`, `run_detect_test.py`, `run_pysr_toggle.py`, `oracle_labels.py`, `sensitivity_probe.py`, `analyze_results.py`. Core modules: `src/{toggle,guards,node,identify,families,misspec,misspec2}.py`.
- **Chain B (`sergio_validation/`):** `run_sim.py`, `validate.py`, `identifiability.py`, `steady_state_diagnostic.py`, `eiv_synthetic.py`, `eiv_test_sergio.py`, `analyze_sergio.py`. Submodule: `SERGIO/` (patched for NumPy 2.x `np.int`/`np.float`).
- **Chain C (`real_data/`):** `scripts/run_real.py` → `run_real_impl.py`, `run_real_erythroid.py`, `run_real_baselines.py`, `run_real_pysr.py` → `run_real_pysr_impl.py`, `analyze_real.py`. Core modules: `src/{real_data,real_node,real_identify,real_dyn,coupled_us_system,perturb_seq_benchmark,baseline_dynamo,baseline_cellrank,baseline_boolode}.py`.
- **Chain D (`synthetic/`):** `scripts/run_synth.py`, `analyze_synth.py`. Core modules: `src/{synth_system,synth_methods,pysr_free_form}.py`.
- **Verification (`checks/`):** `common.py`, `verify_results.py`, `consistency.py`, `prereg.py`, `compare_reference.py`, `make_report.py`, `analyze_cost.py`, `analyze_pysr.py`, `audit_all_numbers.py`, `critique_audit.py`, `dropout_analysis.py`, `phase3_audit.py`.

---

## 3. Dependencies & Compatibility Audit

### 3.1 Installed Local Versions vs Cloud Environments
| Package | Local (Python 3.14.2) | `requirements.txt` | Cloud Risk (Kaggle / Colab / OCI, Py 3.10–3.12) |
| :--- | :--- | :--- | :--- |
| `torch` | `2.15.0+cpu` | `>=2.14` | **HIGH:** Kaggle/Colab ship PyTorch 2.x+CUDA; `>=2.14` fails or overwrites CUDA build! |
| `numpy` | `2.5.4` | `>=2.4` | **HIGH:** Kaggle/Colab ship NumPy 1.26–2.2; forcing `>=2.4` breaks binary wheels (`numba`, `scipy`, `scvelo`). |
| `scipy` | `1.18.1` | `>=1.17` | **HIGH:** Too recent for default Python 3.10/3.11 cloud stacks. |
| `pandas` | `3.1.1` | `>=3.0` | **HIGH:** Pandas 3.x can conflict with pre-installed `scanpy`/`anndata`/`seaborn` on Colab/Kaggle. |
| `scikit-learn` | `1.9.1` | `>=1.8` | **MEDIUM:** Use `>=1.3` for compatibility. |
| `matplotlib` | `3.11.2` | `>=3.10` | **MEDIUM:** Use `>=3.7`. |
| `torchdiffeq` | `0.2.5` | `>=0.2.2` | Low (pure Python on top of PyTorch). |
| `pysindy` | `2.1.0` | `==2.1.0` | Low–Medium (depends on `scikit-learn`/`scipy`). |
| `gplearn` | `0.4.3` | `==0.4.3` | Low. |
| `scanpy` | `1.12.5` | `>=1.11` | Medium (check `anndata` & `numba` compatibility). |
| `anndata` | `0.13.4` | `>=0.12` | Medium. |
| `scvelo` | `0.3.4` | `==0.3.4` | **MEDIUM:** Must use `mode='deterministic'`; `umap`/`pynndescent` can clash with `numba` (already bypassed via `sklearn` BallTree in `real_data.py`). |
| `pysr` | `2.7.2` | `>=2.7` | **HIGH (Cloud):** Requires Julia runtime (~1.5–2 GB download on first import). Should be **optional** in cloud setup to keep startup fast. |
| `psutil` | **MISSING** | not listed | Needed for accurate RAM/disk profiling in resource manager (with stdlib fallback). |
| `numba` | `0.68.1` | transitive | `scvelo` + `umap` TypingError avoided via BallTree kNN in `real_data.py`. |

### 3.2 PyTorch / CUDA Compatibility Notes
- **All four Neural ODE modules are currently CPU-hardcoded**: `project/src/node.py`, `real_data/src/real_node.py`, `synthetic/src/synth_methods.py`, `real_data/src/coupled_us_system.py`.
- `project/src/node.py` uses **`torch.float64`** (critical for exact `dopri5` `rtol=1e-6, atol=1e-8` numerical equivalence with `reference_results/toggle`). Must remain `float64`!
- `real_data/src/real_node.py`, `synthetic/src/synth_methods.py`, and `real_data/src/coupled_us_system.py` use **`torch.float32`**. Must remain `float32`!
- Note on `torchdiffeq.odeint` with CUDA: keep `t`, `y0`, and model on the **same device**; convert to CPU `.detach().cpu().numpy()` only when returning numpy arrays.
- Note on `os._exit(0)`: present in `run_real_impl.py`, `run_real_erythroid.py`, `run_real_baselines.py`, `run_real_pysr_impl.py`, `run_pysr_toggle.py`, `run_synth.py`. Safe in subprocesses (used to prevent Julia shutdown hang), **unsafe if called in-process inside a Jupyter/Colab/Kaggle kernel**.

---

## 4. Compute Profile: CPU vs GPU, RAM, Disk & Measured Runtimes

### 4.1 Real Measured Runtimes (from existing result JSONs on 8-core CPU)
| Experiment | Runs | Mean Time / Run | Min–Max | Primary Bottleneck |
| :--- | ---: | ---: | ---: | :--- |
| `real_pancreas` | 5 | **179.2 s** (~3.0 min) | 158.1–196.7 s | TRF distillation + equilibria + Neural ODE training |
| `real_dg` | 5 | **103.4 s** (~1.7 min) | 47.4–142.8 s | Neural ODE + TRF distillation |
| `real_erythroid` | 5 | **38.1 s** (~0.6 min) | 30.9–51.2 s | Neural ODE + distillation (dynamics disabled) |
| `real_module` | 3 | **164.7 s** (~2.7 min) | 157.9–174.1 s | Neural ODE + TRF distillation |
| `real_latent` | 3 | **207.5 s** (~3.5 min) | 41.5–326.6 s | Equilibria / polynomial selection |
| `real_sweep` | 5 | **179.8 s** (~3.0 min) | 167.2–188.0 s | Neural ODE + TRF distillation |
| `real_pysr` | 3 | **94.6 s** (~1.6 min) | 89.2–98.8 s | Julia / PySR evolutionary search |
| `synth_base` | 5 | **189.6 s** (~3.2 min) | 175.2–198.2 s | **NODE: 92.1 s**, **Profile lik.: 40.2 s**, Distill: 10.9 s, Baselines: 6.2 s, KO: 2.1 s |
| `synth_d8` | 5 | **203.9 s** (~3.4 min) | 187.5–232.0 s | **NODE: 92.2 s**, **Profile lik.: 49.5 s**, Distill: 16.7 s |
| `synth_drop10` | 5 | **125.2 s** (~2.1 min) | 110.8–153.1 s | Early stopping reduces epochs |
| `synth_drop40` | 5 | **89.4 s** (~1.5 min) | 42.5–137.0 s | Early stopping |
| `synth_drop60` | 5 | **46.8 s** (~0.8 min) | 32.0–68.6 s | Early stopping |
| `synth_adjoint` | 5 | **270.2 s** (~4.5 min) | 256.9–278.5 s | Adjoint ODE solver overhead |
| `synth_pysr` | 5 | **148.9 s** (~2.5 min) | 141.3–154.0 s | Julia / PySR |
| `toggle_traj` | 3 | **239.8 s** (~4.0 min) | 234.7–244.3 s | `dopri5` ODE backprop (`float64`, 700 iters) |
| `toggle_pysr` | 3 | **261.2 s** (~4.4 min) | 196.8–309.1 s | Julia / PySR |

### 4.2 GPU-Eligible vs Exclusively CPU Operations
- **GPU-Eligible (PyTorch tensors & `torchdiffeq`):**
  - `real_data/src/real_node.py` (`train_vel_node`, `field_np`, `integrate`)
  - `real_data/src/coupled_us_system.py` (`train_coupled_us_node`)
  - `synthetic/src/synth_methods.py` (`train_traj_node`, `integrate_node`)
  - `project/src/node.py` (`train_node`, `field_np`, `predict`)
  - *Honest Performance Caveat:* Because the MLPs are compact (~4.5k–5.3k parameters), single-run GPU acceleration is often dominated by CUDA kernel launch latency (especially for adaptive `dopri5`). True wall-clock speedups on Kaggle/Colab come from **both** optional GPU acceleration for batched ODE/velocity training **and** running multiple independent seeds/variants in parallel across available CPU cores.
- **Exclusively CPU:**
  - `scanpy` / `scVelo` preprocessing & `sklearn` BallTree kNN
  - `KMeans` Voronoi splitting
  - `scipy.optimize.nnls` & `least_squares(method='trf')`
  - `scipy.integrate.solve_ivp(method='LSODA')`
  - `pysindy.STLSQ`, `gplearn`, `PySR` (Julia)
  - `SERGIO` simulation (~2 GB RAM peak)
  - `matplotlib` plotting & JSON verification suites

### 4.3 Disk & RAM Footprint
| Directory | Local Size | Notes |
| :--- | ---: | :--- |
| `data/` | **655.34 MB** | `human_cd34_bone_marrow.h5ad` (169 MB), `erythroid_lineage.h5ad` (485 MB — duplicate!) |
| `real_data/data/` | **563.12 MB** | `endocrinogenesis_day15.h5ad` (52.5 MB), `dentategyrus_10X43_1.h5ad` (24.9 MB), `erythroid_lineage.h5ad` (485 MB) |
| `real_data/results/` | **987.39 MB** | Dominated by two copies of `erythroid_raw.h5ad` (463.4 MB each in `real/` and `real_quick/`) |
| `sergio_validation/` | **207.88 MB** | Sparse clone of SERGIO datasets + `.npz` outputs |
| `synthetic/results/` | **10.69 MB** | 85+ JSON result files |
| `project/results/` | **4.13 MB** | Toggle & PySR JSON files |
| `figures_article/` | **2.72 MB** | Publication PDF/PNG & tables |
| `docs/` | **4.38 MB** | Final 8-page docx + markdown + summaries |

**RAM Requirements:**
- Toggle / Synthetic / Pancreas / DG: **< 2 GB RAM** (runs easily even on Oracle Cloud 1 GB micro VMs with swap or standard 6–24 GB Ampere A1).
- SERGIO simulation (`run_sim.py`): **~2–3 GB RAM** (`sergio-parallel=1` recommended on low-RAM hosts).
- Erythroid gastrulation raw `.h5ad` load + scVelo preprocessing: **~3–5 GB RAM** (`prepared_erythroid.npz` cache is only **1.55 MB**!).

---

## 5. Issues & Risks Identified

1. **Windows Hardcoded Paths:** `run_phase1_dropout.py`, `run_phase2_erythroid.py`, `test_improvements.py`.
2. **Invalid CLI Flag in `run_phase2_erythroid.py`:** Passes `--dataset erythroid` which `run_real_erythroid.py` does not accept.
3. **Bug in `run_advanced_benchmarks.py`:** `if gname in hill_models:` checks a string inside a list of dicts (always `False`, so the transcription nullcline is skipped in the plot). Also skips the `sklearn` BallTree kNN workaround.
4. **No Device Abstraction (`cpu`/`cuda`):** All PyTorch code assumes CPU.
5. **No Mid-Training Checkpointing / Resumption:** Only job-level skipping (when final JSON exists). If a Kaggle/Colab session disconnects at epoch 450/600, all training progress for that seed is lost.
6. **Dependency Pin Drift:** `requirements.txt` pins Python 3.14-era versions (`torch>=2.14`, `numpy>=2.4`, `pandas>=3.0`, `scipy>=1.17`).
7. **In-Notebook Safety:** `os._exit(0)` in several runner scripts will kill a Jupyter kernel if imported/executed in-process (must run via subprocess or make exit conditional).
8. **Pre-registration Hash Lock:** `PREREGISTRATION.json` pins SHA-256 of every file in `project/configs/`, `real_data/configs/`, and `synthetic/configs/`. **None of those files may be altered** during cloud migration.
9. **Prepared Cache Reuse:** `prepared.npz` (0.58 MB), `prepared_dg.npz` (0.44 MB), and `prepared_erythroid.npz` (1.55 MB) are tiny and allow Kaggle/Colab/OCI to skip the heavy raw `.h5ad` download & preprocessing when transferred as a bundle!

---

## 6. Dependencies Between Experimental Stages

```text
Tier 0: Environment + PREREGISTRATION check (prereg.py verify)
   │
   ├── Chain A (Toggle 2D): independent, no external download
   │     └── run_phase1 / run_phase6 / run_misspec / run_detect_test / [run_pysr_toggle]
   │         └── analyze_results.py
   │
   ├── Chain B (SERGIO 100G): requires PayamDiba/SERGIO sparse clone + numpy patch
   │     └── run_sim.py -> sergio_{clean,noisy}.npz
   │         └── validate.py {clean,noisy_mild,noisy_severe,control} + identifiability + steady_state + eiv_test_sergio
   │         └── analyze_sergio.py
   │
   ├── Chain C (Real scRNA-seq): requires .h5ad OR prepared*.npz cache
   │     ├── run_real.py --prepare-only -> prepared{,_dg,_module,_latent}.npz
   │     ├── run_real.py (seeds 0..4, shuffle 0..4, lambda sweep)
   │     ├── run_real_baselines.py (dynamo, CellRank, BoolODE)
   │     ├── run_real_erythroid.py (seeds 0..4) -> prepared_erythroid.npz
   │     ├── [run_real_pysr.py]
   │     └── analyze_real.py + run_advanced_benchmarks.py
   │
   ├── Chain D (Synthetic multi-gene): independent, no external download
   │     └── run_synth.py (17 variants × 5 seeds) [+ free-form gplearn/pysr]
   │         └── analyze_synth.py
   │
   └── Aggregation & Verification:
         make_figures.py -> verify_results.py --strict -> consistency.py -> make_report.py
```

---

## 7. Mitigation Plan (No Scientific Changes)

- Preserve **all** equations, losses, architectures, dtypes (`float64` toggle, `float32` real/synth/coupled), RNG seeding, hyper-parameters, and pre-registered config JSON files verbatim.
- Add a shared `cloud_core/` package for paths (`pathlib`), hardware/resource detection, atomic checkpoints + resumption, structured logging, portable dataset resolution, and SHA-256 sync bundles.
- Add strictly backwards-compatible optional arguments (`device=None`, `checkpoint_path=None`, `checkpoint_every=50`, `resume=True`) to existing training functions; when omitted, behavior matches original CPU execution.
- Provide platform-specific requirement files (`requirements/{base,kaggle,colab,oci}.txt`), keeping original `requirements.txt` intact.
- Fix the 3 verified bugs (`run_phase1_dropout.py`, `run_phase2_erythroid.py`, `test_improvements.py`) and document the `run_advanced_benchmarks.py` plot/path fixes clearly in `MIGRATION_REPORT.md`.
- Build 6 Kaggle notebooks, 6 Google Colab notebooks, OCI Docker + Linux setup + systemd template, comprehensive guides, and run real validation + numerical equivalence tests.
