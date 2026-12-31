# Cloud Reproducibility & CPU vs GPU Report (`CLOUD_REPRODUCIBILITY_REPORT.md`)

**Date:** 2026-12-31  
**Branch:** `cloud-migration`

---

## 1. Key Principle: CPU Exactness ≠ GPU Exactness

Exact bit-for-bit numerical equivalence (`diff = 0.00e+00`) verified on **CPU** does **NOT** automatically imply bit-for-bit identity between **CPU** and **CUDA GPU**, nor across different GPU architectures or PyTorch/CUDA minor versions.

### Why CPU and GPU Can Differ Slightly
1. **Floating-point rounding & reduction order:** CUDA parallel reductions (`sum`, `mean`, matrix multiplies) accumulate in a different order than sequential CPU loops (`~1e-7` to `1e-5` in `float32`).
2. **TF32 on Ampere / Hopper GPUs (A100, L4, H100):** PyTorch leaves `cudnn.allow_tf32=True` by default while `cuda.matmul.allow_tf32` is `False` by default. Even when TF32 is off, `cuBLAS` kernels differ slightly from CPU BLAS.
3. **Adaptive ODE solvers (`dopri5`):** Tiny `~1e-6` RHS differences can alter adaptive step-size acceptance/rejection decisions over long trajectories (`project/src/node.py`, `real_node.integrate`).
4. **RNG streams:** `torch.manual_seed(seed)` initializes CPU and CUDA generators identically for parameter drawing, **but** calling `.to(cuda)` after drawing on CPU vs drawing directly on CUDA can produce different initial weights if not handled consistently. In our adapted trainers, `VF(...)` is instantiated **on CPU first** and then `.to(dev)` — preserving **identical initial weights across CPU and GPU** for the same seed!
5. **PyTorch / SciPy / scVelo versions:** Local uses Python 3.14 (`numpy 2.5.4`, `torch 2.15.0+cpu`, `scipy 1.18.1`); Kaggle/Colab typically use Python 3.10–3.12 (`torch 2.x+cu12x`, `numpy 1.26–2.2`). Small `3rd–4th` decimal differences are expected and already documented in `run_everything.py`.

---

## 2. Dtypes, Solvers, Seeds & RNG Audit

| Module | Model Dtype | Solver / Tolerances | Seeding Mechanism | Checkpoint RNG Saved |
| :--- | :--- | :--- | :--- | :--- |
| `project/src/node.py` (`train_node`) | **`torch.float64`** (explicit on `nn.Linear`) | `dopri5`, `rtol=1e-6`, `atol=1e-8` | `torch.manual_seed(seed)` (separate generator for `perturb_rel`) | CPU `torch_rng` (`cuda_rng_state_all` added in `CheckpointManager`) |
| `real_data/src/real_node.py` (`train_vel_node`) | **`torch.float32`** (explicit) | Velocity matching (no ODE solve in loop); `dopri5` in `integrate` | `torch.manual_seed(seed)` + `np.random.default_rng(seed)` | CPU `torch_rng` (full-batch GD inside loop — deterministic) |
| `synthetic/src/synth_methods.py` (`train_traj_node`) | **`torch.float32`** (explicit) | `rk4` fixed step (`step_size=0.1`) | `torch.manual_seed(seed)` | CPU `torch_rng` |
| `real_data/src/coupled_us_system.py` (`train_coupled_us_node`) | **`torch.float32`** (explicit) | Velocity matching (no ODE solve in loop) | `torch.manual_seed(seed)` + `np.random.seed(seed)` | Model + optimizer + best state (deterministic full-batch) |
| `project/src/identify.py` / `real_data/src/real_identify.py` | NumPy `float64` | `nnls`, `least_squares(method='trf')` | `np.random.default_rng(seed)` | Stateless CPU SciPy |
| `PySR` scripts | Julia default (`Float32` features) | Evolutionary search | `random_state`, `deterministic=True`, `parallelism='serial'` | `checkpoint.pkl` in `results/pysr_runs/` |

---

## 3. Verified Reference Equivalence (CPU, Local)

| Experiment / Check | Metric | Original Reference | Adapted Code | Abs. Diff | Status |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Pancreas E15.5 (seed 0, 600 epochs)** | `node_cos_test` | `0.480637` | `0.480637` | **`0.00e+00`** | **PASS** |
| **Pancreas E15.5 (seed 0, 600 epochs)** | `node_cos_val` | `0.606850` | `0.606850` | **`0.00e+00`** | **PASS** |
| **Pancreas E15.5 (seed 0, 600 epochs)** | `best_val` | `0.691566` | `0.691566` | **`0.00e+00`** | **PASS** |
| **Pancreas E15.5 (seed 0, 600 epochs)** | `best_epoch` | `599` | `599` | **`0`** | **PASS** |
| **CPU seed determinism (`seed=0` vs `seed=0`)** | Max field diff | — | — | **`0.00e+00`** | **PASS** |
| **CPU seed sensitivity (`seed=0` vs `seed=1`)** | Max field diff | — | — | `0.1789` | **PASS** |
| **PySR 2× deterministic (`seed=42`)** | Equation & loss | `1.15254940e-14` | `1.15254940e-14` | **`0.00e+00`** | **PASS** |
| **CPU vs CUDA equivalence** | `cos_test` / `best_val` | — | — | — | **NOT TESTED** *(no GPU locally)* |

---

## 4. Recommended Acceptance Tolerances for Cloud Replays

- **Same CPU, same Python/PyTorch, resume from checkpoint:** `max_field_diff == 0.0` (exact).
- **CPU vs CUDA (same machine/version, `float32` velocity matching):** `|Δcos_test| ≤ 1e-4`, `|Δbest_val| ≤ 1e-4`.
- **Cross-platform (Local Py 3.14 CPU vs Kaggle/Colab Py 3.10–3.12 CPU/GPU):** `|Δcos_test| ≤ 5e-3`, matching `run_all.py`'s existing reference tolerance (`5e-3`).
- **Pre-registered decision checks:** evaluate against `PREREGISTRATION.json` thresholds and re-run `checks/verify_results.py --strict` + `checks/consistency.py`.
