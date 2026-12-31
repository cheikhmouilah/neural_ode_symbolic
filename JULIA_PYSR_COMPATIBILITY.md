# Julia & PySR Compatibility Audit (`JULIA_PYSR_COMPATIBILITY.md`)

**Date:** 2026-12-31  
**Scientific Policy:** PySR is **preserved** as an optional free-form symbolic regression baseline (no replacement or removal).

---

## 1. Audited Local Stack & Live Verification

| Component | Measured Value / Version | Status |
| :--- | :--- | :---: |
| `pysr` | `2.7.2` | **PASS** |
| `juliacall` | `0.9.36` | **PASS** |
| `juliapkg` | `0.1.28` | **PASS** |
| Managed Julia binary | `.venv\julia_env\pyjuliapkg\install\bin\julia.exe` (compiled `v1.11`) | **PASS** |
| System `julia` on `PATH` | Not installed (not required when `juliapkg` manages it) | `INFO` |
| `~/.julia` disk footprint | **349.34 MB** | `INFO` |
| PySR import & Julia boot time | **11.1 s** (warm local cache) | **PASS** |
| Live 2× deterministic PySR test (`random_state=42`, `parallelism='serial'`, `deterministic=True`) | Run 1: `(x0 * x0) - (x1 * -0.5)` (`loss=1.15254940e-14`)<br>Run 2: `(x0 * x0) - (x1 * -0.5)` (`loss=1.15254940e-14`)<br>**`identical_eq=True`, `loss_diff=0.00e+00`** (38.25 s total) | **PASS** |

### Existing PySR Experimental Outputs Audited on Disk
- **Toggle (`project/results/phase1/pysr_toggle_seed{0,1,2}.json`):** 3/3 valid JSONs (`R² vs NODE`: `[0.874, 0.928]`, `[0.918, 0.953]`, `[0.960, 0.982]`; stable fixed points: `2, 1, 1`).
- **Real Pancreas (`real_data/results/real/real_pysr_seed{0,1,2}.json`):** 3/3 valid JSONs (`cos vs NODE`: `0.779`, `0.816`, `0.698`; 8 equations each).
- **Synthetic (`synthetic/results/synth/synthpysr_base_seed{0..4}.json`):** 5/5 valid JSONs (`skipped=None`, 5 equations each, `var_recall`: `0.867, 0.867, 1.000, 0.867, 1.000`).

---

## 2. Script-by-Script Audit of PySR Integration

| Script | Deterministic Config | Output Persistence | Cloud Risk |
| :--- | :--- | :--- | :--- |
| `project/scripts/run_pysr_toggle.py` | `parallelism='serial'`, `deterministic=True`, `random_state=seed*10+i` | JSON + `project/results/pysr_runs/` | Calls `os._exit(0)` → **must run via subprocess**, never in-process inside Jupyter kernel! |
| `real_data/scripts/run_real_pysr_impl.py` | `parallelism='serial'`, `deterministic=True`, `random_state=seed*100+i` | JSON + `real_data/results/pysr_runs/` | Calls `os._exit(0)` → **subprocess only** |
| `synthetic/src/pysr_free_form.py` | `parallelism='serial'`, `deterministic=True`, `random_state=seed+i` | Returned dict → `synthpysr_*.json` + `synthetic/results/pysr_runs/` | Called by `run_synth.py`, which calls `os._exit(0)` when `--free-form pysr` |

All three scripts set `temp_equation_file=False` and `output_directory=.../results/pysr_runs`, preventing clutter in the working root and saving `checkpoint.pkl` files per run (~0.11–0.27 MB each).

---

## 3. Cloud Compatibility Findings (Kaggle, Colab, OCI)

| Issue | Platform Impact | Recommended Mitigation |
| :--- | :--- | :--- |
| First-import Julia download (~350 MB depot + Julia binary, total ~1.5–2 GB; 5–15 min compile on 1 vCPU) | Slow cold starts on ephemeral sessions | Kept **optional** in `requirements/{kaggle,colab}.txt`. Run dedicated PySR sessions only when needed. |
| Ephemeral Julia cache | Lost when Colab/Kaggle session resets | Set `JULIA_DEPOT_PATH` to Google Drive (Colab) or `/kaggle/working/julia_depot` (Kaggle) **before** importing `pysr`. |
| `os._exit(0)` inside notebooks | Kills the Jupyter kernel if imported directly | Always invoke via `subprocess.run([sys.executable, ...])` (or `run_everything.py`). |
| `GLIBCXX` mismatch (Linux) | Occasional `juliacall` crash if Python/conda `libstdc++` is older than Julia's | Follow official PySR troubleshooting (`LD_LIBRARY_PATH` or conda-forge `libstdcxx-ng`). |
| Parallel installation race | Multiple workers importing `pysr` simultaneously corrupt depot | Always use `run_everything.py` which runs `pysr_warmup` first (`deps=['pysr_warmup']`). |
| Cross-machine determinism | Different Julia/LLVM versions or `float32` vs `float64` may alter Pareto search | Record `pysr`, `juliacall`, and Julia versions with outputs; serial deterministic mode guarantees exact replay **on the same machine/binary**. |

---

## 4. Validation Status Matrix

| Check | Status | Notes |
| :--- | :---: | :--- |
| `pysr 2.7.2` + `juliacall 0.9.36` + `juliapkg 0.1.28` import | **PASS** | Local Windows venv (11.1 s) |
| Live 2× deterministic PySR search (`loss_diff=0.00e+00`) | **PASS** | Local Windows venv (38.25 s) |
| Existing PySR JSON outputs (toggle 3/3, real 3/3, synth 5/5) | **PASS** | Verified intact on disk |
| PySR + Julia installation & execution on **Kaggle** | **NOT TESTED** | No live Kaggle access |
| PySR + Julia installation & execution on **Google Colab** | **NOT TESTED** | No live Colab access |
| PySR + Julia on **OCI ARM64 / 1 GB Micro** | **NOT TESTED** | Not recommended on 1 GB RAM micro VMs |
