# Notebook 14 — Shared-state CPU/GPU forward-backward and Adam forensics

**Date:** 2027-01-01  
**Scope:** diagnostic only; no production runner, configuration, preregistered criterion, or historical result was changed.

## Input archive and execution environment

Reviewed archive: `cpu_gpu_shared_state_adam_seed0-20270101T165027Z-1-001.zip`.

The archive contains `shared_state_adam_forensics_manifest.json` with a complete result payload. It records:

- Python 3.13.18; PyTorch 2.14.1+cu130; CUDA 13.0; NVIDIA Tesla T4.
- Seed 0; 8 retained genes: Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe.
- 1,816 training rows in the diagnostic subset.
- Deterministic algorithms enabled; cuDNN deterministic enabled; benchmark disabled; TF32 disabled; `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Prepared-data SHA256: `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`.
- Config SHA256: `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`.
- `real_node.py` blob: `102856c6baa31b9883516c05adfae78834bd39b9`.

The diagnostic deliberately computes one CPU float64 normalization scalar and shares it between CPU and CUDA. This is an isolation policy, not an exact reproduction of the production runner's device-local normalization.

## 1. Shared-state forward/backward

A single CPU float64 reference trajectory supplied identical network parameters and Adam checkpoints at steps 160, 180, 190, 195, and 200. Each checkpoint was evaluated independently on CPU and CUDA using the same float64 inputs.

| Reference step | Absolute loss difference | Maximum relative activation difference | Maximum relative gradient difference |
|---:|---:|---:|---:|
| 160 | 5.55e-17 | 1.04e-15 | 5.35e-14 |
| 180 | 1.11e-16 | 1.04e-15 | 6.95e-14 |
| 190 | 1.11e-16 | 1.04e-15 | 4.30e-14 |
| 195 | 1.11e-16 | 1.03e-15 | 4.44e-14 |
| 200 | 0.00e+00 | 1.04e-15 | 6.48e-14 |

The per-parameter gradient cosine similarities are effectively 1. The recorded CPU/GPU forward and backward computations are therefore numerically indistinguishable at float64 precision for these *shared late states*.

## 2. One isolated Adam update

At the post-update step-200 reference state, one gradient was computed on CPU and clipped once before being copied identically to both devices. Its pre-clipping norm was 0.16316279668322006; the clipping factor was 1.0, so no clipping was applied.

Three Adam configurations were tested:

- default (`foreach=None`);
- `foreach=False`;
- `foreach=True`.

For all three configurations, the largest absolute CPU/CUDA parameter difference after one update was 1.734723475976807e-18 (largest relative L2 difference approximately 3.8e-19). The recorded `exp_avg` and `exp_avg_sq` states were exactly equal between CPU and CUDA.

Profiler observations:

- Default: CPU recorded the Adam step without foreach operators; CUDA used `aten::_foreach_*` operators.
- `foreach=False`: neither CPU nor CUDA recorded foreach operators.
- `foreach=True`: both CPU and CUDA recorded foreach operators.

Thus, even though the default CPU and CUDA paths dispatched different operator families, that difference did not produce a meaningful discrepancy in this single controlled update.

## 3. Interpretation and limitations

These results weaken two simple explanations for the long-run CPU/T4 divergence previously observed:

1. A substantial CPU/GPU forward/backward discrepancy at the same late float64 parameters and inputs.
2. A substantial discrepancy caused by one Adam update alone, including the CUDA foreach path, when parameters, moments, step counters, and gradients are held common.

They do **not** establish the cause of the multi-step divergence. The diagnostic does not reproduce the full 600-step CPU and CUDA histories from identical states at every step. It cannot exclude cumulative amplification, interactions between successive updates and changing states, earlier-trajectory effects, production-run normalization differences, or other execution-path differences. The result is not evidence that CPU and CUDA training are interchangeable for the full run.

## 4. Float32/float64 dtype error and source repair

The reported exception,

`RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float`,

was caused by constructing `ref_model` with float32 parameters while feeding it float64 `zt`. Loading a float64 state dictionary into a float32 module does not change the module parameter dtype.

The corrected initialization is:

```python
ref_model = VF(d, hidden).cpu().double()
ref_model.load_state_dict(INITIAL64)
assert all(p.dtype == torch.float64 for p in ref_model.parameters())
```

The current `chatgpt-audit` version of Notebook 14 contains this explicit conversion and assertion. It also constructs the CPU/CUDA evaluation models in float64.

### Provenance caveat

The uploaded manifest declares Git commit `571add62c34b5771634ea3f3c6066504eae39799`. That revision contains the pre-fix initialization (`VF(d,hidden).cpu()`) and therefore cannot, unchanged, have completed the displayed float64 reference loop with double `zt`.

The `chatgpt-audit` branch was subsequently repaired; its current head is `38a9ebbb2d6dace417fcd79f019f92dc802c698c`, and the notebook now explicitly checks the model dtype. The archive does not include a hash of the exact notebook cell text executed in Colab. Consequently, the numerical payload can be analyzed, but its exact executed-source provenance is not fully established by this manifest. For a fully traceable rerun, load the current notebook from the branch, restart the Colab runtime, execute every cell from the top, and retain the new manifest.

Notebook: [14_cpu_gpu_shared_state_adam_forensics.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/14_cpu_gpu_shared_state_adam_forensics.ipynb)
