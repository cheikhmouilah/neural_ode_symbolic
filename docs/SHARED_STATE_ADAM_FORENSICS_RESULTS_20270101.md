# Notebook 14 — Shared-state CPU/GPU forward-backward and Adam forensics

**Date:** 2027-01-01  
**Status:** latest rerun reviewed; source/commit provenance consistent.  
**Scope:** diagnostic only; no production runner, configuration, preregistered criterion, or historical result was changed.

## 1. Reviewed archive and reproducibility identifiers

Latest reviewed archive: `cpu_gpu_shared_state_adam_seed0-20270101T165811Z-1-001.zip`.

It contains `cpu_gpu_shared_state_adam_seed0/shared_state_adam_forensics_manifest.json` (28,843 bytes; SHA256 `ff49b9818c8fa9a69de35b17e71163aa41781ee3bd55546a192826f0b8fb0e1c`).

Manifest identifiers:

- UTC execution time: `2027-01-01T16:56:17Z`.
- Branch/commit: `chatgpt-audit` / `4b26b6e47ca08fa30d1c96ccc1644e6791d8a4c2`.
- Notebook file blob at that commit: `a9ce78f8ba8b7daeca4200c7e2ce22e0c9c9ab81`.
- `real_node.py` blob: `102856c6baa31b9883516c05adfae78834bd39b9`.
- Prepared-data SHA256: `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`.
- Config SHA256: `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`.
- Seed 0; 8 retained genes: Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe; 1,816 training rows in the diagnostic subset.
- Python 3.13.18; PyTorch 2.14.1+cu130; CUDA 13.0; NVIDIA Tesla T4.
- Deterministic algorithms enabled; cuDNN deterministic enabled; benchmark disabled; TF32 disabled; `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

The exact Notebook 14 source at the manifest's commit was fetched and inspected. It contains `ref_model=VF(d,hidden).cpu().double()`, the explicit float64 parameter assertion, and float64 CPU/CUDA evaluation models. Thus, unlike the earlier archive that declared pre-fix commit `571add62...`, this latest archive's commit identifier points to the corrected notebook source. The earlier archive is superseded by this rerun.

## 2. Shared-state forward/backward

A single CPU float64 reference trajectory supplied identical network parameters and Adam checkpoints at steps 160, 180, 190, 195, and 200. Each checkpoint was evaluated independently on CPU and CUDA using identical float64 inputs.

| Reference step | Absolute loss difference | Maximum relative activation difference | Maximum relative gradient difference |
|---:|---:|---:|---:|
| 160 | 0.00e+00 | 1.06e-15 | 7.87e-14 |
| 180 | 0.00e+00 | 1.03e-15 | 5.52e-14 |
| 190 | 0.00e+00 | 1.03e-15 | 5.12e-14 |
| 195 | 0.00e+00 | 1.01e-15 | 3.31e-14 |
| 200 | 1.11e-16 | 1.02e-15 | 4.91e-14 |

Gradient cosine similarities are effectively 1. Activation maximum absolute differences are at most 2.22e-16; gradient maximum absolute differences are at most 1.27e-15. In this controlled comparison, the CPU and CUDA forward/backward computations are numerically indistinguishable to float64 precision for the tested shared states.

## 3. One isolated Adam update

At the post-update step-200 reference state, one gradient was computed on CPU and copied identically to both devices. The pre-clipping norm was 0.1631627987444367 and the clip factor was 1.0, so no clipping was applied.

| Adam mode | Maximum absolute CPU/CUDA parameter difference | Maximum relative L2 parameter difference | CPU/CUDA exp_avg and exp_avg_sq |
|---|---:|---:|---|
| Default (`foreach=None`) | 4.34e-19 | 1.64e-19 | Exactly equal |
| `foreach=False` | 6.94e-18 | 1.52e-18 | Exactly equal |
| `foreach=True` | 4.34e-19 | 1.64e-19 | Exactly equal |

Profiler observations:

- Default: CPU recorded the Adam step without foreach operators; CUDA used `aten::_foreach_*` operators.
- `foreach=False`: neither CPU nor CUDA recorded foreach operators.
- `foreach=True`: both CPU and CUDA recorded foreach operators.

Despite the different default dispatch paths, the controlled one-step parameter updates and Adam moment states were essentially identical.

## 4. Interpretation and limitations

This rerun makes two simple explanations for the earlier long-run CPU/T4 divergence unlikely:

1. A sizeable CPU/GPU forward/backward discrepancy at identical late float64 parameters and inputs.
2. A sizeable discrepancy from one Adam update alone, including the CUDA foreach route, when parameters, moments, step counters, and gradients are held common.

It does **not** identify the cause of multi-step divergence. The diagnostic does not compare two evolving 600-step trajectories while synchronizing their full states at every step. Cumulative amplification, feedback between successive updates and changing parameters, earlier-trajectory effects, production-run normalization differences, or other execution-path details remain possible. These results do not establish full-run interchangeability between CPU and CUDA.

The diagnostic intentionally computes one CPU float64 normalization scalar and shares it between CPU and CUDA. This is an isolation policy, not an exact reproduction of the production runner's device-local normalization.

## 5. Dtype exception and repair

The earlier exception,

`RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float`,

was caused by constructing the reference model with float32 parameters while feeding it float64 `zt`. Loading a float64 state dictionary into a float32 module does not change the module parameter dtype.

The corrected initialization in the validated notebook is:

```python
ref_model = VF(d, hidden).cpu().double()
ref_model.load_state_dict(INITIAL64)
assert all(p.dtype == torch.float64 for p in ref_model.parameters())
```

## 6. Saved artifacts and next diagnostic boundary

The Colab manifest is saved in Google Drive at:

`/content/drive/MyDrive/neural_ode_symbolic/cpu_gpu_shared_state_adam_seed0/shared_state_adam_forensics_manifest.json`

This report is committed on branch `chatgpt-audit`. No official experiment or manuscript claim should be updated from this diagnostic alone. A useful next investigation is a synchronized multi-step replay that periodically copies the complete state (parameters and Adam moments) across devices, then measures the first step at which loss, gradients, clipping factors, or optimizer state depart. Such a test should remain separately labelled as a diagnostic and should preserve the official runner and preregistered criteria.

Notebook: [14_cpu_gpu_shared_state_adam_forensics.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/14_cpu_gpu_shared_state_adam_forensics.ipynb)
