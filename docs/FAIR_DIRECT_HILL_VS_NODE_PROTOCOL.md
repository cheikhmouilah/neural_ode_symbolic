# Matched direct-Hill versus Neural ODE comparison

## Status

This protocol is a **post-hoc audit experiment**, not a preregistered confirmatory test. It was created in response to the second manuscript review. Its purpose is to isolate whether the neural intermediate improves held-out velocity matching beyond direct fitting of the same Hill library.

## Methods compared

1. Affine linear regression, unweighted.
2. Affine linear regression, confidence-weighted.
3. Direct Hill identification against measured scVelo velocity, unweighted.
4. Direct Hill identification against measured scVelo velocity, confidence-weighted.
5. Neural ODE ($64$ hidden units per layer), trained against measured scVelo velocity.
6. Smaller MLP (default $16$ hidden units per layer), trained against the same targets.
7. Hill distillation of the frozen $64$-unit Neural ODE field.

## Shared split

For each seed, select the same 80% subset from the original training partition. Every method uses exactly these fit indices, the original external Voronoi-block validation partition, and the same untouched test partition. The selected fit indices are SHA-256 hashed and stored in each result JSON. All metrics are calculated on the same test cells.

The direct Hill fits are evaluated in both unweighted and confidence-weighted variants. The weighted variant applies square-root confidence weights to the NNLS screening, TRF residuals, and validation MSE. The neural model uses the existing confidence-weighted velocity loss. Both linear baselines use the same fit indices, with the weighted version applying the same confidence weights.

## Neural and symbolic settings

The $64$-unit neural model uses the original real-data optimizer, regularization coefficient, early stopping, and learning-rate settings. The smaller MLP uses the same training procedure and fit/validation cells, changing only hidden width. Direct Hill models use the real-pancreas library, candidate grid, greedy NNLS screening, continuous bounded TRF refinement, and the existing complexity/validation selection rule. Distillation keeps the original support-sampling procedure, but draws source states only from the common fit subset.

## Outputs and interpretation

The script writes one JSON file per seed with configuration hash, fit-index hash, partition sizes, device information, per-method test cosine and NRMSE, selected model summaries, and runtime. The primary comparison is descriptive across the five seeds. Report all seeds and mean ± population standard deviation. Do not call a difference significant without a paired statistical analysis planned separately.

This experiment still uses scVelo velocities as targets, and the state contains the spliced abundance that contributes to the velocity estimator. It cannot establish causal regulation or eliminate the estimator/state dependence. It also does not validate Hill parameters against biological ground truth.

## Execution

Place `real_data/scripts/run_fair_direct_vs_node.py` in the repository and run from the repository root:

```bash
python real_data/scripts/run_fair_direct_vs_node.py --config real_pancreas.json --seeds 0 1 2 3 4 --device cpu
```

For an available NVIDIA GPU, use `--device cuda` (or `cuda:0`). Prepared data must already exist at `real_data/results/real/prepared.npz`; otherwise run the official preparation stage first. The matched runner writes `fair_v1_real_pancreas_seed*.json` to `real_data/results/real/`.

## Important safeguards

- Do not overwrite the original `real_none_seed*.json` files.
- Do not change the frozen configuration or original results.
- Do not update the main manuscript with new numerical values until the five-seed campaign completes and the JSON outputs are independently checked.
- Label all findings as post-hoc.
