# Second-review remediation status

**Branch:** `review2-remediation`  
**Base:** `chatgpt-audit`  
**Status:** documentary P0 corrections committed; matched runner and five-seed summarizer added; synthetic orchestration smoke test passed; real-data campaign not yet executed.

## Completed in this branch

1. **Direct Hill versus Neural ODE.** The README and manuscript no longer call the real-data direct comparator “direct finite differences”. Existing output is identified as direct Hill identification on measured scVelo velocities. The stored means are 0.575 (pancreas), 0.632 (dentate gyrus), and 0.541 (erythroid), but its validation split differs from the Neural ODE's external Voronoi-block validation. These values are explicitly post-hoc and unmatched.
2. **Matched comparison prepared.** `real_data/scripts/run_fair_direct_vs_node.py` fits the direct Hill model and confidence-weighted variant, 64-unit Neural ODE, smaller 16-unit MLP, weighted/unweighted affine-linear baselines, and Hill distillation on common fit, validation and test indices. The script stores config and fit-index hashes and tags output as `POST_HOC_NOT_PREREGISTERED`.
3. **Optional confidence weighting in Hill fitting.** `real_data/src/real_identify.py` now supports confidence weights consistently in NNLS screening, TRF residuals and validation scoring. The default `None` path preserves the original unweighted behavior.
4. **Pre-registration chronology.** The original declared freeze timestamp and amendments were preserved. A separate chronology audit records the first Git commit of the ledger on 22 November 2026, the 40% amendment, the 60% result commit, and the later second amendment. The 60% results are explicitly post-hoc relative to the second amendment. Git metadata is not represented as an independent trusted timestamp.
5. **Perturb-seq.** The old evaluator used hard-coded response vectors and did not load experimental measurements. The evaluator has been retired, the advanced runner no longer executes it, and its generated JSON/figure outputs were removed from this branch. No external Perturb-seq validation is claimed.
6. **Coupled unspliced–spliced model.** The README and manuscript classify it as exploratory and non-identifying under the implemented velocity-only objective. Its former R-squared values and equations are not retained as biological validation.
7. **NNLS/TRF description.** The manuscript now states that NNLS screens candidate additions and TRF refines the selected support; TRF does not rank every competing candidate addition at each greedy step.
8. **Dropout and Grönwall.** The 40% dropout criterion is marked not met (distilled F1 0.212 versus direct finite differences 0.246; required advantage >0.05). The 60% result is post-hoc relative to the second amendment. The sampled Grönwall check is described as a loose numerical diagnostic, not a success criterion or uniform certificate.

## Experiments still required

The matched comparison is a **post-hoc audit experiment**, not part of the original internal protocol. A synthetic orchestration smoke test (stubbed neural/symbolic backends) verifies that the seven methods share the same fit/validation/test index sets and that result fields are emitted; this is not a numerical validation of the scientific implementation. The runner now samples the observed half of the distillation support set with replacement (the common fit subset has 1,816 rows, fewer than the requested 2,000 observations), writes each JSON atomically, and fails fast when CUDA is requested but unavailable. The summarizer checks five files, common split sizes, configuration hash, distinct fit-index hashes, method coverage and finite cosine/NRMSE fields. The actual campaign has not been executed in this branch because `real_data/results/real/prepared.npz` is a local prepared-data artifact and is not present in the repository checkout. A Colab-specific workflow is documented in `docs/FAIR_DIRECT_HILL_VS_NODE_COLAB.md`; the result auditor is `real_data/scripts/summarize_fair_direct_vs_node.py`. Do not report new comparison values until all five seeds complete and the result JSONs have been checked.

From the repository root, after preparing the real pancreas data:

```bash
python real_data/scripts/run_fair_direct_vs_node.py --config real_pancreas.json --seeds 0 1 2 3 4 --device cpu
```

For a CUDA environment, use `--device cuda`. Results are written to `real_data/results/real/fair_v1_real_pancreas_seed*.json`; existing original JSON files are not overwritten.

## Remaining scientific work

- Execute and audit the five-seed matched comparison.
- Quantify the influence of the self-degradation component `-gamma_i z_i` through an explicit ablation; this manuscript does not yet quantify that dependence.
- Revisit the `D_f` split with deduplication or source-grouped sampling to remove overlap between the observed-state samples on both sides of the random split.
- Consider a capacity-matched neural baseline beyond the 16-unit MLP and an appropriate kernel baseline.
- Complete the DOCX editorial review, fill author/affiliation/contact metadata, verify references and confirm the journal's current formatting and page requirements.

**Submission status:** not ready for submission. Completion of the matched experiment is necessary before making a claim about the incremental value of the Neural ODE stage.
