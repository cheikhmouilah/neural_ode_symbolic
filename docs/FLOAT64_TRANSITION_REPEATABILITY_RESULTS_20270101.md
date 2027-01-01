# Float64 CPU/GPU transition repeatability — results 2027-01-01

Archive: `cpu_gpu_float64_transition_seed0-20270101T163733Z-1-001.zip`.
Manifest UTC: `2027-01-01T16:36:39Z`.

## Provenance

- Branch: `chatgpt-audit`
- Commit used by the notebook: `3519216e38bea1524a40f01fa8bd2148bdfee29c`
- `real_node.py` blob: `102856c6baa31b9883516c05adfae78834bd39b9`
- Configuration SHA-256: `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`
- Prepared data SHA-256: `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`
- Same initial float64 state SHA-256: `25384409d879b2a6fe632db61d7ae82e3b117fcc9553deff73cbd3245ddfefef`
- Seed 0; 8 genes; 1816 rows used for training.
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Tesla T4.
- Deterministic algorithms enabled; TF32 disabled; cuBLAS workspace `:4096:8`.

## 1. Intra-device repeatability

Four full 600-step float64 runs completed:
- CPU repeat 1 and 2: best validation 0.6343093269414798, best epoch 589.
- CUDA repeat 1 and 2: best validation 0.6549617962110414, best epoch 598.

The manifest flag `same_device_exact_repeatability` is true for CPU and CUDA. The recorded checkpoint tensors and scalars (parameters, gradients, Adam moments, loss, validation, clipping factors) are exactly equal between the two repetitions on each device. This check applies to the recorded checkpoints, not every unrecorded operation in all 600 steps.

## 2. Cross-device divergence window

| Step | Loss absolute difference | Validation absolute difference | Max relative L2 among parameter gradients | Max relative L2 among post-update parameters |
|---:|---:|---:|---:|---:|
| 160 | 1.01e-7 | 1.40e-8 | 4.49e-6 | 7.63e-8 |
| 180 | 1.35e-7 | 7.42e-8 | 1.23e-5 | 1.58e-7 |
| 190 | 3.62e-6 | 7.49e-7 | 9.63e-5 | 2.90e-7 |
| 195 | 3.64e-5 | 6.54e-5 | 5.72e-4 | 2.88e-6 |
| 200 | 2.03e-5 | 4.77e-5 | 4.00e-3 | 8.10e-6 |
| 205 | 1.23e-4 | 4.86e-4 | 5.86e-3 | 2.82e-5 |
| 210 | 9.17e-4 | 5.60e-4 | 7.38e-2 | 8.68e-5 |
| 220 | 1.19e-3 | 2.07e-3 | 3.38e-1 | 7.26e-4 |
| 230 | 2.83e-2 | 3.89e-3 | 4.05 | 6.58e-3 |
| 240 | 1.19e-3 | 3.61e-2 | 1.24 | 1.39e-2 |
| 260 | 1.55e-2 | 6.44e-2 | 2.81 | 4.51e-2 |
| 300 | 1.239e-2 | 6.509e-2 | 1.597 | 9.763e-2 |
| 360 | 4.036e-3 | 1.621e-2 | 1.627 | 1.889e-1 |

The max-gradient relative L2 is a maximum across parameter tensors; the min cosine is also a minimum across parameter tensors. They must not be read as one aggregated global gradient metric.

At step 200 the minimum per-parameter gradient cosine is still 0.999993, and at 220 it is 0.941379. By step 240 it falls to 0.240535, and by step 260 to -0.767355. The earliest clear growth in parameter mismatch begins between steps 190 and 200; major directional gradient divergence appears between 220 and 260.

## 3. Clipping and Adam state

The pre-clipping gradient norm difference is 1.84e-5 at step 160, 0.00729 at step 200, 0.014? (see checkpoint metrics) and 2.95 at step 300. At step 300, CPU and CUDA clipping factors differ by 0.1445. This shows the clipping stage receives different gradients/norms after the trajectories have diverged. It is not sufficient to identify clipping as the initiating cause.

At step 200, Adam's first moment states differ by a maximum relative L2 of about 0.0056 for the most affected parameter tensor, increasing strongly by step 240 and beyond. These differences are consistent with the accumulation of optimizer history, but do not prove Adam implementation alone causes the divergence.

## 4. Interpretation

1. Float64 runs are repeatable within each device at every recorded checkpoint.
2. CPU and CUDA follow the same path very closely through step 190, with measurable separation by step 195–200.
3. Gradients remain highly aligned at step 200 despite a small relative L2 difference; pronounced angular divergence appears later, especially 240–260.
4. The growing parameter and Adam-state differences show path divergence, not nondeterministic run-to-run noise within a device.
5. The test does not isolate whether the initial small cross-device differences arise in forward/backward operations, Adam implementation, reduction order, or their interaction. The Notebook 11 one-pass test showed very small float64 forward/backward differences, but did not test later shared parameter states or Adam update paths.

## 5. Follow-up

The next diagnostic should separate model evaluation from optimizer update using an exactly shared late-training state:
- produce a CPU float64 reference checkpoint around steps 180/200;
- evaluate exactly the same parameters and batches on CPU and CUDA, comparing layer activations, loss and gradients;
- apply an identical, copied gradient and identical Adam moments/step to CPU and CUDA, testing Adam default selection and explicitly `foreach=False` (and `foreach=True` where supported);
- profile which Adam implementation is selected for the default option;
- compare resulting parameters and optimizer moments.

This can determine whether the major divergence is already present in forward/backward at a shared late state, or emerges from optimizer state/update behavior. The notebook 13 result itself does not establish the cause.

All experiments remain diagnostic only. No official code, hyperparameters, thresholds, preregistered criteria or historical results have been changed.


## 6. Notebook 14 — distinguer forward/backward et update Adam

Le notebook `notebooks/colab/14_cpu_gpu_shared_state_adam_forensics.ipynb` a été ajouté. Il reconstruit un état de référence CPU float64 jusqu'à l'étape 200, puis réévalue les mêmes poids sur CPU et CUDA aux checkpoints 160, 180, 190, 195 et 200. Il compare les activations, la perte et les gradients sur un état strictement commun.

Il prend ensuite les paramètres et moments Adam CPU après l'étape 200, calcule un seul gradient de référence sur CPU, applique un clipping unique, puis copie exactement ce gradient sur CPU et CUDA pour une mise à jour Adam isolée. Trois modes sont comparés : sélection par défaut (`foreach=None`), `foreach=False` et `foreach=True` lorsque disponible. Le profiler enregistre les opérateurs foreach/Adam lorsque le profilage est accepté ; en cas d'échec du profiler, l'expérience est reconstruite depuis le même état avant une exécution sans profilage.

Le notebook suit le même passage de données de float32 préparé vers float64 que le Notebook 13, et vérifie les empreintes du code, de la configuration et des données. Il est diagnostique uniquement et n'a pas encore été exécuté.
