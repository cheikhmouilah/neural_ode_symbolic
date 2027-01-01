# Notebook 17 — Résultats des trajectoires indépendantes CPU/T4 en float32

**Date d'exécution :** 2027-01-01  
**Statut :** 600/600 étapes CPU et CUDA terminées.  
**Nature :** diagnostic contrôlé non officiel.

## 1. Archive, intégrité et provenance

Archive examinée : `cpu_gpu_independent_float32_seed0-20270101T175953Z-1-001.zip`.

Elle contient :
- `independent_float32_manifest.json` — manifeste final ;
- `independent_float32_manifest.partial.json` — sauvegarde intermédiaire, supersédée par le manifeste final ;
- `independent_float32_summary.csv` — 600 lignes comparatives ;
- `independent_float32_snapshots.npz` — 430 tableaux, soit 43 checkpoints × 2 périphériques × 5 champs.

Empreintes :
- SHA256 du manifeste final : `16653b72b16567ab7fe81bddfba52b00493cce64d908ba4edb360d34bb756e86`.
- SHA256 CSV, conforme au manifeste : `4fa44e057e932e30bb2f4668b1d404c0065fb16ca8cb965bfb7657b22ea9c520`.
- SHA256 NPZ, conforme au manifeste : `d6dd5d839b420e1b2ee90c4efc744a59cc36a6e561976148381c0273216d74e5`.
- Le CSV contient 600 lignes ; le NPZ contient 430 tableaux. Les tableaux du NPZ sont tous finis.

Provenance GitHub :
- branche : `chatgpt-audit` ;
- commit déclaré : `13c70290a7692a2791d2328dfff62e808ec5a10f` ;
- blob notebook déclaré et vérifié sur ce commit : `9bedb64b7d7c383e79961103a594f51463dc308b`.

Le blob du notebook récupéré à ce commit correspond exactement au manifeste. Le code exécuté est donc cohérent avec la version publiée.

Identifiants des données et du code :
- prepared-data SHA256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` ;
- config SHA256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` ;
- blob `real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9`.

Environnement : Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA Tesla T4, float32, algorithmes déterministes activés, TF32 désactivé, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Seed 0 ; gènes : Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe ; 1 816 lignes train et 641 validation.

Les deux modèles ont exactement le même état initial. Deux optimiseurs Adam indépendants sont partis d'états vides. Aucune resynchronisation n'a été appliquée après l'initialisation. CPU et CUDA ont chacun terminé 600 étapes, sans arrêt anticipé.

## 2. Franchissement des seuils : distinguer absolu et relatif

Les tolérances propres au diagnostic float32 sont une différence absolue de `1e-6` et une différence relative de `1e-5`. Le champ `first_above_tolerance_step` du manifeste utilise un OU logique : premier dépassement absolu **ou** relatif. Cela produit des valeurs à l'étape 1 pour certains indicateurs, car les différences absolues d'arrondi float32 dépassent déjà `1e-6`, alors que leur rapport relatif reste encore petit.

Pour éviter une interprétation trompeuse, voici les franchissements séparés :

| Indicateur | Premier écart non nul | Premier écart absolu > 1e-6 | Premier écart relatif > 1e-5 |
|---|---:|---:|---:|
| Perte totale | 1 | 1 | 41 |
| Validation | 1 | 2 | 44 |
| Gradient avant clipping | 1 | 1 | 32 |
| Gradient après clipping | 1 | 13 | 34 |
| Paramètres après mise à jour | 1 | 47 | 51 |
| Adam `exp_avg` | 1 | 34 | 34 |
| Adam `exp_avg_sq` | 1 | 40 | 40 |

Ainsi, il existe des différences arithmétiques dès la première étape, mais les gradients dépassent le seuil relatif de diagnostic à l'étape 32 et les paramètres à l'étape 51.

## 3. Comparaison directe float32 / float64 au même seuil relatif

Pour éviter de comparer des seuils propres à chaque précision, les deux CSV des Notebooks 16 et 17 ont été retraités avec le même seuil relatif de `1e-5`.

| Indicateur | Float32 : première étape > 1e-5 | Float64 : première étape > 1e-5 |
|---|---:|---:|
| Gradient avant clipping | 32 | 175 |
| Gradient après clipping | 34 | 175 |
| Adam `exp_avg` | 34 | 173 |
| Adam `exp_avg_sq` | 40 | 196 |
| Paramètres après mise à jour | 51 | 201 |
| Perte totale (différence relative) | 41 | 190 |
| Validation (différence relative) | 44 | 193 |

Sous ce seuil commun, le Float32 manifeste une séparation relative marquée bien plus tôt que le Float64 : entre 133 et 156 étapes plus tôt selon l'indicateur.

Cette comparaison est plus pertinente que les seuils initiaux différents, mais elle reste une comparaison de deux diagnostics contrôlés utilisant la normalisation calculée sur CPU dans leur dtype respectif.

## 4. Amplification au cours des 600 étapes

| Étape | Gradient pré-clipping relatif max | Paramètres post-update relatif max | Adam `exp_avg` relatif max | Perte absolue Δ |
|---:|---:|---:|---:|---:|
| 1 | 2,13e-7 | 1,35e-8 | 1,76e-7 | 1,91e-6 |
| 25 | 2,28e-6 | 1,01e-7 | 1,61e-6 | 1,19e-7 |
| 40 | 4,33e-4 | 6,57e-7 | 6,92e-4 | 6,26e-7 |
| 47 | 2,09e-3 | 4,20e-6 | 1,98e-3 | 3,16e-5 |
| 50 | 2,34e-3 | 7,61e-6 | 2,71e-3 | 9,11e-5 |
| 75 | 5,26e-2 | 4,96e-4 | 4,27e-2 | 5,36e-3 |
| 100 | 1,53e+0 | 8,78e-3 | 1,32e+0 | 1,26e-2 |
| 150 | 1,81e+0 | 8,67e-2 | 1,78e+0 | 1,06e-2 |
| 200 | 1,49e+0 | 1,15e-1 | 1,14e+0 | 1,18e-3 |
| 300 | 2,05e+0 | 1,50e-1 | 1,77e+0 | 9,72e-3 |
| 600 | 2,42e-1 | 1,66e-1 | 6,43e-1 | 3,49e-3 |

Les valeurs relatives sont les maxima parmi les comparaisons par paramètre. Elles peuvent être fortes lorsqu'un tenseur de référence est proche de zéro ; elles doivent être examinées avec les différences absolues.

### Maxima sur toutes les étapes

| Indicateur | Maximum | Étape |
|---|---:|---:|
| Perte absolue Δ | 0,14679 | 243 |
| Gradient pré-clipping, relatif max | 10,4116 | 237 |
| Gradient post-clipping, relatif max | 5,2127 | 237 |
| Norme de gradient, écart absolu | 18,4951 | 243 |
| Facteur de clipping, écart absolu | 0,67719 | 243 |
| Paramètres, relatif max | 0,22464 | 348 |
| Adam `exp_avg`, relatif max | 12,2857 | 193 |
| Adam `exp_avg_sq`, relatif max | 0,64165 | 339 |
| Validation, écart absolu | 0,20595 | 413 |

L'amplification devient déjà visible entre les étapes 40 et 75, puis les trajectoires sont fortement séparées autour et après l'étape 100. La région où l'écart relatif des paramètres approche son maximum se situe plus tard, à l'étape 348.

## 5. Performances de validation

| Périphérique | Meilleure validation | Epoch (indexation zéro) |
|---|---:|---:|
| CPU | 0.6616907119750977 | 599 |
| Tesla T4 | 0.6734130382537842 | 599 |

Différence entre les meilleures validations : `0.011722326278686523` (T4 moins CPU). Ces valeurs reproduisent celles du précédent diagnostic complet float32 (Notebook 12).

## 6. Comparaison synthétique avec le Notebook 16 float64

Les deux expériences finissent avec une différence relative maximale de paramètres de taille comparable : environ 0,2246 en float32 et 0,2317 en float64. À l'étape 600, cette différence vaut respectivement 0,1660 et 0,1669.

Le Float32 se distingue surtout par un **début beaucoup plus précoce de l'amplification relative**. À l'étape 100, l'écart relatif maximal des gradients est déjà de 1,53 en float32, tandis qu'il est d'environ `1.72e-9` en float64. L'écart relatif des paramètres est alors de 0,00878 en float32 contre `1.24e-11` en float64.

Il ne faut toutefois pas conclure que le Float32 est plus divergent sur absolument toutes les métriques : au pas 600, l'écart de perte et l'écart de validation sont plus faibles en float32 qu'en float64 dans ces exécutions ; les maxima de validation observés sont aussi différents. La formulation étayée est donc : **l'amplification relative apparaît beaucoup plus tôt en float32, mais l'amplitude finale et les maxima dépendent de l'indicateur et de l'étape.**

## 7. Interprétation et limites

Les résultats soutiennent l'hypothèse d'une amplification cumulative des écarts numériques dans des trajectoires d'optimisation CPU/T4 indépendantes, et montrent une sensibilité plus précoce en float32 dans cette expérience.

Ils ne prouvent pas que l'architecture, Adam, Tanh ou un opérateur CUDA particulier est seul responsable. Les petites différences de calcul peuvent interagir avec les gradients, le clipping, les moments Adam et la dynamique non linéaire des paramètres.

La normalisation est calculée une fois sur CPU en float32 puis partagée avec CUDA. Cette convention est utile pour isoler le backend, mais ne reproduit pas la réduction locale du runner officiel. Le Notebook 18 est donc nécessaire pour vérifier si cette conclusion se maintient avec la normalisation native du runner et le chemin réel d'exécution.

Aucun runner, configuration, seuil préenregistré, résultat historique ou affirmation du manuscrit n'a été modifié. Il s'agit d'une exécution par périphérique ; elle ne quantifie pas la variabilité inter-répétitions.

## 8. Artefacts

Dans Google Drive :

`MyDrive/neural_ode_symbolic/cpu_gpu_independent_float32_seed0/`

- `independent_float32_manifest.json`
- `independent_float32_summary.csv`
- `independent_float32_snapshots.npz`
- `independent_float32_manifest.partial.json` (sauvegarde intermédiaire, supersédée par le manifeste final)

Notebook : [17_cpu_gpu_independent_float32.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/17_cpu_gpu_independent_float32.ipynb)


## 9. Diagnostic suivant — Notebook 18 : runner officiel et normalisation native

Le Notebook 18 remplace la normalisation CPU partagée de ce diagnostic par l'appel direct à `real_node.train_vel_node`, avec normalisation calculée sur le périphérique réellement utilisé. Il compare deux entraînements indépendants CPU/T4 avec la configuration officielle, les données préparées vérifiées et la graine 0.

- Notebook : [18_cpu_gpu_official_runner_native_norm.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/18_cpu_gpu_official_runner_native_norm.ipynb)
- Protocole : [CPU_GPU_OFFICIAL_RUNNER_NATIVE_NORM_PROTOCOL_20270101.md](CPU_GPU_OFFICIAL_RUNNER_NATIVE_NORM_PROTOCOL_20270101.md)

Le notebook est préparé mais n'a pas encore été exécuté. Aucun résultat CPU/T4 avec normalisation native n'est anticipé dans le présent rapport. L'archive Colab attendue est `official_runner_native_norm_seed0.zip`.
