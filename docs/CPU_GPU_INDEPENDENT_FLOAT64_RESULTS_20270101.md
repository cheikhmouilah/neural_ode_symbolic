# Notebook 16 — Résultats des trajectoires indépendantes CPU/T4 en float64

**Date d'exécution :** 2027-01-01  
**Statut :** 600/600 étapes terminées pour CPU et CUDA.  
**Nature :** diagnostic contrôlé, non campagne officielle.

## 1. Archive et provenance

Archive examinée : `cpu_gpu_independent_float64_seed0-20270101T174524Z-1-001.zip`.

Fichiers :
- `independent_float64_manifest.json` : manifeste final ;
- `independent_float64_manifest.partial.json` : dernier manifeste intermédiaire, supersédé par le manifeste final ;
- `independent_float64_summary.csv` : 600 lignes comparatives ;
- `independent_float64_snapshots.npz` : 430 tableaux numériques, soit 43 checkpoints × 2 périphériques × 5 champs.

Empreintes vérifiées :
- SHA256 manifeste final : `4fd588ab0f2250b1a67374a74ef0617740267793a9dcf2a25f7cd5c4c18b227b`.
- SHA256 CSV conforme au manifeste : `119cb85f4b6b2cabd1e954de556fd1a129eeab98cc77ad196cae3b1eef88b424`.
- SHA256 NPZ conforme au manifeste : `0a826cbe2cb3439e97e1e17321fe72e934eb79f6d26c32a00040b0982239b104`.
- CSV : 600 lignes ; NPZ : 430 tableaux ; aucune valeur non finie dans les tableaux d'instantanés inspectés.

Provenance GitHub :
- branche `chatgpt-audit` ;
- commit déclaré : `5c3b9c6b6353826ba2f3a539662995133a9410c9` ;
- blob du notebook déclaré : `fe585b0b7d98626f3b8a5827a3acc06bfccfed25`.
Le fichier du notebook a été récupéré à ce commit et son blob correspond exactement au manifeste. L'exécution correspond donc à la version contenant le correctif des hashes par étape.

Données/configuration :
- prepared-data SHA256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` ;
- config SHA256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` ;
- blob `real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9`.

Environnement : Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA Tesla T4, Float64, algorithmes déterministes activés, TF32 désactivé, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Seed 0, 8 gènes `Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe`, 1 816 lignes train et 641 validation.

Un seul état initial commun a été utilisé. Les paramètres et optimiseurs CPU/CUDA sont indépendants après cette initialisation ; le manifeste confirme `post_initialization_resynchronization=false`. Les deux environnements ont terminé 600 étapes et n'ont pas déclenché l'arrêt anticipé.

## 2. Premier écart et franchissement des tolérances

Les tolérances diagnostiques sont : relative `1e-10`, absolue `1e-12`. Le notebook considère un dépassement lorsque l'un ou l'autre des deux seuils est franchi. Il est donc important de distinguer le premier dépassement absolu du premier dépassement relatif.

| Indicateur | Premier écart non nul | Premier dépassement absolu (1e-12) | Premier dépassement relatif (1e-10) |
|---|---:|---:|---:|
| Gradient avant clipping | 1 | 40 | 76 |
| Gradient après clipping | 1 | 43 | 76 |
| Moment Adam `exp_avg` | 1 | 54 | 74 |
| Perte totale | 1 | 59 | 100 |
| Validation après mise à jour | 2 | 58 | 102 |
| Moment Adam `exp_avg_sq` | 1 | 75 | 94 |
| Paramètres après mise à jour | 1 | 89 | 119 |

Les premières différences sont d'ordre machine. À l'étape 40, par exemple, le maximum absolu de différence de gradient avant clipping est environ `2.34e-12`, alors que l'écart relatif n'est que `8.02e-13`. Le franchissement de la tolérance absolue ne signifie donc pas qu'un écart macroscopique est déjà présent.

## 3. Amplification au fil des entraînements indépendants

| Étape | Perte absolue Δ | Gradient pré-clipping, relative L2 max | Paramètres post-update, relative L2 max | `exp_avg`, relative L2 max | Validation absolue Δ |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.55e-15 | 3.34e-16 | 2.81e-17 | 3.49e-16 | 0 |
| 50 | 1.30e-13 | 3.60e-12 | 1.27e-14 | 4.17e-12 | 1.71e-14 |
| 100 | 5.86e-11 | 1.72e-9 | 1.24e-11 | 2.22e-9 | 5.36e-11 |
| 150 | 1.10e-7 | 4.54e-6 | 2.99e-8 | 3.77e-6 | 3.55e-8 |
| 180 | 1.35e-7 | 1.23e-5 | 1.58e-7 | 7.05e-6 | 7.42e-8 |
| 190 | 3.62e-6 | 9.63e-5 | 2.90e-7 | 7.42e-5 | 7.49e-7 |
| 195 | 3.64e-5 | 5.72e-4 | 2.88e-6 | 4.63e-4 | 6.54e-5 |
| 200 | 2.03e-5 | 4.00e-3 | 8.10e-6 | 5.63e-3 | 4.77e-5 |
| 210 | 9.17e-4 | 7.38e-2 | 8.68e-5 | 5.33e-2 | 5.60e-4 |
| 220 | 1.19e-3 | 3.38e-1 | 7.26e-4 | 3.37e-1 | 2.07e-3 |
| 230 | 2.83e-2 | 4.05e+0 | 6.58e-3 | 2.00e+0 | 3.89e-3 |
| 300 | 1.24e-2 | 1.60e+0 | 9.76e-2 | 1.80e+0 | 6.51e-2 |
| 600 | 4.88e-2 | 1.56e+0 | 1.67e-1 | 6.28e+0 | 5.81e-2 |

Les maxima sur les 600 étapes :
- perte absolue : `2.7917e-1` à l'étape 521 ;
- différence de gradient pré-clipping : relative maximale `9.564` à l'étape 578 ; différence absolue maximale `14.247` à l'étape 293 ;
- différence relative maximale des paramètres : `0.2317` à l'étape 473 ; différence absolue maximale `0.1405` à cette étape ;
- différence relative maximale du moment `exp_avg` : `16.613` à l'étape 357 ;
- différence absolue maximale de validation : `0.3383` à l'étape 520.

Les maxima relatifs calculés paramètre par paramètre peuvent être amplifiés lorsque la norme du tenseur CPU correspondant est proche de zéro. Il faut donc les lire avec les différences absolues et avec les courbes temporelles ; les écarts absolus de gradients et de paramètres confirment néanmoins qu'une séparation importante est atteinte au cours de l'entraînement.

## 4. Performance de validation

| Périphérique | Meilleure validation | Epoch (indexation zéro) |
|---|---:|---:|
| CPU | 0.6343093269414798 | 589 |
| Tesla T4 | 0.6549617962110414 | 598 |

La différence entre les meilleures validations est `0.0206524692695616`. Les validations au dernier pas sont respectivement `0.781208` (CPU) et `0.723144` (CUDA) ; elles ne sont pas les meilleures validations et ne doivent pas être confondues avec les meilleurs scores conservés dans le résumé.

Ces deux meilleurs scores reproduisent les valeurs précédemment observées dans les diagnostics float64 indépendants des Notebooks 12–13, ce qui renforce la cohérence numérique des résultats enregistrés. Il s'agit toutefois d'une exécution par périphérique dans ce notebook.

## 5. Interprétation

Ce test apporte l'élément qui manquait au Notebook 15 : lorsque les deux périphériques ne sont plus resynchronisés après le départ, les différences numériques initialement minuscules se propagent dans les gradients et les états d'Adam, puis dans les paramètres. L'amplification devient très visible autour des étapes 190–230. À la fin, les trajectoires sont nettement séparées.

Le résultat soutient donc l'hypothèse d'une **amplification cumulative dans deux trajectoires d'optimisation indépendantes** sous ce protocole contrôlé float64. Il ne prouve pas que l'algorithme Adam, Tanh, une couche particulière ou un noyau CUDA est à lui seul la cause. Plusieurs effets peuvent interagir : gradients légèrement différents, clipping, moments Adam, courbure locale de la fonction de perte et feedback des paramètres successifs.

Le notebook compare les modèles en utilisant une normalisation float64 calculée une fois sur CPU et partagée entre les périphériques. Cela isole les effets de backend, mais ne reproduit pas la normalisation locale du runner officiel. Il ne s'agit donc pas encore d'une attribution définitive de la divergence observée dans la campagne de production.

Aucun runner, configuration, seuil préenregistré, résultat historique ou affirmation du manuscrit n'a été modifié.

## 6. Prochaine étape : Notebook 17 float32

Le prochain test doit reprendre exactement le protocole indépendant du Notebook 16, mais en float32, précision utilisée par le runner officiel. Il faudra conserver le même état initial float32, les mêmes données, seed, sous-échantillon, hyperparamètres et flags déterministes, puis comparer les trajectoires CPU/T4 étape par étape.

Cette expérience déterminera si l'amplification est plus précoce ou plus importante en float32. Elle devra rester un diagnostic contrôlé, distinct du replay exact du runner officiel prévu ensuite.

## 7. Artefacts

Dans Google Drive :

`MyDrive/neural_ode_symbolic/cpu_gpu_independent_float64_seed0/`

- `independent_float64_manifest.json`
- `independent_float64_summary.csv`
- `independent_float64_snapshots.npz`
- `independent_float64_manifest.partial.json` (sauvegarde intermédiaire, supersédée par le manifeste final)

Notebook : [16_cpu_gpu_independent_float64.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/16_cpu_gpu_independent_float64.ipynb)
