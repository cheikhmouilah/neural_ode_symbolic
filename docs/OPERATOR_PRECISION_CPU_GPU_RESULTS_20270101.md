# Résultats du test opérateur CPU/GPU float32/float64 — 2027-01-01

Archive analysée : `cpu_gpu_operator_test_seed0-20270101T162257Z-1-001.zip`.
Manifeste : `operator_precision_manifest.json`, horodaté `2027-01-01T16:22:11Z`.

## Provenance et contrôles

- Branche dans le manifeste : `chatgpt-audit`
- Commit : `e7efcf9a66a3c532042787a39253d1e4b4e8bca7`
- Blob `real_data/src/real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9`
- Configuration SHA-256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`
- Données préparées SHA-256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`
- Gènes : Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe
- Échantillon des opérateurs isolés : 512 lignes
- Sous-échantillon train MLP : 1816 lignes
- Python 3.13.18 ; PyTorch 2.14.1+cu130 ; CUDA 13.0 ; NVIDIA Tesla T4
- Déterminisme actif ; TF32 désactivé ; `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- Un seul état initial float32 construit sur CPU ; float64 dérivé par cast exact des mêmes poids.

## 1. Linear isolé

| Mesure | float32 CPU-CUDA | float64 CPU-CUDA |
|---|---:|---:|
| Forward max absolute difference | 0 | 0 |
| Grad input relative L2 | 1.663e-7 | 0 |
| Grad weight relative L2 | 1.826e-7 | 3.695e-16 |
| Grad bias relative L2 | 5.114e-8 | 9.416e-17 |

Le forward Linear est identique dans ce test. Le backward présente de petits écarts float32, qui sont proches de la précision machine double en float64.

## 2. Tanh isolé avec entrée strictement commune

| Mesure | float32 CPU-CUDA | float64 CPU-CUDA |
|---|---:|---:|
| Forward max absolute difference | 1.192e-7 | 1.110e-16 |
| Grad input relative L2 | 4.167e-8 | 5.015e-17 |

La différence float32 est très faible. En float64, elle devient de l'ordre de 1e-16.

## 3. MLP complet, une passe avant et arrière

| Mesure | float32 CPU-CUDA | float64 CPU-CUDA |
|---|---:|---:|
| Maximum relative L2 des activations | 1.745e-7 | 2.004e-16 |
| Maximum relative L2 des gradients de paramètres | 2.130e-7 | 3.021e-16 |
| Écart absolu perte totale | 1.907e-6 | 7.105e-15 |
| Écart absolu perte velocity | 1.907e-6 | 7.105e-15 |
| Écart absolu perte de régularisation | 7.629e-6 | 1.066e-14 |

Ces valeurs indiquent que pour cette passe unique, les chemins CPU et CUDA sont extrêmement proches en float64. Le test ne comporte pas d'optimiseur Adam ni d'évolution des paramètres : il ne permet donc pas de conclure sur 600 époques d'entraînement.

## 4. Conclusions permises

1. Les différences opérateur float32 sont petites (ordre 1e-7 en relatif) mais mesurables.
2. Dans ce test, float64 ramène les écarts des sorties, gradients et pertes à l'ordre de la précision machine double.
3. Tanh n'est pas le seul facteur possible : Linear backward présente lui aussi de petits écarts float32.
4. Cette expérience appuie l'hypothèse que les petites différences numériques peuvent être amplifiées pendant les mises à jour successives d'Adam.
5. Il n'est pas démontré que float64 rend l'entraînement complet ou les résultats symboliques identiques.
6. Il n'est pas justifié de modifier le dtype du runner officiel ou de changer les résultats soumis à l'article à ce stade.

## 5. Expérience suivante

Le notebook exploratoire `notebooks/colab/12_cpu_gpu_full_training_precision.ipynb` effectue quatre entraînements contrôlés : CPU-float32, CUDA-float32, CPU-float64, CUDA-float64, en partant d'un état initial commun. Il applique la fonction de perte, Adam, clipping, epochs et patience du protocole, et enregistre paramètres, gradients, moments Adam, pertes et validation à des étapes fixes.

Pour isoler le périphérique, le scalaire de normalisation est calculé une seule fois sur CPU dans chaque dtype et partagé entre CPU et CUDA. Cela est volontairement différent du calcul local du runner officiel ; les résultats seront diagnostiques et non officiels. Le notebook doit être exécuté avant toute conclusion sur le comportement de l'entraînement complet en float64.
