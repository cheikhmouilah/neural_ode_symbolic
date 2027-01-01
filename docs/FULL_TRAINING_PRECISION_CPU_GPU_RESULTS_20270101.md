# Entraînement complet CPU/GPU en float32 et float64 — résultats 2027-01-01

Archive analysée : `cpu_gpu_training_precision_seed0-20270101T162922Z-1-001.zip`.
Manifeste : `training_precision_manifest.json`, horodaté `2027-01-01T16:28:54Z`.

## 1. Provenance

- Branche : `chatgpt-audit`
- Commit cloné par le notebook : `9ddae140dc93a91908145d5a4d49bf9285370b21`
- Blob de `real_data/src/real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9`
- Configuration SHA-256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`
- Données préparées SHA-256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`
- Seed : 0 ; 8 gènes ; 1816 observations dans le sous-échantillon train.
- Python 3.13.18 ; PyTorch 2.14.1+cu130 ; CUDA 13.0 ; NVIDIA Tesla T4.
- Algorithmes déterministes activés, TF32 désactivé et `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

Le notebook utilise un seul état initial float32 construit sur CPU, puis un cast float64 des mêmes valeurs. La normalisation scalaire de la perte est calculée une fois sur CPU pour chaque dtype et partagée entre CPU et CUDA. Cette normalisation contrôlée diffère du calcul local par périphérique dans le runner officiel ; il s'agit donc d'une expérience diagnostique et non d'une reproduction exacte du runner officiel.

## 2. Les quatre exécutions

| Exécution | Meilleure validation | Époque du meilleur état | Durée rapportée |
|---|---:|---:|---:|
| CPU float32 | 0.661691 | 599 | 5.02 s |
| CUDA float32 | 0.673413 | 599 | 2.52 s |
| CPU float64 | 0.634309 | 589 | 2.66 s |
| CUDA float64 | 0.654962 | 598 | 1.77 s |

Les quatre exécutions ont terminé 600 étapes. Les temps proviennent d'un seul passage séquentiel dans une session et ne constituent pas un benchmark fiable.

## 3. Écart CPU/GPU pendant l'entraînement

| Étape | Écart de perte float32 | Écart de perte float64 | Écart validation float32 | Écart validation float64 |
|---:|---:|---:|---:|---:|
| 1 | 1.91e-6 | 3.55e-15 | 9.54e-7 | 0 |
| 10 | 4.77e-7 | 8.88e-16 | 4.77e-7 | 1.33e-15 |
| 50 | 9.11e-5 | 1.30e-13 | 1.62e-5 | 1.71e-14 |
| 100 | 1.259e-2 | 5.86e-11 | 8.386e-2 | 5.36e-11 |
| 150 | 1.064e-2 | 1.10e-7 | 1.104e-1 | 3.55e-8 |
| 200 | 1.18e-3 | 2.03e-5 | 4.325e-2 | 4.77e-5 |
| 300 | 9.72e-3 | 1.239e-2 | 2.923e-2 | 6.509e-2 |
| 400 | 1.479e-2 | 5.504e-2 | 6.099e-2 | 6.536e-2 |
| 500 | 2.540e-2 | 8.28e-3 | 2.994e-2 | 3.949e-2 |
| 600 | 3.49e-3 | 4.880e-2 | 1.172e-2 | 5.806e-2 |

Le double précision réduit considérablement les écarts jusqu'à environ 150 étapes. Vers l'étape 200, de petites différences apparaissent. À l'étape 300, les écarts de perte et de validation deviennent importants. À l'étape 600, l'écart de perte float64 (0.04880) est supérieur à celui float32 (0.00349), et l'écart de validation float64 (0.05806) est également supérieur à celui float32 (0.01172).

Conclusion : float64 retarde l'amplification initiale des différences, mais ne maintient pas une trajectoire d'optimisation commune sur 600 étapes.

## 4. Divergence des gradients, paramètres et clipping

### Float32
- Étape 100 : erreur relative maximale parmi les gradients par paramètre 1.535 ; cosinus minimal -0.419 ; erreur relative maximale des paramètres post-update 0.00878.
- Étape 200 : erreur relative maximale des paramètres post-update 0.1146.
- Étape 600 : erreur relative maximale des paramètres post-update 0.1660 ; cosinus de ce tenseur 0.9867.

### Float64
- Étape 100 : erreur relative maximale des gradients 1.72e-9 ; paramètres post-update 1.24e-11.
- Étape 150 : erreur relative maximale des gradients 4.54e-6 ; paramètres 2.99e-8.
- Étape 200 : gradients 4.00e-3 ; paramètres 8.10e-6.
- Étape 300 : gradients 1.597 avec cosinus -0.555 pour le tenseur de plus grande erreur ; paramètres 0.0976.
- Étape 400 : paramètres 0.2262.
- Étape 600 : paramètres 0.1669 ; cosinus 0.9862.

Les normes globales avant clipping deviennent nettement différentes aux stades où la trajectoire diverge. En float64 à l'étape 300, elles valent environ 11.681 sur CPU et 8.732 sur CUDA ; les facteurs de clipping correspondants valent 0.428 et 0.573. Le clipping agit donc ensuite sur deux gradients déjà différents, renforçant la différence des mises à jour.

## 5. Interprétation

1. Le test opérateur précédent montrait que float64 réduit les différences d'une passe avant/arrière à l'ordre de la précision machine.
2. Cette réduction n'empêche pas une amplification tardive au cours de l'optimisation complète avec Adam.
3. En float64, la trajectoire CPU/CUDA reste extrêmement proche jusqu'à environ 150 étapes, ce qui constitue un retard important par rapport à float32.
4. Les trajectoires divergent toutefois fortement vers 300 étapes et au-delà. Le résultat final float64 n'est donc pas numériquement reproductible entre CPU et T4 dans ce protocole contrôlé.
5. Les différences de clipping sont une conséquence observable de gradients et normes déjà divergents ; on ne peut pas les désigner seules comme cause initiale.
6. Les résultats de validation et temps d'exécution ne doivent pas être utilisés comme preuve de supériorité de float64 ou du GPU.

## 6. Limites

- Une seule exécution par combinaison périphérique/dtype ; aucune répétition intra-périphérique dans ce notebook.
- Le scalaire de normalisation est partagé entre CPU et CUDA par dtype, contrairement au runner officiel.
- Le notebook n'exécute pas la distillation symbolique, STLSQ ou les diagnostics dynamiques.
- Le dtype float64 part d'un état float32 converti, et des données Pancreas déjà préparées en float32 converties vers float64.
- Les temps d'exécution n'ont pas été mesurés selon un protocole de benchmark contrôlé.
- Les critères et seuils préenregistrés n'ont pas été modifiés.

## 7. Prochaine expérience

Le notebook `notebooks/colab/13_cpu_gpu_float64_transition_repeatability.ipynb` doit :
- exécuter deux répétitions CPU float64 et deux répétitions CUDA float64, sous les mêmes flags déterministes ;
- enregistrer des checkpoints rapprochés (toutes les 5 étapes dans la zone 160–360) ;
- suivre pertes, gradients par paramètre, paramètres, moments Adam et facteurs de clipping ;
- vérifier d'abord la répétabilité intra-CPU et intra-CUDA ;
- localiser ensuite la première divergence inter-périphériques dépassant la précision numérique.

Ce sera un test diagnostique isolé. Ne pas modifier les scripts officiels, les hyperparamètres, le dtype de production ou les seuils préenregistrés sur la base de ce seul manifeste.


## 8. Notebook 13 — répétabilité float64 et zoom 160–360

Le notebook `notebooks/colab/13_cpu_gpu_float64_transition_repeatability.ipynb` a été ajouté. Il exécute deux répétitions CPU float64 et deux répétitions CUDA float64 avec les mêmes contrôles déterministes, le même état initial et la même normalisation partagée que le Notebook 12. Il vérifie l'égalité intra-périphérique des états, gradients et moments Adam, et enregistre des checkpoints tous les 5 pas entre 160 et 360. Il doit être exécuté avant de pouvoir conclure sur la reproductibilité float64 sur un même périphérique et avant de localiser plus finement le point d'amplification CPU/CUDA.
