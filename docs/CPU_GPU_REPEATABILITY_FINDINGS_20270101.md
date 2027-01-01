# Résultats du diagnostic de répétabilité CPU/GPU — 2027-01-01

## Statut et provenance

Archive analysée : `cpu_gpu_repeatability_seed0-20270101T154034Z-1-001.zip`.

Les quatre processus ont terminé avec `returncode=0`, avec un JSON et un journal chacun. Le manifeste a été produit le 2027-01-01 à 15:39:03 UTC.

- Branche : `chatgpt-audit`
- Commit exécuté pour les quatre processus : `153c595ba6ec5d3e029d0d0e927b6741463843b7`
- Configuration : `real_pancreas.json`
- SHA-256 configuration : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`
- SHA-256 `prepared.npz` : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`
- Python : 3.13.18
- PyTorch : 2.14.1+cu130
- CUDA : 13.0
- GPU : NVIDIA Tesla T4
- Seed : 0
- Configuration et données identiques pour les quatre processus.

Il s'agit d'un diagnostic à deux répétitions par périphérique, pas d'une campagne officielle ni d'une validation multi-seeds.

## 1. Répétabilité intra-périphérique

La comparaison récursive des quatre JSON montre que, pour les deux exécutions CPU, les seules différences sont les durées (`node.seconds` et `seconds_total`). Même résultat pour les deux exécutions CUDA.

Toutes les autres valeurs sérialisées comparées sont identiques à l'intérieur de chaque périphérique : métriques, modèles, paramètres des modèles, équations, supports sélectionnés, échantillon de distillation `Df`, Pareto, paramètres `omega`, résultats STLSQ et mesures directes.

| Mesure | CPU répétition 1 vs 2 | CUDA répétition 1 vs 2 |
|---|---:|---:|
| NODE cosine test | 0 | 0 |
| NODE cosine validation | 0 | 0 |
| NODE cosine train | 0 | 0 |
| NODE NRMSE test | 0 | 0 |
| Baseline linéaire | 0 | 0 |
| Symbolique vs NODE | 0 | 0 |
| Symbolique vs mesuré | 0 | 0 |
| R7 | 0 | 0 |
| Modèles, équations et supports | Identiques | Identiques |
| Résultats STLSQ | Identiques | Identiques |

Conclusion bornée : dans cette configuration précise, les répétitions indépendantes sont reproductibles à l'intérieur du CPU et à l'intérieur du GPU, au niveau de tous les résultats sérialisés hors durées.

## 2. Différence systématique CPU/CUDA

| Métrique | CPU | CUDA T4 | CUDA − CPU |
|---|---:|---:|---:|
| NODE cosine test | 0.510754 | 0.570721 | +0.059967 |
| NODE cosine validation | 0.652848 | 0.684757 | +0.031910 |
| NODE cosine train | 0.640884 | 0.702350 | +0.061466 |
| NODE NRMSE test | 0.036276 | 0.035436 | −0.000840 |
| Baseline linéaire cosine test | 0.587693 | 0.587693 | 0 |
| Symbolique vs NODE cosine | 0.845961 | 0.866811 | +0.020850 |
| Symbolique vs mesuré cosine | 0.436360 | 0.491486 | +0.055127 |
| R7 ratio | 0.854345 | 0.861168 | +0.006823 |
| Identification directe vs mesuré | 0.478668 | 0.528108 | +0.049440 |

Les métriques CPU/GPU sont chacune strictement identiques entre les deux répétitions du même périphérique. Les écarts CPU/GPU ne sont donc pas expliqués par une variabilité d'un lancement à l'autre dans les essais effectués.

Le baseline linéaire, calculé séparément à partir de la même préparation, est identique entre périphériques. Le NODE reste en dessous de ce baseline sur le test : 0.510754 sur CPU et 0.570721 sur T4, contre 0.587693 pour le baseline.

## 3. Trajectoire de l'entraînement

La validation optimale enregistrée diffère selon le périphérique :
- CPU : `best_val=0.6616907119750977`, `best_epoch=599`.
- CUDA : `best_val=0.6383245587348938`, `best_epoch=571`.

Les logs imprimés à 4 décimales montrent la même perte initiale affichée (train 31.0006, validation 9.6614), puis des trajectoires distinctes aux époques ultérieures. Les logs disponibles n'enregistrent pas les poids ou gradients par époque ; ils ne localisent donc pas la première opération numérique divergente.

Le code source crée le réseau avant son transfert vers le périphérique et fixe le seed avec `torch.manual_seed(seed)`. Il s'agit d'un indice utile pour le prochain test, mais l'archive ne contient pas de hash explicite des poids initiaux : l'égalité exacte de l'état initial CPU/CUDA n'est pas établie par ce manifeste.

## 4. Stabilité des structures symboliques CPU/CUDA

Les répétitions au sein de chaque périphérique produisent des structures identiques, mais les structures comparées entre CPU et CUDA diffèrent.

Pour les structures distillées :
- 18 termes-support CPU, 19 CUDA ;
- 16 termes communs sur une union de 21 ;
- Jaccard inter-périphériques = 0.761905.
- Le système associé à Ghrl a un support différent (aucun terme commun) ; le support de Gnas a un recouvrement partiel ; les six autres systèmes ont des supports identiques dans cette comparaison.

Pour l'identification directe :
- 17 termes-support CPU et 17 CUDA ;
- 15 termes communs sur une union de 19 ;
- Jaccard inter-périphériques = 0.789474.

Attention : le champ `distilled_vs_direct_jaccard=0.645833` est identique sur CPU et CUDA, mais il compare la distillation à l'identification directe à l'intérieur de chaque exécution. Ce n'est pas la similarité des structures CPU et GPU.

## 5. STLSQ : lecture corrigée

Le baseline STLSQ ajuste une approximation du champ NODE `Ff` sur `Zf`, puis mesure la similarité au champ NODE sur le test. Il ne doit pas être confondu avec le baseline linéaire des vitesses mesurées.

| Seuil STLSQ | Termes moyens CPU | Termes moyens CUDA | Cosinus vs NODE CPU | Cosinus vs NODE CUDA |
|---:|---:|---:|---:|---:|
| 0.01 | 276.500 | 259.500 | 0.990910 | 0.990344 |
| 0.05 | 78.875 | 76.875 | 0.899098 | 0.837549 |
| 0.10 | 40.375 | 43.625 | 0.773735 | 0.761454 |
| 0.20 | 20.625 | 19.250 | 0.750026 | 0.635831 |
| 0.50 | 2.750 | 2.250 | 0.159066 | 0.158665 |

Les journaux rapportent des avertissements PySINDy indiquant qu'à certains seuils, tous les coefficients sont éliminés pour certaines sorties. Ces avertissements ne constituent pas un échec global du run, mais ils signalent que les seuils élevés conduisent parfois à des modèles entièrement nuls. Aucun seuil n'est modifié ici.

## 6. Interprétation permise

1. La répétabilité intra-CPU et intra-CUDA est confirmée pour deux lancements indépendants chacun, dans cette configuration et cet environnement.
2. Une différence numérique stable entre CPU et CUDA est confirmée.
3. Les résultats symboliques héritent d'une partie de cette différence : les métriques et certains supports changent entre périphériques.
4. Les journaux ne permettent pas encore d'attribuer cette différence à une opération particulière, à l'ordre des réductions flottantes, à un kernel ou à une autre cause d'implémentation.
5. Cette expérience ne démontre ni supériorité scientifique du GPU ni reproductibilité inter-environnements au sens général.
6. Aucun critère préenregistré, seuil ou résultat historique n'a été modifié.

## 7. Prochaine expérience diagnostique recommandée

Effectuer un test séparé, non officiel et sans remplacer les résultats précédents :

A. Créer une instance du réseau une seule fois sur CPU après fixation du seed, enregistrer le hash exact de chaque tenseur initial, puis transférer le même état initial vers CPU et CUDA.

B. Sur un même mini-batch fixe, comparer avant toute mise à jour : sorties avant, pertes, gradients, puis paramètres après une étape Adam. Enregistrer max-absolute-error, relative-error et cosine entre les gradients CPU/CUDA.

C. Capturer les mêmes mesures après quelques points fixes de l'entraînement (par exemple étapes 1, 2, 10, 50, 100), sans changer les hyperparamètres.

D. Enregistrer dans le manifeste les versions exactes de NumPy, SciPy, scikit-learn, PySINDy et les flags de déterminisme PyTorch/CUDA.

E. Garder l'audit STLSQ distinct : les différences STLSQ peuvent être une conséquence de champs NODE différents. Ne modifier aucun seuil avant cette analyse.

Ce test permettra de distinguer l'effet de l'initialisation, les différences de forward/backward et l'accumulation des écarts pendant l'optimisation.


## 8. Mise en œuvre du diagnostic suivant

Le notebook exploratoire `notebooks/colab/09_cpu_gpu_gradient_trace.ipynb` a été ajouté à la branche `chatgpt-audit`. Il vérifie le blob de `real_node.py`, construit un état initial unique sur CPU puis le copie à l'identique sur CPU et CUDA, et compare les gradients, pertes et paramètres aux étapes fixes jusqu'à la limite d'entraînement/arrêt anticipé. Il enregistre également les flags PyTorch/CUDA disponibles. Ce notebook est encore à exécuter ; aucun résultat de ce diagnostic n'est présumé dans le présent rapport.
