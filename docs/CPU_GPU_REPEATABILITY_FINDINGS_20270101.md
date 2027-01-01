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


## 9. Résultats du Notebook 09 — trace des gradients

Archive examinée : `cpu_gpu_gradient_trace_seed0-20270101T155241Z-1-001.zip`.
Manifeste créé le `2027-01-01T15:50:51Z`.
Le commit d'exécution est `8e91a1ed6fa43e532c02bb7b32152dc3de52b8ed`, et le blob de `real_node.py` correspond au code audité. Les hashes de configuration et des données correspondent aux références déjà vérifiées. Le même état initial a été copié sur les deux périphériques (SHA-256 commun fourni dans le manifeste). Les deux parcours ont exécuté 600 étapes.

### Indices de divergence

| Étape | Gradient relative L2 | Gradient cosine | Paramètre relative L2 | Perte d'entraînement CPU/GPU |
|---:|---:|---:|---:|---:|
| 1 | 1.69e-7 | ~1 | 1.15e-8 | 31.029272 / 31.029272 |
| 2 | 2.43e-7 | ~1 | 2.11e-8 | 5.6080146 / 5.6080141 |
| 10 | 2.41e-7 | ~1 | 4.77e-8 | 2.3264959 / 2.3264954 |
| 50 | 0.003259 | 0.999996 | 5.88e-6 | 0.436571 / 0.436714 |
| 100 | 1.285687 | 0.198617 | 0.002808 | 0.348175 / 0.349018 |
| 200 | 2.837589 | -0.818911 | 0.029409 | 0.251479 / 0.279831 |
| 300 | 1.064041 | 0.115752 | 0.029787 | 0.218532 / 0.201015 |
| 400 | 3.311281 | -0.598639 | 0.033418 | 0.196198 / 0.221067 |
| 500 | 1.300968 | -0.807607 | 0.037664 | 0.173134 / 0.171118 |
| 600 | 2.265439 | -0.088297 | 0.050394 | 0.177549 / 0.262389 |

Les gradients sont quasi identiques jusqu'à l'étape 10. Un écart mesurable apparaît à l'étape 50 et les gradients diffèrent fortement à l'étape 100. Les pertes de validation diffèrent déjà de 0.04868 à l'étape 100. Les paramètres demeurent plus proches en cosinus (0.99873 à l'étape 600), mais leur différence relative L2 atteint 5.04%.

Les valeurs du gradient et de la perte sont capturées avant l'appel à `opt.step()`, alors que les snapshots des paramètres aux mêmes index sont capturés après `opt.step()`. Les comparer directement au même index comporte donc un décalage d'une mise à jour ; cette convention devra être corrigée dans le prochain instrumenteur.

### Flags de calcul observés

- `torch.are_deterministic_algorithms_enabled() = false`
- `torch.backends.cudnn.deterministic = false`
- `torch.backends.cudnn.benchmark = false`
- `torch.backends.cuda.matmul.allow_tf32 = false`
- `torch.backends.cudnn.allow_tf32 = true`
- `CUBLAS_WORKSPACE_CONFIG` non défini.

Ces flags sont des observations de l'environnement. Ils ne prouvent pas à eux seuls la cause de la divergence. Le chemin MLP utilise principalement des opérations linéaires/matmul ; le flag cuDNN TF32 ne suffit donc pas à expliquer les écarts.

### Lecture prudente

Le même état initial élimine une différence d'initialisation des paramètres comme explication de ce test contrôlé. Les petites différences flottantes des premières opérations peuvent être amplifiées au fil des mises à jour Adam. Toutefois, le manifeste ne contient pas les normes de gradient par couche, les états Adam (`exp_avg`, `exp_avg_sq`), ni des checkpoints d'activation détaillés. Il ne permet pas de déterminer si le cosinus de gradient faible/négatif provient d'une forte différence de direction ou de gradients de norme très faible dans certaines étapes.

La meilleure validation observée est `0.6616907` côté CPU à l'époque 599 et `0.6383246` côté CUDA à l'époque 571. Il s'agit des minima de validation par exécution ; la ligne de validation à l'étape 600 du tableau est la valeur de la boucle à cette étape, avant le rechargement final du meilleur état.

### Mise à jour du plan

La prochaine analyse doit enregistrer, à la même convention temporelle (avant/après mise à jour), par couche et pour chaque étape :
1. sorties du réseau et perte ;
2. normes L2 des gradients, différences max absolues, erreur relative et cosinus ;
3. paramètres avant et après mise à jour ;
4. `exp_avg` et `exp_avg_sq` d'Adam ;
5. normes avant/après `clip_grad_norm_` ;
6. versions et flags de précision/déterminisme.

Il faut ensuite lancer un contrôle séparé avec les flags de déterminisme activés (dans une session Python fraîche, en définissant `CUBLAS_WORKSPACE_CONFIG` avant l'import/initialisation CUDA). Ne pas activer ces flags silencieusement dans le runner officiel et ne pas modifier les hyperparamètres ou seuils préenregistrés. Aucune correction du code scientifique n'est justifiée à partir de la seule trace actuelle.


## 10. Notebook suivant

Le notebook exploratoire `notebooks/colab/10_cpu_gpu_deterministic_layertrace.ipynb` a été ajouté et vérifié au format notebook 4. Il active `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` (avant l'import de PyTorch) et désactive TF32. Il force un état initial CPU partagé et collecte les activations par module, gradients par paramètre avant/après clipping, paramètres avant/après mise à jour, moments Adam et validation. Il doit être lancé dans un runtime Colab fraîchement redémarré pour garantir que la configuration cuBLAS soit prise en compte. Il n'a pas encore été exécuté ; aucun résultat n'est anticipé.
