# Diagnostic déterministe CPU/GPU — résultats du Notebook 10

Date de l'archive : 2027-01-01 16:00:26 UTC  
Archive : `cpu_gpu_deterministic_layertrace_seed0-20270101T160041Z-1-001.zip`

## 1. Provenance et validation

Le manifeste confirme :
- branche `chatgpt-audit` ;
- commit d'exécution `782f71de6717f0f084647ececffebbeff01890a2` ;
- blob de `real_data/src/real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9` ;
- configuration SHA-256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` ;
- données préparées SHA-256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` ;
- seed 0, mêmes poids initiaux transférés sur CPU et CUDA ;
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA Tesla T4 ;
- 600 étapes exécutées sur chaque périphérique.

Le hash de l'état initial partagé est `f24d1dc57541d4a295a23aef5561c9742b1d0a2f8e203ef8449d3c77a196d19b`.

Les flags suivants étaient actifs :
- `torch.use_deterministic_algorithms(True)` ;
- `torch.backends.cudnn.deterministic=True` ;
- `torch.backends.cudnn.benchmark=False` ;
- TF32 désactivé pour matmul CUDA et cuDNN ;
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

## 2. Première divergence constatée

Au premier checkpoint, la sortie du premier module linéaire (`net.0`) est bit à bit identique entre CPU et CUDA. La première différence enregistrée apparaît après la première opération `Tanh` (`net.1`) :
- activation `net.0` : différence absolue maximale = 0 ;
- activation `net.1` : différence absolue maximale = 1.1920928955078125e-7, erreur relative L2 = 7.49e-8 ;
- gradient initial maximum en erreur relative L2 parmi les paramètres = 2.13e-7 ;
- paramètres après la première mise à jour : erreur relative L2 maximale = 1.35e-8.

Cela montre que les chemins CPU et CUDA commencent à différer à la précision flottante dans cette première passe avant/arrière, même avec les flags déterministes actifs. Le point précis observé est la sortie de `Tanh`; il ne prouve pas à lui seul que cette opération explique toute la divergence tardive.

## 3. Amplification au fil des mises à jour Adam

| Étape | Max erreur relative activations | Max erreur relative gradients | Min cosinus gradients parmi les paramètres | Max erreur relative paramètres après update |
|---:|---:|---:|---:|---:|
| 1 | 1.75e-7 | 2.13e-7 | ~1.000000 | 1.35e-8 |
| 10 | 5.88e-7 | 3.15e-7 | ~1.000000 | 5.86e-8 |
| 25 | 1.15e-6 | 2.41e-6 | ~1.000000 | 9.69e-8 |
| 50 | 9.15e-4 | 3.84e-3 | 0.999996 | 1.33e-5 |
| 75 | 2.99e-2 | 7.44e-2 | 0.997492 | 8.27e-4 |
| 100 | 2.76e-1 | 1.31 | 0.170978 | 9.99e-3 |
| 150 | 3.58e-1 | 1.65 | -0.871779 | 7.06e-2 |
| 200 | 3.80e-1 | 3.26 | -0.901245 | 1.20e-1 |
| 400 | 3.45e-1 | 4.92 | -0.858362 | 1.01e-1 |
| 600 | 4.34e-1 | 2.80 | -0.225060 | 1.88e-1 |

Les erreurs sont des maxima parmi les modules ou tenseurs indiqués, et les cosinus sont les minima par paramètre. Elles ne décrivent donc pas un seul tenseur agrégé. Les poids peuvent rester globalement proches en cosinus tandis que certaines différences de gradient et d'état Adam deviennent grandes.

L'écart de perte d'entraînement CPU/CUDA est nul à l'étape 1, de `1.436e-4` à l'étape 50, `8.434e-4` à l'étape 100 et `8.484e-2` à l'étape 600. À l'étape 100, l'écart de validation post-update atteint `4.868e-2`.

Les états `exp_avg` d'Adam divergent également : erreur relative maximale par paramètre `4.51e-3` à l'étape 50, `9.33e-1` à l'étape 100, et `1.55e1` à l'étape 600. Une erreur relative très grande peut en partie refléter une norme de référence faible ; il faut donc toujours la lire avec les normes et cosinus associés.

## 4. Interprétation

1. La différence d'initialisation est exclue pour ce test : les mêmes tenseurs initiaux ont été copiés.
2. Les flags déterministes activés n'ont pas produit une égalité bit à bit entre CPU et CUDA.
3. La première différence observée est très faible et apparaît à la sortie de la première activation Tanh, après une sortie linéaire initiale identique.
4. Cette différence croît au fil des mises à jour ; l'état de premier moment Adam et certains gradients divergent fortement après environ 75–150 étapes.
5. Les flags déterministes visent principalement à éviter des choix d'algorithmes non déterministes dans un environnement donné. Ils ne garantissent pas l'identité numérique inter-périphériques CPU/GPU.
6. Ce diagnostic ne prouve pas encore qu'Adam seul est la cause. Les différences de forward/backward, d'accumulation flottante, clipping des gradients et évolution des états d'optimiseur peuvent interagir.

## 5. Limites de ce test

- Une exécution CPU et une exécution CUDA seulement sous ces flags ; la répétabilité intra-périphérique sous flags activés n'a pas été testée ici.
- Le notebook est un instrumenteur exploratoire du même réseau et de la même fonction de perte ; il exécute 600 étapes fixes et ne reproduit pas le mécanisme d'arrêt anticipé/rechargement du meilleur état du runner officiel.
- Les valeurs d'activation, gradient, paramètres et états Adam doivent être interprétées en tenant compte de leurs instants de capture : les activations et gradients sont enregistrés avant le clip/update, paramètres et états Adam après l'update.
- Ce résultat ne justifie aucune modification des hyperparamètres, des seuils préenregistrés ou de l'article.

## 6. Prochain test recommandé

A. Refaire deux exécutions sur CPU et deux sur GPU avec les flags déterministes activés, dans des processus frais, pour vérifier la répétabilité intra-périphérique dans ce mode.

B. Faire un test opérateur isolé sur des entrées et poids identiques : `Linear`, `Tanh`, `Linear`, backward, puis comparaison des gradients. Un test float64 exploratoire pourra déterminer si l'écart initial vient principalement de la précision float32 ou de l'implémentation des opérations.

C. Ajouter une analyse du clipping : enregistrer la norme globale pré-clip, le facteur d'échelle effectivement appliqué et les gradients post-clip, ainsi que les moments Adam.

D. Garder les résultats des notebooks 07–10 comme diagnostics séparés. Ne pas choisir le GPU comme périphérique officiel uniquement parce que certaines métriques obtenues y sont meilleures.

Aucune modification du code scientifique officiel, de la configuration, des seuils ou de la pré-inscription n'est recommandée sur la seule base de ces résultats.


## 7. Notebook 11 — test isolé Linear/Tanh en float32/float64

Le notebook `notebooks/colab/11_cpu_gpu_linear_tanh_precision.ipynb` a été ajouté sur `chatgpt-audit`. Il réutilise le jeu préparé vérifié, le train subset seed 0 et un unique état initial de réseau construit en float32 puis converti en float64 afin de comparer les deux précisions à partir des mêmes valeurs de paramètres. Il compare : (i) Linear isolé avec mêmes entrées, poids, biais et upstream gradient ; (ii) Tanh isolé avec exactement le même tenseur préactivation CPU copié sur CUDA ; (iii) le MLP complet et sa perte/gradients sur le train. Le test s'exécute en float32 et float64 sous flags déterministes, TF32 désactivé. Les sorties sont dans `MyDrive/neural_ode_symbolic/cpu_gpu_operator_test_seed0/operator_precision_manifest.json`.

Ce notebook n'a pas encore été exécuté. Aucune conclusion sur le bénéfice de float64 ou la responsabilité de Tanh ne doit être tirée avant l'analyse du manifeste.


## 8. Résultats du Notebook 11 — Linear/Tanh isolés, float32/float64

Archive : `cpu_gpu_operator_test_seed0-20270101T162257Z-1-001.zip`. Manifeste créé le `2027-01-01T16:22:11Z`.

Le protocole est cohérent avec les contrôles requis : même état initial float32 CPU converti en float64 pour les deux périphériques, mêmes entrées pour les opérateurs isolés, données/configuration/code vérifiés, flags déterministes actifs, TF32 désactivé, T4 Tesla.

### Résultats opérateurs isolés

| Opération / mesure | float32 CPU-GPU | float64 CPU-GPU |
|---|---:|---:|
| Linear forward max abs | 0 | 0 |
| Linear grad-input relative L2 | 1.663e-7 | 0 |
| Linear grad-weight relative L2 | 1.826e-7 | 3.695e-16 |
| Linear grad-bias relative L2 | 5.114e-8 | 9.416e-17 |
| Tanh forward max abs | 1.192e-7 | 1.110e-16 |
| Tanh grad-input relative L2 | 4.167e-8 | 5.015e-17 |

### Résultats MLP complet, une passe avant/arrière

| Mesure | float32 | float64 |
|---|---:|---:|
| Max erreur relative L2 des activations | 1.745e-7 | 2.004e-16 |
| Max erreur relative L2 des gradients de paramètres | 2.130e-7 | 3.021e-16 |
| Écart absolu de perte totale | 1.907e-6 | 7.105e-15 |
| Écart absolu de perte vitesse | 1.907e-6 | 7.105e-15 |

Les chiffres de float64 sont à l'ordre de la précision machine double pour ces opérations et entrées. L'expérience soutient fortement que les écarts opérateur CPU/CUDA du MLP sont très réduits en double précision. Elle ne prouve pas encore que l'entraînement complet de 600 époques ou la distillation complète devient stable, car le Notebook 11 ne fait pas évoluer les poids avec Adam.

La différence observée sur `Tanh` float32 (environ (10^{-7})) existe également sur `Linear` backward (environ (10^{-7})). Il serait donc incorrect d'attribuer la divergence tardive à Tanh seule. Le forward Linear isolé est identique ici ; le backward et les réductions ont de faibles écarts float32.

### Conclusion encadrée

Ces résultats sont une preuve opératoire (une passe) que float64 réduit fortement les différences CPU/CUDA pour le MLP et les gradients sur l'échantillon contrôlé. Ils ne justifient pas à eux seuls un changement de précision du projet officiel : le coût mémoire/temps, la stabilité de l'optimisation complète et la fidélité des métriques doivent encore être mesurés. La prochaine expérience proposée est un entraînement complet float32/float64 CPU/CUDA, avec état initial identique et protocole de perte/Adam identique, en conservant ce test comme diagnostic séparé.


## 9. Test suivant — entraînement complet float32/float64

Le Notebook 12 `notebooks/colab/12_cpu_gpu_full_training_precision.ipynb` a été ajouté. Il exécute CPU/CUDA dans les deux précisions, avec le même état initial et des checkpoints comprenant gradients, clipping, paramètres, moments Adam et validation. Pour isoler l'effet du périphérique, le scalaire de normalisation est partagé entre CPU et CUDA pour chaque dtype ; le rapport de résultats devra donc préciser que ce test ne reproduit pas exactement le calcul de normalisation local du runner officiel. Le notebook n'a pas encore été exécuté.
