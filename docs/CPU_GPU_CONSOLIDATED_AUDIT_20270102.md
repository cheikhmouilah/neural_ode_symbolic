# Rapport consolidé — audit numérique CPU/T4 des Notebooks 07 à 18

**Projet :** neural_ode_symbolic  
**Périmètre :** apprentissage Neural ODE sur Pancreas E15.5, seed 0  
**Branche :** chatgpt-audit  
**Date :** 2 janvier 2027  
**Statut :** diagnostics techniques complémentaires ; protocole scientifique officiel inchangé.

## Résumé exécutif

Les expériences 07 à 18 établissent un constat cohérent pour le cas étudié : les entraînements CPU et NVIDIA Tesla T4 sont répétables à l'intérieur d'un même périphérique dans les répétitions testées, mais leurs trajectoires indépendantes peuvent différer entre périphériques.

Les différences initiales float32 sont faibles. Elles peuvent toutefois croître au cours des mises à jour successives. Les tests depuis un état partagé (Notebooks 14 et 15) trouvent des écarts locaux extrêmement faibles, tandis que les trajectoires indépendantes (16 et 17) divergent. Le Notebook 18 confirme que cette divergence demeure observable quand la fonction d'entraînement officielle calcule sa propre normalisation sur chaque périphérique.

Cette série étaye une divergence de trajectoires CPU/T4 pour seed 0 et cet environnement. Elle n'identifie pas une cause unique et ne démontre ni supériorité scientifique du GPU, ni invalidité des résultats historiques, ni défaut du runner. Tous ces essais restent des diagnostics et ne remplacent pas les critères préenregistrés.

## 1. Données et configuration communes

| Élément | Valeur |
|---|---|
| Jeu de données | Pancreas E15.5 |
| Cellules | 3 696 |
| Gènes | Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe |
| Split | 2 270 train / 641 validation / 785 test |
| Sous-échantillon train du runner | 1 816 observations (80 %) |
| Réseau | MLP 8–64–64–8, Tanh |
| Optimiseur / taux | Adam / 0,003 |
| Limite / patience | 600 époques / 80 |
| Régularisation | lambda = 0,001, magnitude |
| Clipping | norme maximale 5,0 |
| Seed | 0 |

Références d'intégrité communes :
- prepared.npz SHA-256 : 5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599
- real_pancreas.json SHA-256 : a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d
- blob real_node.py : 102856c6baa31b9883516c05adfae78834bd39b9

Les archives Colab indiquent Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0 et Tesla T4. La version Python 3.13 ne correspond pas strictement à la borne <3.13 de l'environnement Conda audité ; cette différence d'environnement doit être documentée.

## 2. Synthèse des expériences 07–18

| Notebook | Objet et résultat essentiel | Limite d'interprétation |
|---|---|---|
| 07 — replay | NODE cosine test : 0,510754 CPU et 0,570721 T4 ; baseline linéaire commun : 0,587693. | L'état initial n'était pas encore hashé explicitement dans le manifeste. |
| 08 — répétabilité | Deux répétitions CPU et deux CUDA donnent des résultats sérialisés identiques au sein de chaque périphérique, hors durées. Les métriques CPU/T4 restent différentes. | Deux répétitions et un seed seulement. |
| 09 — trace gradients | Après un état initial partagé, écarts très faibles au départ, croissance visible vers 50–100 étapes, divergence importante ensuite. | Instrumentation exploratoire ; états Adam incomplets et décalage avant/après update dans certaines captures. |
| 10 — trace déterministe par couche | Même avec les flags déterministes, une petite différence float32 apparaît ; la première différence suivie se situe après Tanh. | Ne permet pas d'attribuer toute la divergence à Tanh. |
| 11 — Linear/Tanh isolés | Écarts float32 de l'ordre de 1e-7 ; écarts float64 proches de la précision machine double. | Passe avant/arrière isolée, sans entraînement Adam prolongé. |
| 12 — entraînement par précision | Float64 retarde les écarts initiaux, mais les trajectoires indépendantes divergent aussi à long terme. | Normalisation CPU partagée ; expérience diagnostique. |
| 13 — répétabilité float64 | Deux répétitions par périphérique identiques aux checkpoints enregistrés ; séparation CPU/T4 vers les étapes 190–200. | Checkpoints échantillonnés ; normalisation partagée. |
| 14 — état partagé / Adam | Forward/backward depuis le même état et update Adam à gradient commun : écarts proches de la précision machine. | Ne mesure pas l'évolution de deux trajectoires autonomes. |
| 15 — pas synchronisé | Aucun dépassement des tolérances diagnostiques sur 600 étapes depuis des états communs. | CUDA est resynchronisé depuis CPU à chaque étape. |
| 16 — trajectoires indépendantes float64 | Divergence cumulative, mais seuil relatif commun franchi plus tard qu'en float32. | Normalisation CPU partagée. |
| 17 — trajectoires indépendantes float32 | Seuils relatifs franchis tôt, entre les étapes 32 et 51 selon l'état suivi. | Normalisation CPU partagée ; la divergence finale n'est pas supérieure pour toutes les métriques. |
| 18 — fonction officielle, normalisation native | Divergence mesurable malgré la normalisation propre à chaque périphérique. | Une exécution par périphérique ; apprentissage NODE seulement, sans toute la distillation. |

## 3. Résultats structurants

### 3.1 Replay et répétabilité (07–08)

| Mesure | CPU | T4 |
|---|---:|---:|
| NODE cosine test | 0,510754 | 0,570721 |
| NODE cosine validation | 0,652848 | 0,684757 |
| NODE cosine train | 0,640884 | 0,702350 |
| NODE NRMSE test | 0,036276 | 0,035436 |
| Baseline linéaire cosine test | 0,587693 | 0,587693 |
| Symbolique vs NODE cosine | 0,845961 | 0,866811 |

Le baseline linéaire reste supérieur au NODE sur le cosine test dans les deux exécutions. Il ne faut pas interpréter le meilleur score NODE du T4 comme une preuve de supériorité générale du GPU.

Le Notebook 08 trouve une répétabilité intra-périphérique pour deux lancements CPU et deux lancements CUDA : modèles, équations, métriques, supports symboliques et résultats STLSQ sont égaux au sein de chaque périphérique, hors durées. Entre CPU et CUDA, certains supports diffèrent ; le Jaccard inter-périphériques est 0,761905 pour la distillation et 0,789474 pour l'identification directe.

### 3.2 Opérations et précision (09–13)

Le Notebook 09 rapporte un gradient relatif L2 de l'ordre de 1e-7 à l'étape 1, encore quasi identique à l'étape 10, puis environ 3,26e-3 à l'étape 50 et 1,29 à l'étape 100. Le Notebook 10 localise une première différence suivie après Tanh, avec un écart absolu maximal de 1,192e-7 en float32. Cependant, le backward de Linear présente également de faibles écarts : Tanh seule n'est pas désignée comme cause.

Le Notebook 11 mesure notamment :
- Linear forward : différence absolue maximale 0 en float32 ;
- Linear grad-weight : erreur relative L2 1,826e-7 en float32 et 3,695e-16 en float64 ;
- Tanh forward : différence absolue maximale 1,192e-7 en float32 et 1,110e-16 en float64 ;
- MLP complet, gradients : erreur relative L2 maximale 2,130e-7 en float32 et 3,021e-16 en float64.

Dans le Notebook 12, les meilleures validations enregistrées sont CPU float32 0,661691 (époque 599), CUDA float32 0,673413 (599), CPU float64 0,634309 (589) et CUDA float64 0,654962 (598). Float64 retarde la divergence, mais ne la supprime pas à 600 étapes. Le Notebook 13 confirme l'égalité des répétitions float64 à l'intérieur de chaque périphérique sur les checkpoints enregistrés et situe l'amplification inter-périphériques autour des étapes 190–200.

### 3.3 État partagé contre trajectoires indépendantes (14–17)

Le Notebook 14 réévalue des états float64 strictement communs aux étapes 160, 180, 190, 195 et 200. Les écarts relatifs de gradient restent de l'ordre de 1e-14 ; les mises à jour Adam isolées à gradient commun ont des différences de paramètres de l'ordre de 1e-18, avec moments égaux dans les modes testés.

Le Notebook 15 répète ce contrôle à chaque étape d'une trajectoire CPU de 600 pas. Aucun indicateur ne dépasse les tolérances diagnostiques relatives 1e-10 et absolues 1e-12. Mais il ne s'agit pas d'une trajectoire GPU autonome : CUDA est resynchronisé depuis CPU avant chaque pas.

Dans les trajectoires autonomes 16 et 17, sans resynchronisation après l'initialisation, le premier dépassement d'un seuil relatif commun de 1e-5 intervient comme suit :

| Quantité | Float64 | Float32 |
|---|---:|---:|
| Gradient avant clipping | 175 | 32 |
| Gradient après clipping | 175 | 34 |
| Paramètres | 201 | 51 |
| Adam exp_avg | 173 | 34 |
| Adam exp_avg_sq | 196 | 40 |
| Perte relative | 190 | 41 |
| Validation relative | 193 | 44 |

La divergence relative apparaît donc plus tôt en float32. Cela ne signifie pas que les écarts finaux sont systématiquement plus grands en float32 : l'écart relatif L2 des paramètres à la dernière étape est d'environ 16,60 % en float32 et 16,69 % en float64. Ces protocoles utilisent une normalisation CPU partagée et ne sont pas le runner officiel.

## 4. Notebook 18 — runner officiel et normalisation native

### 4.1 Provenance et intégrité de l'archive

L'archive examinée contient un manifeste final, une trace CSV de 600 lignes et un NPZ de 104 snapshots. Les SHA-256 du CSV et du NPZ correspondent au manifeste ; aucun NaN ou Inf n'a été détecté dans les snapshots.

- Notebook blob : 67ec4efce56aaa14fcf29a7fc38a1bc4f4ad5f8d
- real_node.py blob : 102856c6baa31b9883516c05adfae78834bd39b9
- run_real_impl.py blob : 81d52e03afcc98fc56b4e0d745ca17a4c5c52497
- Données et configuration : empreintes communes indiquées en section 1.

Le test appelle directement la fonction officielle real_node.train_vel_node, avec les mêmes données, seed, configuration et lambda que l'appel NODE du runner. C'est un test de cette fonction avec instrumentation d'observation ; il ne couvre pas toute la chaîne de distillation symbolique.

### 4.2 Normalisation et environnement observés

La normalisation est calculée nativement sur chaque périphérique :
- CPU : 0,003066561884315444 ;
- CUDA : 0,0030665616514848003 ;
- différence absolue : 2,3283064365386963e-10.

L'état initial CPU/CUDA est déclaré exactement égal, sans resynchronisation ensuite. Les deux exécutions atteignent 600 époques.

Le manifeste indique les valeurs suivantes : algorithmes déterministes désactivés, cuDNN déterministe désactivé, TF32 matmul désactivé, TF32 cuDNN activé et CUBLAS_WORKSPACE_CONFIG non défini. Ce profil diffère de celui de plusieurs diagnostics précédents qui avaient activé les flags déterministes.

### 4.3 Résultats

| Mesure | CPU | T4 |
|---|---:|---:|
| Meilleure validation | 0,6616907119750977 | 0,6383245587348938 |
| Époque du meilleur état | 599 | 571 |
| Époques exécutées | 600 | 600 |
| Normalisation | 0,003066561884315444 | 0,0030665616514848003 |

À l'époque 600, l'écart relatif L2 des paramètres est 0,0503941 (5,0394 %), l'écart L2 absolu 0,3852212 et la différence maximale absolue 0,0968899.

| État suivi | Premier relatif L2 > 1e-5 | Premier maximum absolu > 1e-6 |
|---|---:|---:|
| Gradient après clipping | 32 | 17 |
| Adam exp_avg | 34 | 32 |
| Adam exp_avg_sq | 40 | 39 |
| Paramètres | 51 | 45 |

Les maxima relatifs ne surviennent pas tous à la dernière époque : gradient post-clipping 4,38764 à l'époque 237 ; exp_avg 16,6305 à l'époque 598 ; exp_avg_sq 0,447608 à l'époque 175. La différence absolue maximale de validation dans la trace est 0,0582745 à l'époque 161.

La divergence persiste donc avec la normalisation native. L'écart de paramètres final du Notebook 18 (5,04 %) est inférieur à celui du Notebook 17 (16,60 %), mais ces tests ne sont pas directement comparables : le Notebook 17 utilise une normalisation CPU partagée et des flags déterministes activés, tandis que le Notebook 18 appelle la fonction officielle avec normalisation locale et flags par défaut. On ne peut pas attribuer cette différence de magnitude à une seule de ces variations.

## 5. Conclusions et limites

### Conclusions étayées
1. Les répétitions testées sont reproductibles à l'intérieur de chaque périphérique.
2. Les résultats CPU et T4 du replay ne sont pas identiques.
3. De petites différences float32 peuvent être amplifiées lorsque les trajectoires évoluent indépendamment.
4. Float64 retarde le franchissement des seuils relatifs dans le protocole contrôlé étudié.
5. Depuis un état commun, les calculs locaux float64 et l'update Adam isolé sont extrêmement proches dans les tests réalisés.
6. La divergence demeure visible avec la fonction officielle et la normalisation native du Notebook 18.

### Non démontré
- qu'une opération précise (Tanh, Linear, Adam, clipping, réduction ou normalisation) est la cause unique ;
- que le GPU est scientifiquement supérieur au CPU ;
- que le runner comporte un bug ou que les résultats historiques sont invalides ;
- que la même amplitude sera retrouvée sur d'autres seeds, cartes GPU, versions logicielles ou systèmes ;
- que le Notebook 18 reproduit l'intégralité de la distillation et des analyses en aval.

## 6. Recommandations

1. Conserver les Notebooks 07–18, leurs manifestes et leurs archives comme dossier d'audit séparé.
2. Ne pas modifier le runner de production, la configuration, les seuils préenregistrés, les résultats historiques ou le manuscrit sur la seule base de ces diagnostics.
3. Ne pas choisir le périphérique à partir du meilleur score d'une seule paire d'exécutions seed 0.
4. Pour une attribution plus fine, prévoir un protocole factoriel séparant dtype, flags déterministes, politique de normalisation et backend, avec plusieurs répétitions par périphérique.
5. Dans l'article IEEE TCBB, présenter ces observations, si elles sont retenues, comme analyse complémentaire de reproductibilité numérique, distincte des résultats préenregistrés.

## 7. Rapports et notebooks détaillés

- [Notebook 07 — replay](../notebooks/colab/07_cpu_gpu_replay.ipynb)
- [Notebook 08 — répétabilité](../notebooks/colab/08_cpu_gpu_repeatability.ipynb) · [rapport](CPU_GPU_REPEATABILITY_FINDINGS_20270101.md)
- [Notebook 09 — trace gradients](../notebooks/colab/09_cpu_gpu_gradient_trace.ipynb)
- [Notebook 10 — trace déterministe](../notebooks/colab/10_cpu_gpu_deterministic_layertrace.ipynb) · [résultats](DETERMINISTIC_CPU_GPU_TRACE_RESULTS_20270101.md)
- [Notebook 11 — opérateurs](../notebooks/colab/11_cpu_gpu_linear_tanh_precision.ipynb) · [résultats](OPERATOR_PRECISION_CPU_GPU_RESULTS_20270101.md)
- [Notebook 12 — entraînement par précision](../notebooks/colab/12_cpu_gpu_full_training_precision.ipynb) · [résultats](FULL_TRAINING_PRECISION_CPU_GPU_RESULTS_20270101.md)
- [Notebook 13 — répétabilité float64](../notebooks/colab/13_cpu_gpu_float64_transition_repeatability.ipynb) · [résultats](FLOAT64_TRANSITION_REPEATABILITY_RESULTS_20270101.md)
- [Notebook 14 — état partagé/Adam](../notebooks/colab/14_cpu_gpu_shared_state_adam_forensics.ipynb) · [résultats](SHARED_STATE_ADAM_FORENSICS_RESULTS_20270101.md)
- [Notebook 15 — rejeu synchronisé](../notebooks/colab/15_cpu_gpu_synchronized_multistep.ipynb) · [protocole](CPU_GPU_SYNCHRONIZED_MULTISTEP_PROTOCOL_20270101.md) · [résultats](CPU_GPU_SYNCHRONIZED_MULTISTEP_RESULTS_20270101.md)
- [Notebook 16 — trajectoires indépendantes float64](../notebooks/colab/16_cpu_gpu_independent_float64.ipynb) · [résultats](CPU_GPU_INDEPENDENT_FLOAT64_RESULTS_20270101.md)
- [Notebook 17 — trajectoires indépendantes float32](../notebooks/colab/17_cpu_gpu_independent_float32.ipynb) · [résultats](CPU_GPU_INDEPENDENT_FLOAT32_RESULTS_20270101.md)
- [Notebook 18 — runner officiel](../notebooks/colab/18_cpu_gpu_official_runner_native_norm.ipynb) · [protocole](CPU_GPU_OFFICIAL_RUNNER_NATIVE_NORM_PROTOCOL_20270101.md)
