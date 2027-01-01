# Audit ciblé CPU/GPU et STLSQ — replay Pancreas seed 0

Date : 2027-01-01  
Branche examinée : `chatgpt-audit`  
Commit exécuté sur CPU et CUDA : `ebd3c041d3c27f1847051b74fedffab9d37eba5d`  
Nature : diagnostic technique, **pas une campagne officielle**.

## 1. Périmètre et intégrité des entrées

Les deux exécutions terminent avec le code retour 0. Le manifeste `comparison.json` confirme :

- même commit CPU/CUDA ;
- même configuration `real_pancreas.json`, SHA-256 `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` ;
- même `prepared.npz`, SHA-256 `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` ;
- seed 0, 3 696 cellules, 8 gènes, split 2270/641/785 ;
- GPU déclaré : NVIDIA Tesla T4 ; périphérique rapporté par le résultat : CPU / CUDA selon l'exécution.

Les deux environnements utilisent Python 3.13.18 et PyTorch 2.14.1+cu130 (CUDA 13.0). Le fichier `environment.yml` du dépôt borne Python à <3.13 : l'environnement Colab utilisé n'est donc pas strictement conforme à cette déclaration de dépendances. Cette différence doit être conservée dans le dossier d'audit ; elle ne prouve pas à elle seule l'origine de l'écart.

## 2. Constat sur le déterminisme de l'entraînement

Dans `real_data/src/real_node.py`, `train_vel_node()` appelle `torch.manual_seed(seed)` et utilise `np.random.default_rng(seed)` pour le sous-échantillonnage. Le réseau est initialisé avant son transfert vers le périphérique.

En revanche, le code n'active pas explicitement :
- `torch.use_deterministic_algorithms(True)` ;
- `torch.backends.cudnn.deterministic = True` ;
- `torch.backends.cudnn.benchmark = False` ;
- une configuration `CUBLAS_WORKSPACE_CONFIG` avant le lancement du processus.

Les journaux montrent la même perte initiale, puis une divergence progressive :

| Époque | CPU train_vel | CUDA train_vel | CPU val_vel | CUDA val_vel |
|---:|---:|---:|---:|---:|
| 0 | 31.0006 | 31.0006 | 9.6614 | 9.6614 |
| 100 | 0.3806 | 0.3533 | 1.4275 | 1.3963 |
| 200 | 0.2709 | 0.2698 | 1.1798 | 1.1952 |
| 300 | 0.2234 | 0.2165 | 0.9790 | 0.9554 |
| 400 | 0.2060 | 0.1978 | 0.8721 | 0.8406 |
| 500 | 0.1835 | 0.1729 | 0.7150 | 0.7228 |

Le modèle CPU sélectionne l'époque 599 (meilleure validation 0.66169), tandis que CUDA sélectionne l'époque 571 (0.63832). Les normes de normalisation sont presque identiques (0.003066561884 contre 0.003066561651).

**Interprétation limitée :** la divergence apparaît dans la boucle d'entraînement et se propage à la distillation. Les données, la configuration et le seed sont communs. Les différences d'arrondi et d'ordonnancement des opérations numériques sur les périphériques sont une hypothèse plausible, mais ce seul replay ne permet pas de l'établir comme cause. Il faut d'abord mesurer la répétabilité CPU-CPU et CUDA-CUDA.

## 3. Résultats de haut niveau CPU/CUDA

| Métrique | CPU | CUDA T4 | Différence absolue |
|---|---:|---:|---:|
| NODE cosine test | 0.510754 | 0.570721 | 0.059967 |
| NODE cosine validation | 0.652848 | 0.684757 | 0.031910 |
| NODE NRMSE test | 0.036276 | 0.035436 | 0.000840 |
| Baseline linéaire cosine test | 0.587693 | 0.587693 | 0 |
| Symbolique vs NODE cosine test | 0.845961 | 0.866811 | 0.020850 |
| Symbolique vs mesuré cosine test | 0.436360 | 0.491486 | 0.055127 |
| R7 ratio | 0.854345 | 0.861168 | 0.006823 |

Le baseline linéaire est identique, mais il reste supérieur au NODE sur le cosine test dans les deux exécutions. Le NODE ne dépasse donc pas ce baseline dans ce replay.

Les structures symboliques ne sont pas identiques : le premier modèle (équation de Ghrl) diffère entre CPU et CUDA, alors que plusieurs autres structures sont identiques. Le Jaccard global distillé/direct reste 0.645833 dans les deux résultats, mais ce nombre ne mesure pas l'identité des structures CPU et CUDA.

## 4. Audit du baseline STLSQ

Le code `stlsq_baseline()` dans `real_data/scripts/run_real_impl.py` :
1. construit une bibliothèque avec constante, termes linéaires, termes quadratiques et candidats Hill ;
2. calcule la norme L2 de chaque colonne de la bibliothèque ;
3. ajuste PySINDy `STLSQ(threshold=thr, alpha=1e-6)` sur la bibliothèque normalisée ;
4. teste cinq seuils : 0.01, 0.05, 0.1, 0.2, 0.5 ;
5. rapporte le nombre moyen de termes non nuls et la similarité avec le champ NODE.

| Seuil STLSQ | CPU termes moyens | CPU cosine vs NODE | CUDA termes moyens | CUDA cosine vs NODE |
|---:|---:|---:|---:|---:|
| 0.01 | 276.500 | 0.990910 | 259.500 | 0.990344 |
| 0.05 | 78.875 | 0.899098 | 76.875 | 0.837549 |
| 0.1 | 40.375 | 0.773735 | 43.625 | 0.761454 |
| 0.2 | 20.625 | 0.750026 | 19.250 | 0.635831 |
| 0.5 | 2.750 | 0.159065 | 2.250 | 0.158666 |

### Interprétation des avertissements PySINDy

Les journaux contiennent des avertissements indiquant que le seuil est trop élevé et élimine tous les coefficients. Il ne faut pas conclure que **tout** le baseline est nul : les résultats agrégés montrent encore des termes non nuls en moyenne, y compris 2.25 à 2.75 termes au seuil 0.5. L'avertissement concerne au moins certaines régressions par variable cible, pas nécessairement toutes.

Le résultat STLSQ change entre CPU et CUDA, ce qui est cohérent avec le fait que ses cibles `Ff` sont évaluées par le champ NODE entraîné, différent sur les deux périphériques. Il ne s'agit donc pas d'un test indépendant de l'écart d'entraînement.

Le seuil 0.01 produit une bibliothèque très dense (environ 260–277 termes moyens) et une similarité élevée avec le NODE. Cette similarité n'est pas une preuve de meilleure qualité scientifique : STLSQ est ici évalué par rapport au champ NODE, pas directement par rapport aux vitesses mesurées ni à une vérité terrain. Il ne faut pas sélectionner un seuil après observation pour améliorer artificiellement la comparaison.

## 5. Conclusions provisoires

1. Le replay est techniquement réussi sur CPU et Tesla T4.
2. Les entrées et le commit sont identiques.
3. Le NODE diverge au cours de l'optimisation ; le déterminisme inter-périphérique n'est pas établi.
4. Le baseline linéaire reste supérieur au NODE sur la métrique de test observée.
5. STLSQ est sensible au seuil et à la sortie du NODE ; les avertissements ne signifient pas que toutes ses régressions sont nulles.
6. Ces résultats sont un diagnostic seed 0 et ne doivent pas remplacer les résultats historiques ni être présentés comme une campagne officielle.

## 6. Protocole de diagnostic recommandé — sans modifier le protocole scientifique

### A. Répétabilité intra-périphérique

Répéter deux fois le seed 0 sur CPU et deux fois sur le même T4, dans des clones propres, avec le même commit, les mêmes données et la même configuration. Comparer les métriques, les structures et les paramètres du modèle ; exclure les temps d'exécution des comparaisons d'égalité.

- Si CPU-CPU ou T4-T4 divergent, examiner d'abord l'aléatoire résiduel, les processus et les dépendances.
- Si chaque périphérique est stable en interne mais CPU et T4 diffèrent, examiner les noyaux numériques et la précision inter-périphérique.

### B. Essai déterministe séparé

Dans un essai diagnostic distinct, configurer avant le démarrage du processus CUDA `CUBLAS_WORKSPACE_CONFIG=:4096:8`, puis activer dans le processus `torch.use_deterministic_algorithms(True)`, désactiver cuDNN benchmark et activer cuDNN deterministic. Consigner les éventuelles erreurs d'opérations non déterministes. Ne pas modifier la campagne historique ni écraser les fichiers actuels.

### C. Instrumentation STLSQ

Dans une copie d'audit isolée, consigner pour chaque seuil et chaque variable cible :
- nombre de coefficients non nuls ;
- norme des coefficients ;
- indicateur de régression entièrement nulle ;
- avertissements PySINDy ;
- similarité au champ NODE et, séparément, similarité aux vitesses mesurées.

Ne pas changer les seuils préenregistrés ni sélectionner un nouveau seuil sur le test.

## 7. Fichiers sources examinés

- `real_data/src/real_node.py` — initialisation, entraînement et gestion des checkpoints.
- `real_data/scripts/run_real_impl.py` — construction et évaluation STLSQ.
- `real_data/configs/real_pancreas.json` — paramètres et seuils préenregistrés.
- `environment.yml` et `requirements.txt` — contraintes d'environnement.
- Archive de replay : `cpu_seed0.json`, `cuda_seed0.json`, `cpu.log`, `cuda.log`, `comparison.json`.

Aucun script scientifique, seuil, résultat historique, fichier de préenregistrement ou branche `main`/`cloud-migration` n'a été modifié dans le cadre de cet audit.
