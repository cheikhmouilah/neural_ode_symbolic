# Notebook 16 — Protocole de deux trajectoires indépendantes CPU/T4 en float64

**Date de préparation :** 2027-01-01  
**Statut :** notebook créé et contrôlé ; exécution Colab en attente.  
**Branche :** `chatgpt-audit`  
**Notebook :** [16_cpu_gpu_independent_float64.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/16_cpu_gpu_independent_float64.ipynb)

## 1. Question étudiée

Le Notebook 15 comparait 600 calculs CPU/CUDA depuis un même état pré-étape, en recopiant le modèle et l'état Adam CPU sur CUDA avant chaque pas. Il n'a détecté aucun écart supérieur aux tolérances numériques utilisées dans ce diagnostic.

Le Notebook 16 retire volontairement cette resynchronisation après l'état initial. Il teste si de très petites différences numériques peuvent être réinjectées dans les paramètres et les moments Adam, puis s'amplifier au fil de deux trajectoires d'entraînement indépendantes.

## 2. Initialisation commune et indépendance

Un seul modèle float32 est initialisé sur CPU avec seed 0. Son état est converti une fois en float64. Deux modèles sont ensuite créés et chargés à partir de copies exactes de cet état : l'un reste CPU, l'autre est transféré sur CUDA. Deux optimiseurs Adam distincts sont initialisés, avec le même taux d'apprentissage et des états initiaux vides.

Après le démarrage de l'entraînement :
- aucun paramètre n'est copié de CPU vers CUDA ou inversement ;
- aucun gradient n'est partagé entre les deux exécutions ;
- aucun moment Adam ni compteur de pas n'est copié ;
- les copies GPU → CPU servent uniquement à calculer et enregistrer les métriques, jamais à alimenter l'autre trajectoire.

Les opérations CPU et CUDA sont planifiées dans la même boucle d'itération pour pouvoir comparer chaque étape. Cette alternance de l'ordonnancement ne crée aucun couplage numérique entre les deux états.

## 3. Mesures par étape

Pour chacune des trajectoires, le notebook enregistre les pertes train, la validation, les normes de gradients, le facteur de clipping, l'écart des paramètres par rapport à l'initialisation, les hashes des paramètres et de l'état Adam, ainsi que les compteurs Adam.

Pour chaque étape commune, il compare CPU et CUDA :
- perte totale, perte de vitesse et régularisation ;
- gradients avant et après clipping, par paramètre et en résumé global ;
- norme pré-clipping et facteur de clipping ;
- paramètres après mise à jour ;
- moments Adam `exp_avg` et `exp_avg_sq`, et égalité des compteurs `step` ;
- perte de validation après mise à jour.

Les seuils relatifs `1e-10` et absolus `1e-12` sont des seuils d'observation numérique uniquement, pas des critères préenregistrés de réussite.

## 4. Checkpoints complets

Toutes les étapes sont comparées et inscrites dans le manifeste/CSV. Pour permettre une inspection détaillée sans enregistrer des centaines de copies complètes, les tenseurs sont conservés aux checkpoints suivants :
- étapes 1, 2, 5, 10, 25, 50, 75, 100, 125 et 150 ;
- toutes les cinq étapes entre 155 et 300 ;
- étapes 400, 500 et 600.

Chaque checkpoint contient, pour CPU et CUDA, les paramètres après mise à jour, les gradients avant/après clipping et les moments Adam. Les sauvegardes partielles de métriques sont écrites toutes les 25 étapes.

## 5. Données et environnement

Le notebook vérifie avant le calcul :
- prepared data SHA256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` ;
- configuration SHA256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` ;
- blob de `real_data/src/real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9` ;
- seed 0, 8 gènes, dtype float64 et sous-échantillon d'entraînement identique aux diagnostics précédents.

Le scalaire de normalisation float64 est calculé une fois sur CPU puis partagé entre les deux trajectoires. Cela isole l'effet du backend, mais diffère de la réduction locale de normalisation du runner officiel. Les flags déterministes sont activés et TF32 désactivé. Une session Colab fraîche avec GPU T4 est requise.

## 6. Fichiers Google Drive

Dossier :

`MyDrive/neural_ode_symbolic/cpu_gpu_independent_float64_seed0/`

- `independent_float64_manifest.partial.json` : métriques comparatives intermédiaires, mises à jour toutes les 25 étapes ;
- `independent_float64_manifest.json` : manifeste final de toutes les étapes ;
- `independent_float64_summary.csv` : résumé comparatif étape par étape ;
- `independent_float64_snapshots.npz` : tenseurs détaillés aux checkpoints ciblés.

Le manifeste inclut le commit et le blob Git du notebook réellement cloné, les empreintes de données/configuration, les versions logicielles, le nombre d'étapes exécutées, les premiers écarts et les empreintes des fichiers produits.

## 7. Limites

Ce notebook compare deux trajectoires indépendantes dans la convention de normalisation partagée des diagnostics 13–15. Il ne remplace pas le replay du runner officiel. Une divergence entre ces deux trajectoires indiquerait une amplification dans ce protocole contrôlé, mais ne suffirait pas à elle seule à attribuer la cause à un opérateur PyTorch particulier. Une absence de divergence ne suffirait pas non plus à expliquer tous les résultats antérieurs, puisque l'environnement, le protocole de normalisation et les chemins de production ne sont pas identiques.

Aucun résultat n'est revendiqué avant réception et vérification des artefacts de l'exécution Colab.