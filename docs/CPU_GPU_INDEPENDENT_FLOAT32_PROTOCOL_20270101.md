# Notebook 17 — Protocole de deux trajectoires indépendantes CPU/T4 en float32

**Date de préparation :** 2027-01-01  
**Statut :** notebook créé et contrôlé ; exécution Colab en attente.  
**Branche :** `chatgpt-audit`  
**Notebook :** [17_cpu_gpu_independent_float32.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/17_cpu_gpu_independent_float32.ipynb)

## 1. Question étudiée

Le Notebook 16 a montré que deux trajectoires indépendantes CPU/T4 en float64 peuvent s'écarter de manière cumulative, avec une amplification visible autour des étapes 190–230. Le Notebook 17 reproduit le même type d'expérience en float32, précision employée par le runner Neural ODE.

La question est de savoir si l'amplification devient plus précoce ou plus importante en float32.

## 2. Initialisation et indépendance des trajectoires

Un unique modèle float32 est initialisé sur CPU avec seed 0. Son état est copié sans conversion vers deux modèles float32, l'un CPU et l'autre CUDA. Deux optimiseurs Adam indépendants sont créés, avec le même taux d'apprentissage et des états initiaux vides.

Après le premier pas :
- les paramètres CPU et CUDA évoluent indépendamment ;
- chaque côté utilise ses propres gradients et moments Adam ;
- aucun poids, gradient, état Adam ou compteur n'est copié vers l'autre périphérique ;
- les transferts vers CPU servent uniquement à mesurer et enregistrer les tenseurs, sans réinjecter ces valeurs dans l'autre modèle.

Les deux périphériques sont exécutés successivement dans la boucle Python pour permettre une comparaison à chaque étape. Cette organisation ne synchronise pas les trajectoires.

## 3. Protocole numérique

Le protocole reprend les données, le seed, le sous-échantillon train, l'architecture MLP 8–64–64–8, les hyperparamètres, Adam, le clipping à 5, la patience et le maximum de 600 étapes utilisés dans les diagnostics précédents.

Les tenseurs (Z,V,W), les paramètres et les états Adam restent en float32. La normalisation de la perte est calculée une fois sur CPU en float32 puis partagée entre CPU et CUDA. Cette politique évite que la réduction de normalisation soit un facteur additionnel de différence entre périphériques, mais elle diffère de la normalisation locale du runner officiel.

Les flags déterministes sont activés, TF32 est désactivé et `CUBLAS_WORKSPACE_CONFIG=:4096:8` est défini avant l'initialisation CUDA.

## 4. Mesures et tolérances

À chaque étape commune, le notebook compare :
- perte totale, perte de vitesse et régularisation ;
- gradients avant et après clipping ;
- norme pré-clipping et facteur de clipping ;
- paramètres après mise à jour ;
- moments Adam `exp_avg`, `exp_avg_sq` et compteurs `step` ;
- pertes de validation et hashes des paramètres/états Adam.

Les seuils d'observation float32 sont :
- tolérance relative : `1e-5` ;
- tolérance absolue : `1e-6`.

Ils sont définis comme seuils pratiques d'observation dans ce diagnostic, et non comme critères préenregistrés ou critères de réussite. Ils ne sont pas directement comparables aux seuils plus stricts du Notebook 16 float64. L'analyse devra présenter les écarts bruts, les écarts relatifs, les premières étapes de franchissement et les trajectoires complètes.

## 5. Checkpoints et fichiers Drive

Les métriques comparatives sont sauvegardées toutes les 25 étapes. Les instantanés complets sont conservés aux étapes 1, 2, 5, 10, 25, 50, 75, 100, 125, 150, toutes les cinq étapes entre 155 et 300, puis 400, 500 et 600.

Dossier Drive :

`MyDrive/neural_ode_symbolic/cpu_gpu_independent_float32_seed0/`

- `independent_float32_manifest.partial.json` : sauvegarde intermédiaire des métriques ;
- `independent_float32_manifest.json` : manifeste final ;
- `independent_float32_summary.csv` : tableau comparatif étape par étape ;
- `independent_float32_snapshots.npz` : paramètres, gradients et moments Adam aux checkpoints.

Le manifeste conserve le commit et le blob Git du notebook exécuté, les empreintes de données/configuration, versions logicielles, états d'exécution, premiers écarts et empreintes des fichiers.

## 6. Limites et articulation avec le Notebook 18

Le Notebook 17 isole le backend en partageant un scalaire de normalisation float32. Il ne reproduit pas exactement le runner de production, qui calcule la normalisation à partir des tenseurs du périphérique local. Une différence CPU/T4 observée ici démontre un comportement dans ce protocole contrôlé, mais ne permet pas à elle seule d'attribuer le comportement du runner officiel.

Le Notebook 18 devra donc comparer les exécutions avec la normalisation native du runner, en conservant les mêmes données, seed, paramètres et contrôles d'intégrité. Il devra distinguer clairement les résultats reproduisant le runner officiel des diagnostics précédents.

Aucun résultat n'est revendiqué avant réception et examen des artefacts Colab. Aucun script de production, configuration, résultat historique ou critère préenregistré n'est modifié.