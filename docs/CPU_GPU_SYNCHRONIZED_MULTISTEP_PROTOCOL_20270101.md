# Notebook 15 — Protocole de rejeu synchronisé multi-étapes CPU/T4

**Date de préparation :** 2027-01-01  
**Statut :** protocole implémenté ; résultats en attente d'exécution par l'utilisateur dans Colab.  
**Branche :** `chatgpt-audit`  
**Notebook :** [15_cpu_gpu_synchronized_multistep.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/15_cpu_gpu_synchronized_multistep.ipynb)

## 1. Motivation

Les diagnostics précédents ont établi :

- une divergence cumulative des entraînements indépendants CPU/T4 dans le protocole float64 ;
- des calculs forward/backward CPU/CUDA presque identiques lorsqu'ils sont évalués sur les mêmes paramètres tardifs ;
- une mise à jour Adam isolée presque identique lorsque les paramètres, moments et gradients sont strictement communs.

Le Notebook 15 teste maintenant chaque étape depuis un état pré-étape commun afin de localiser les premiers écarts locaux en fonction de l'état courant.

## 2. Protocole exact

La trajectoire CPU est la référence canonique. Le modèle CPU et son optimiseur Adam évoluent selon la perte, le clipping et les hyperparamètres du diagnostic précédent. Avant chaque étape, le notebook copie sur CUDA :

1. tous les paramètres du modèle ;
2. tous les états Adam présents, notamment `exp_avg`, `exp_avg_sq` et le compteur `step` ;
3. les données d'entraînement et de validation sont conservées en float64 sur chaque périphérique, et le même scalaire de normalisation CPU est partagé.

Une assertion vérifie l'égalité exacte des paramètres et de l'état Adam après synchronisation.

À partir de cet état commun, le notebook exécute trois comparaisons :

### A. Forward/backward et gradient

CPU et CUDA calculent indépendamment la perte, le gradient avant clipping, la norme globale et le gradient après clipping. Sont enregistrés :

- perte totale, perte de vitesse et régularisation ;
- différences par paramètre sur les gradients avant et après clipping ;
- norme pré-clipping et facteur effectif de clipping.

### B. Mise à jour avec gradients locaux

Chaque périphérique applique son propre gradient clippé à l'état Adam commun. Les paramètres après mise à jour, les deux moments Adam et les compteurs de pas sont comparés. Les pertes de validation après mise à jour locale sont également consignées.

### C. Contrôle Adam avec gradient CPU commun

Le modèle et l'optimiseur CUDA sont restaurés à l'état pré-étape exact. Le gradient CPU après clipping est copié sur CUDA, puis une mise à jour Adam est exécutée. Cette mise à jour CUDA est comparée à la mise à jour CPU de la partie B, qui a utilisé ce même gradient CPU. Cela isole la différence de mise à jour Adam des différences de gradient.

Après ces comparaisons, seul l'état CPU est conservé pour avancer la trajectoire canonique. Le CUDA est resynchronisé depuis le CPU au début du pas suivant. La séquence n'est donc **pas** une trajectoire GPU indépendante sur 600 étapes ; elle mesure la réponse d'un pas CUDA depuis chaque état de la trajectoire CPU.

## 3. Seuils et lecture des écarts

Le notebook enregistre à la fois le premier écart strictement non nul et le premier écart dépassant une tolérance numérique de diagnostic :

- tolérance relative : `1e-10` ;
- tolérance absolue pour les scalaires : `1e-12`.

Ces seuils servent uniquement à repérer des écarts dans ce diagnostic. Ils ne sont ni des critères préenregistrés ni des seuils de validité scientifique. Les mesures relatives par paramètre doivent être lues avec les écarts absolus, car un dénominateur proche de zéro peut amplifier un rapport relatif.

## 4. Données, paramètres et reproductibilité

Le notebook reprend les identifiants déjà audités :

- prepared data SHA256 : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` ;
- configuration SHA256 : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` ;
- blob de `real_data/src/real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9` ;
- seed : 0 ; dtype : float64 ; architecture : MLP 8–64–64–8 ;
- flags déterministes activés ; TF32 désactivé ; cuBLAS workspace `:4096:8`.

Le jeu de données préparé est casté de float32 vers float64, comme dans les Notebooks 13 et 14. La normalisation est calculée une fois sur CPU puis partagée avec CUDA pour isoler le backend ; ceci n'est pas une reproduction exacte de la réduction locale utilisée par le runner de production.

## 5. Artefacts enregistrés dans Google Drive

Dossier :

`MyDrive/neural_ode_symbolic/cpu_gpu_synchronized_multistep_seed0/`

Fichiers :

- `synchronized_multistep_manifest.partial.json` : sauvegarde intermédiaire périodique, mise à jour toutes les cinq étapes ;
- `synchronized_multistep_manifest.json` : manifeste final après exécution ;
- `synchronized_multistep_summary.csv` : résumé tabulaire par étape pour pertes, gradients, clipping, paramètres et états Adam.

Le manifeste contient le commit de dépôt et le blob Git du notebook récupérés au moment de l'exécution, les empreintes de données/configuration, l'environnement, les hashes d'état pré-étape, toutes les mesures et les premiers écarts observés.

## 6. Limites et interprétation

Ce diagnostic localise les différences CPU/CUDA **à un pas donné depuis un état commun** sur la trajectoire CPU. Il peut identifier si les premiers écarts mesurables apparaissent dans la perte/gradient/clipping, dans la mise à jour locale ou seulement dans le chemin Adam à gradient commun.

Il ne démontre pas à lui seul la cause de la divergence de deux trajectoires indépendantes. En particulier, la rétroaction d'une mise à jour CUDA sur les états ultérieurs n'est volontairement pas étudiée ici, puisque l'état CUDA est réinitialisé au CPU avant chaque nouvelle étape. Si les mises à jour locales sont quasi identiques à chaque pas, une investigation ultérieure devra examiner d'autres différences de trajectoire ou du runner, sans modifier les critères préenregistrés.

**Aucun résultat n'est revendiqué avant réception et inspection du manifeste produit par l'exécution Colab.**
