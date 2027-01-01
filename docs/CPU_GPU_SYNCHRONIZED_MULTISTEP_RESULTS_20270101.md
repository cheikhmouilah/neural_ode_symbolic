# Notebook 15 — Résultats du rejeu synchronisé multi-étapes CPU/T4

**Date d'exécution :** 2027-01-01  
**Statut :** exécution terminée, 600/600 étapes ; résultats examinés.  
**Nature :** diagnostic numérique, non campagne officielle.

## 1. Archive et provenance

Archive examinée : `cpu_gpu_synchronized_multistep_seed0-20270101T170943Z-1-001.zip`.

Artefacts inclus :
- `synchronized_multistep_manifest.json` — manifeste final, 600 étapes ;
- `synchronized_multistep_manifest.partial.json` — dernier point de sauvegarde périodique, marqué `running` car écrit avant la finalisation ; il est supersédé par le manifeste final ;
- `synchronized_multistep_summary.csv` — 600 lignes, une par étape.

Empreinte SHA256 du manifeste final : `0d8e31db8390eccfffe29b30853f7acb84c2fd8bda375e10fb6968a200a63a4b`.

Identifiants enregistrés dans le manifeste :

- Branche : `chatgpt-audit`.
- Commit : `4a3c95fe77d9a18b9376e06970099d1674c7543b`.
- Blob du notebook : `b69f8798ad616ee99b424737a14da8cf16cadeb0`.
- Blob `real_node.py` : `102856c6baa31b9883516c05adfae78834bd39b9`.
- SHA256 du `prepared.npz` : `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599`.
- SHA256 de la configuration : `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d`.

Le blob du notebook a été récupéré depuis GitHub au commit déclaré et correspond exactement au blob inscrit dans le manifeste. L'exécution est donc cohérente avec la source enregistrée.

Environnement : Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA Tesla T4, Float64, algorithmes déterministes activés, TF32 désactivé, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Données : seed 0, 8 gènes `Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe`, 1 816 lignes train utilisées et 641 lignes validation.

Le manifeste final déclare `completed`, 600 étapes, en 25,47 secondes. Le CSV contient exactement 600 lignes et aucune valeur non finie. Les 600 états CPU→CUDA synchronisés avant les calculs ont tous passé l'égalité exacte des paramètres, des moments Adam et des compteurs `step`.

## 2. Résultats quantitatifs

Les tolérances du protocole sont : relative `1e-10`, absolue `1e-12`. **Aucun des indicateurs n'a dépassé sa tolérance sur les 600 étapes.**

| Indicateur CPU/T4 depuis état pré-étape commun | Écart maximal observé | Étape du maximum |
|---|---:|---:|
| Perte totale (différence absolue) | 3,55e-15 | 1 |
| Perte de vitesse (différence absolue) | 3,55e-15 | 1 |
| Régularisation (différence absolue) | 1,07e-14 | 1 |
| Gradient avant clipping (relative L2 maximale) | 3,27e-15 | 578 |
| Gradient avant clipping (différence absolue maximale) | 5,68e-14 | 1 |
| Gradient après clipping (relative L2 maximale) | 3,27e-15 | 578 |
| Norme du gradient pré-clipping (différence absolue) | 5,68e-14 | 5 |
| Facteur de clipping (différence absolue) | 5,55e-16 | 567 |
| Paramètres après mise à jour locale (relative L2 maximale) | 8,48e-17 | 278 |
| Moments Adam `exp_avg`, mise à jour locale (relative L2 maximale) | 6,43e-15 | 528 |
| Moments Adam `exp_avg_sq`, mise à jour locale (relative L2 maximale) | 1,01e-15 | 1 |
| Paramètres Adam avec gradient CPU commun (relative L2 maximale) | 7,58e-17 | 314 |
| `exp_avg`, contrôle à gradient commun | exactement égal à chaque étape | — |
| `exp_avg_sq`, contrôle à gradient commun (relative L2 maximale) | 2,03e-16 | 1 |
| Validation après mise à jour locale (différence absolue) | 3,55e-15 | 4 |

Les compteurs Adam `step` sont exactement égaux entre CPU et CUDA à chaque mise à jour, dans le test local comme dans le contrôle à gradient commun.

Les premiers écarts strictement non nuls apparaissent à l'étape 1 pour la perte, les gradients et les paramètres ; le facteur de clipping et la validation présentent leur premier écart non nul à l'étape 2. Ces écarts restent au niveau de l'arrondi flottant : **premier dépassement de tolérance : aucun, pour tous les indicateurs**.

## 3. Interprétation

Ce test fournit un résultat cohérent sur 600 états successifs de la trajectoire CPU :

1. Avec paramètres et état Adam strictement communs, le forward/backward CPU et CUDA en float64 produit des pertes et gradients presque identiques.
2. Les mises à jour Adam utilisant les gradients calculés localement sur chaque périphérique restent elles aussi presque identiques.
3. Lorsque le gradient CPU clippé est copié sur CUDA, les paramètres mis à jour sont presque identiques ; `exp_avg` et les compteurs de pas sont exactement égaux.
4. Les écarts non nuls observés ne dépassent jamais les tolérances numériques choisies pour ce diagnostic.

**Conclusion limitée mais importante :** dans cet environnement et sous ce protocole contrôlé, aucune différence locale CPU/T4 de taille significative n'est détectée à une étape donnée depuis un état commun. Les opérations élémentaires, le gradient local, le clipping ou une mise à jour Adam isolée ne montrent pas d'écart suffisant pour expliquer directement la divergence importante des entraînements indépendants observée auparavant.

## 4. Ce que le test ne démontre pas

Le protocole avance uniquement la trajectoire CPU canonique. Avant chaque étape, CUDA est réinitialisé au même état CPU ; le résultat d'une mise à jour CUDA n'est pas réinjecté dans l'étape CUDA suivante. Il ne s'agit donc **pas** d'une trajectoire GPU autonome, et le test ne mesure pas l'accumulation de petites différences CUDA sur plusieurs étapes successives.

Il ne permet pas de conclure que deux entraînements CPU et GPU indépendants resteront identiques. De très petites différences, négligeables à un pas donné, peuvent éventuellement être amplifiées lorsqu'elles sont réinjectées dans des états successifs d'un système d'optimisation non linéaire. Cette amplification est une hypothèse à tester, pas une cause démontrée par ce notebook.

Autre limite : la normalisation float64 est calculée une fois sur CPU puis partagée avec CUDA afin d'isoler le backend ; ce protocole ne reproduit pas exactement la réduction locale de la normalisation du runner de production.

Aucun seuil préenregistré, résultat historique, configuration ou script de production n'a été modifié. Les métriques de ce diagnostic ne doivent pas être substituées aux résultats de la campagne officielle.

## 5. Prochaine étape logique

Le prochain test devrait comparer **deux trajectoires indépendantes float64 CPU et CUDA, étape par étape**, à partir du même état initial, sans resynchronisation après le démarrage. À chaque étape, il faudrait sauvegarder les paramètres, gradients, moments Adam, compteurs, pertes et facteurs de clipping, puis repérer le premier instant où les états commencent à diverger et où cette différence s'amplifie.

Pour séparer l'effet du gradient de celui de l'optimiseur, une seconde expérience contrôlée pourra rejouer les mises à jour avec gradient CPU sur CUDA, puis gradient CUDA sur CPU, sans modifier le runner officiel. Ce protocole devra rester étiqueté comme diagnostic.

## 6. Fichiers Colab

Dans Google Drive, les résultats se trouvent dans :

`MyDrive/neural_ode_symbolic/cpu_gpu_synchronized_multistep_seed0/`

- `synchronized_multistep_manifest.json`
- `synchronized_multistep_summary.csv`
- `synchronized_multistep_manifest.partial.json` (sauvegarde intermédiaire, supersédée par le manifeste final)

Notebook : [15_cpu_gpu_synchronized_multistep.ipynb](https://github.com/cheikhmouilah/neural_ode_symbolic/blob/chatgpt-audit/notebooks/colab/15_cpu_gpu_synchronized_multistep.ipynb)
