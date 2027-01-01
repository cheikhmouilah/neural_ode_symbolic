# Protocole — Notebook 18 : runner officiel et normalisation native CPU/CUDA

**Date :** 1 janvier 2027  
**Branche :** `chatgpt-audit`  
**État :** notebook préparé ; exécution Colab et résultats à fournir  
**Notebook :** [18_cpu_gpu_official_runner_native_norm.ipynb](../notebooks/colab/18_cpu_gpu_official_runner_native_norm.ipynb)

## 1. Question expérimentale

Les Notebooks 16 et 17 ont comparé des trajectoires CPU/CUDA indépendantes en utilisant une normalisation scalaire calculée sur CPU puis partagée. Cette opération isolait les différences de calcul du modèle et de l'optimiseur, mais ne reproduisait pas exactement la réduction native du runner de production.

Le Notebook 18 vérifie si les écarts cumulatifs persistent lorsque chaque périphérique calcule sa propre normalisation, en appelant directement la fonction officielle `real_node.train_vel_node`.

## 2. Sources et empreintes verrouillées

Le notebook doit interrompre l'exécution si les empreintes suivantes ne correspondent pas :

| Élément | Valeur attendue |
|---|---|
| Branche | `chatgpt-audit` |
| Commit ayant ajouté le notebook | `3d26b6484e33fb20f846316985d5a6835fec3caf` |
| Blob du Notebook 18 | `67ec4efce56aaa14fcf29a7fc38a1bc4f4ad5f8d` |
| Blob `real_data/src/real_node.py` | `102856c6baa31b9883516c05adfae78834bd39b9` |
| Blob `real_data/scripts/run_real_impl.py` | `81d52e03afcc98fc56b4e0d745ca17a4c5c52497` |
| SHA-256 de `real_pancreas.json` | `a606d8c808d3a02ba235dbbf491a97f457483cda80d19357b49c9fd13f592b4d` |
| SHA-256 de `prepared.npz` | `5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599` |

Le SHA-256 complet du fichier préparé est contrôlé avant chargement. Le notebook vérifie également les dimensions, les gènes et la répartition train/validation/test.

## 3. Données et configuration

- Données : Pancreas E15.5, 3 696 cellules, 8 gènes : `Ghrl, Gnas, Ins2, Nnat, Chga, Clu, Isl1, Cpe`.
- Split : 2 270 train, 641 validation, 785 test.
- Sous-échantillonnage train du runner : 80 %, soit 1 816 observations avec la graine 0.
- Réseau : MLP `8 → 64 → 64 → 8`, activations Tanh.
- Optimiseur : Adam, taux d'apprentissage 0,003.
- Entraînement : maximum 600 époques ; patience 80.
- Régularisation : `lam_reg=0.001`, type `magnitude`.
- Clipping : norme maximale 5,0.

La configuration est chargée depuis le JSON versionné. Aucun mode `quick`, changement de paramètre, nouveau split ou seuil de réussite n'est introduit.

## 4. Exécution

Pour chacun des périphériques, le notebook appelle la fonction importée du fichier versionné :

```python
real_node.train_vel_node(
    Z, V.copy(), W, tr, va, dict(node_cfg), SEED,
    lam_reg=lam,
    device=None,
    checkpoint_path=...,
    checkpoint_every=1,
    resume=False,
)
```

Le périphérique est sélectionné par `NEURAL_ODE_DEVICE=cpu` puis `NEURAL_ODE_DEVICE=cuda`, comme le permet le runner. Chaque appel exécute la réinitialisation de graine présente dans la fonction.

Point central : la normalisation reste celle de la fonction officielle :

```python
norm = float((wt[:, None] * vt ** 2).sum(1).mean()) + 1e-12
```

Les tenseurs `wt` et `vt` sont créés sur le périphérique sélectionné ; le scalaire est donc réduit localement sur CPU ou CUDA.

## 5. Instrumentation non mathématique

Le notebook installe `torchdiffeq` uniquement si le module manque (sans dépendances supplémentaires, donc sans remplacer PyTorch), car `real_node.py` l'importe au chargement même si l'intégration n'est pas utilisée dans ce test. Il exige aussi un runtime Colab fraîchement redémarré : si les algorithmes déterministes ou `CUBLAS_WORKSPACE_CONFIG` d'un diagnostic précédent sont encore actifs, il s'arrête au lieu de les conserver silencieusement.\n\nLe notebook ajoute uniquement des observateurs temporaires :

1. Une sous-classe sans changement d'architecture de `VF` copie l'état initial pour vérifier son égalité CPU/CUDA.
2. Un wrapper appelle la fonction originale `clip_grad_norm_` puis enregistre sa valeur pré-clipping.
3. Un wrapper appelle `_save_ckpt` originale puis copie en mémoire les paramètres, gradients post-clipping et moments Adam.
4. `checkpoint_every=1` demande au mécanisme de checkpoint existant une sauvegarde par époque. Les états sont extraits après l'appel original.

Ces observateurs ne réinjectent aucun tenseur dans l'entraînement et ne synchronisent pas les deux trajectoires. Ils ajoutent des opérations de copie et des écritures de checkpoint, susceptibles d'augmenter la durée, mais ne remplacent pas les formules ni l'ordre des mises à jour.

Les options déterministes et TF32 ne sont pas imposées par le notebook. Leurs valeurs effectives sont enregistrées dans le manifeste pour ne pas transformer silencieusement le protocole de production.

## 6. Mesures

À chaque époque commune, les deux exécutions sont comparées sur :

- paramètres du modèle ;
- gradients après clipping ;
- moment Adam `exp_avg` ;
- moment Adam `exp_avg_sq` ;
- norme du gradient avant clipping ;
- meilleure perte de validation atteinte jusque-là ;
- compteurs de pas Adam.

Pour les vecteurs, les sorties comprennent la norme L2 absolue, la différence L2 relative par rapport au vecteur CPU et l'écart absolu maximal. Les premiers dépassements de `1e-5` (relatif L2) et `1e-6` (absolu maximal) sont rapportés comme repères descriptifs float32 ; ils ne sont pas des critères préenregistrés.

Les entraînements peuvent s'arrêter à des époques différentes à cause de la patience. Seules les époques communes sont comparées ; les nombres d'époques exécutées sont explicitement enregistrés.

## 7. Fichiers produits

L'archive `official_runner_native_norm_seed0.zip` contient :

- `official_runner_native_norm_manifest.json` : provenance, empreintes, configuration, environnement, nombres d'époques, normalisations natives et dépassements ;
- `official_runner_native_norm_trace.csv` : comparaison par époque ;
- `official_runner_native_norm_snapshots.npz` : instantanés des paramètres, gradients et états Adam à des époques représentatives.

## 8. Interprétation et limites

Le résultat porte sur la phase d'apprentissage Neural ODE, pas sur la totalité de la chaîne de distillation symbolique et des analyses dynamiques. Un écart CPU/CUDA observé ici doit être interprété conjointement avec les diagnostics 14–17 et avec l'écart entre les deux scalaires de normalisation natifs. Il ne suffit pas à lui seul à établir une erreur du runner, une invalidité du résultat scientifique ou un défaut de reproductibilité intra-périphérique.

Aucune modification n'est apportée à `main`, à `cloud-migration`, au runner de production, à la configuration, aux critères préenregistrés ou aux résultats historiques.
