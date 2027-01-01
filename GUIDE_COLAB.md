# Guide d'exécution sur Google Colab (`GUIDE_COLAB.md`)

**Rôle de Google Colab dans l'architecture :** plateforme complémentaire interactive pour les tests rapides, le débogage, l'analyse comparative des résultats Kaggle, la distillation interactive et la génération/visualisation des figures.

---

## 1. Prérequis et limites de l'offre gratuite Colab

- Compte Google (et ~2 Go d'espace libre dans Google Drive si vous activez la persistance Drive).
- Ressources typiques de l'offre gratuite (variables selon disponibilité) :
  - **CPU :** 2 vCPU.
  - **RAM :** ~12,7 Go.
  - **GPU optionnel :** Tesla T4 (soumis à quota glissant, parfois indisponible).
  - **Durée de session :** coupure en cas d'inactivité (~90 min) et limite maximale (~12 h).

> **Règle d'or Colab :** laissez `USE_DRIVE = True` dans le premier bloc de chaque notebook pour stocker les checkpoints, les caches `prepared*.npz` et les bundles dans Google Drive et ne rien perdre en cas de déconnexion.

---

## 2. Ouvrir les notebooks dans l'interface Web Google Colab

### Méthode A : Directement depuis GitHub (recommandée)
1. Rendez-vous sur [https://colab.research.google.com](https://colab.research.google.com).
2. Choisissez l'onglet **GitHub**.
3. Saisissez `https://github.com/cheikhmouilah/neural_ode_symbolic`.
4. Sélectionnez la branche `cloud-migration` (ou `main` après fusion).
5. Ouvrez l'un des notebooks dans `notebooks/colab/`.

### Méthode B : Téléversement local
1. Sur [https://colab.research.google.com](https://colab.research.google.com), cliquez sur **Upload**.
2. Glissez-déposez un fichier `.ipynb` depuis `c:\neural_ode_symbolic\notebooks\colab\`.

### Choix du matériel (Web UI)
- Menu **Exécution (Runtime) → Modifier le type d'exécution (Change runtime type)** :
  - Sélectionnez **Python 3**.
  - **Accélérateur matériel :** **T4 GPU** pour tester CUDA (Notebook 03), ou **None (CPU)** pour l'analyse, la distillation et les graphiques (Notebooks 02, 04, 05, 06).

---

## 3. Présentation des 7 notebooks Colab

| Ordre | Notebook | Fonction | Dépendance externe |
| :---: | :--- | :--- | :--- |
| **1** | `notebooks/colab/01_colab_environment.ipynb` | Monte Drive, clone GitHub, installe `requirements/colab.txt`, vérifie CPU/GPU et `prereg.py verify` | Internet |
| **2** | `notebooks/colab/02_data_preparation.ipynb` | Importe un bundle Kaggle depuis Drive **ou** télécharge Pancreas/DG avec SHA-256 et crée `prepared.npz` | Bundle Drive ou Internet |
| **3** | `notebooks/colab/03_neural_ode_testing.ipynb` | Exécute `smoke_test.py` (sans PySR/real), teste l'entraînement et la reprise exacte par checkpoint `.pt` | Aucune donnée lourde requise |
| **4** | `notebooks/colab/04_symbolic_distillation.ipynb` | Démonstration $n \in \{1,2,4\}$ vs continu (`test_discrete_n.py`) et inspection des équations réelles distillées | Dépôt cloné |
| **5** | `notebooks/colab/05_results_analysis.ipynb` | Audite les résultats (`verify_results.py --strict`, `consistency.py`), génère les tableaux synthétiques Pandas | JSON résultats ou bundle Kaggle |
| **6** | `notebooks/colab/06_visualization.ipynb` | Régénère et affiche inline toutes les figures PNG/PDF de l'article (`make_figures.py`) | JSON résultats |\n| **7** | `notebooks/colab/07_cpu_gpu_replay.ipynb` | Rejoue seed 0 sur CPU puis CUDA avec code/config/données identiques, compare les métriques et sauvegarde les preuves dans Drive. Diagnostic uniquement, pas une campagne officielle. | GPU T4, `prepared.npz` avec SHA-256 attendu |


## 3 bis. Notebooks d'audit CPU/GPU — branche `chatgpt-audit`

Ces notebooks sont des diagnostics exploratoires séparés des campagnes officielles. Ils ne modifient ni les paramètres, ni les seuils préenregistrés, ni les résultats historiques. Les ouvrir explicitement depuis la branche `chatgpt-audit`.

| Notebook | Fonction | Sorties Google Drive |
| :--- | :--- | :--- |
| `07_cpu_gpu_replay.ipynb` | Rejeu seed 0 CPU/T4, données et code identiques | `cpu_gpu_replay_seed0/` |
| `08_cpu_gpu_repeatability.ipynb` | Deux répétitions CPU et deux GPU pour séparer variabilité intra-périphérique et inter-périphérique | `cpu_gpu_repeatability_seed0/` |
| `09_cpu_gpu_gradient_trace.ipynb` | Trace des gradients, paramètres et pertes à étapes fixes avec état initial commun | `cpu_gpu_gradient_trace_seed0/` |
| `10_cpu_gpu_deterministic_layertrace.ipynb` | Contrôles déterministes, activations par couche, gradients, clipping et moments Adam | `cpu_gpu_deterministic_layertrace_seed0/` |
| `11_cpu_gpu_linear_tanh_precision.ipynb` | Test isolé Linear/Tanh, forward/backward, float32 vs float64 | `cpu_gpu_operator_test_seed0/` |
| `12_cpu_gpu_full_training_precision.ipynb` | Entraînement exploratoire complet float32/float64 sur CPU/T4, même état initial et suivi Adam | `cpu_gpu_training_precision_seed0/` |
| `13_cpu_gpu_float64_transition_repeatability.ipynb` | Deux répétitions CPU float64 et deux GPU float64, avec checkpoints rapprochés entre 160 et 360 | `cpu_gpu_float64_transition_seed0/` |
| `14_cpu_gpu_shared_state_adam_forensics.ipynb` | Forward/backward à états tardifs identiques, puis mise à jour Adam isolée avec gradients communs et modes foreach | `cpu_gpu_shared_state_adam_seed0/` |
| `15_cpu_gpu_synchronized_multistep.ipynb` | Rejeu synchronisé CPU-canonique : compare à chaque étape les gradients/clipping et les mises à jour locales, puis contrôle Adam avec gradient CPU commun | `cpu_gpu_synchronized_multistep_seed0/` | [Résultats](docs/CPU_GPU_SYNCHRONIZED_MULTISTEP_RESULTS_20270101.md)

| `16_cpu_gpu_independent_float64.ipynb` | Deux trajectoires CPU/T4 Float64 indépendantes sans resynchronisation après l'initialisation, comparaison à chaque étape et snapshots détaillés | `cpu_gpu_independent_float64_seed0/` [Protocole](docs/CPU_GPU_INDEPENDENT_FLOAT64_PROTOCOL_20270101.md) · [Résultats](docs/CPU_GPU_INDEPENDENT_FLOAT64_RESULTS_20270101.md) |

| `17_cpu_gpu_independent_float32.ipynb` | Deux trajectoires CPU/T4 Float32 indépendantes sans resynchronisation, comparaison à chaque étape et snapshots détaillés | `cpu_gpu_independent_float32_seed0/` [Protocole](docs/CPU_GPU_INDEPENDENT_FLOAT32_PROTOCOL_20270101.md) · [Résultats](docs/CPU_GPU_INDEPENDENT_FLOAT32_RESULTS_20270101.md) |

**Précautions d'exécution :**
- Les notebooks 07 à 17 sont des audits et non des campagnes officielles. Les résultats ne doivent pas être substitués aux sorties du runner de production.
- Les notebooks 10 à 17 exigent un runtime Colab fraîchement redémarré et un GPU Tesla T4 ; ils définissent les options déterministes et `CUBLAS_WORKSPACE_CONFIG` avant l'import de PyTorch.
- Les notebooks 12 à 17 utilisent une normalisation float64 calculée sur CPU puis partagée avec CUDA pour isoler l'exécution des périphériques. Cette convention est différente de la réduction locale du runner officiel.
- Le Notebook 15 avance une trajectoire CPU de référence et resynchronise paramètres et états Adam vers CUDA avant chaque pas. Il mesure donc la différence d'un pas depuis un état commun ; il ne s'agit pas d'une trajectoire CUDA indépendante de 600 étapes.
- Le Notebook 15 écrit périodiquement un manifeste partiel pour préserver les mesures déjà terminées en cas d'interruption. À la fin, il produit le manifeste final et un CSV récapitulatif.

## 4. Synchroniser Kaggle → Google Colab via Google Drive

1. Créez dans Google Drive le dossier : `MyDrive/neural_ode_symbolic/bundles/`.
2. Uploadez-y l'archive `kaggle_full_results_bundle.tar.gz` téléchargée depuis Kaggle.
3. Dans `02_data_preparation.ipynb`, laissez `USE_DRIVE = True` et exécutez la cellule d'import :
   - Le script vérifie automatiquement **toutes les empreintes SHA-256** inscrites dans `MANIFEST.json`.
   - Aucun fichier corrompu ou tronqué n'est accepté silencieusement.
4. Vos figures générées dans `06_visualization.ipynb` sont automatiquement sauvegardées dans `MyDrive/neural_ode_symbolic/figures_article/`.

---

## 5. Reprise après déconnexion

- Si la session Colab se déconnecte, reconnectez-vous simplement et réexécutez les cellules de haut en bas.
- Comme `WORK_ROOT = /content/drive/MyDrive/neural_ode_symbolic`, vos checkpoints `latest.pt`, vos résultats JSON et vos logs restent intacts dans Drive.
- Dans `03_neural_ode_testing.ipynb`, l'appel à `train_vel_node(..., resume=True)` recharge automatiquement le dernier état.

---

## 6. Dépannage rapide

- **Avertissement `NumPy` / `Pandas` après `pip install` :** cliquez sur **Runtime → Restart session** une seule fois après la première installation dans `01_colab_environment.ipynb`.
- **Échec du montage Drive :** passez `USE_DRIVE = False` ; le notebook bascule proprement vers `/content/neural_ode_outputs` (stockage temporaire de session).
- **Erreur `torch>=2.14` :** vérifiez que vous installez bien `requirements/colab.txt` et non le fichier racine `requirements.txt`.
