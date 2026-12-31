# Guide d'exécution sur Kaggle Notebooks (`GUIDE_KAGGLE.md`)

**Rôle de Kaggle dans l'architecture :** plateforme principale pour les entraînements Neural ODE, les campagnes expérimentales (17 variantes synthétiques × 5 graines, balayages $\lambda$, tissus réels) et les calculs intensifs.

---

## 1. Prérequis et limites de l'offre gratuite Kaggle

- Compte Kaggle vérifié par téléphone (indispensable pour activer **Internet** et le **GPU**).
- Quotas gratuits indicatifs (susceptibles d'évoluer selon Kaggle) :
  - **Session max :** ~12 h par exécution interactive (utiliser **Save Version → Save & Run All** pour les campagnes longues).
  - **GPU :** ~30 h / semaine (Tesla **T4 ×2** ou **P100**).
  - **CPU :** généralement 4 vCPU, ~16–30 Go de RAM (souvent plus rapide en parallèle par graines que 1 petit GPU).
  - **Disque `/kaggle/working` :** ~20 Go persistés uniquement après *Save Version*.

---

## 2. Configuration étape par étape dans l'interface Web Kaggle

1. Connectez-vous sur [https://www.kaggle.com](https://www.kaggle.com).
2. Allez dans **Code → New Notebook** (ou **File → Import Notebook** pour importer directement les fichiers de `notebooks/kaggle/`).
3. Dans le panneau latéral droit (**Session Options**) :
   - **Accelerator :** sélectionnez **GPU T4 x2** ou **GPU P100** (pour les entraînements Neural ODE / benchmarks device) ou **None (CPU)** (pour économiser votre quota GPU lors de la préparation de données ou de la distillation SciPy/scVelo).
   - **Internet :** activez **ON** (requis pour cloner GitHub, installer `requirements/kaggle.txt` et télécharger les jeux `.h5ad`).
   - **Persistence :** sélectionnez **Variables and Files** si vous souhaitez garder `/kaggle/working` entre sessions interactives.
4. *(Optionnel mais recommandé pour les données lourdes)* : si vous ne voulez pas re-télécharger les `.h5ad`, créez un **Dataset privé Kaggle** contenant `endocrinogenesis_day15.h5ad`, `dentategyrus_10X43_1.h5ad` et/ou `prepared*.npz`, puis cliquez sur **+ Add Input**. `cloud_core.paths` détecte automatiquement `/kaggle/input/<nom-du-dataset>`.

---

## 3. Ordre d'exécution des 6 notebooks Kaggle

| Ordre | Notebook | Fonction | Matériel conseillé | Sorties principales |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `notebooks/kaggle/01_environment_setup.ipynb` | Clone GitHub, détecte CPU/RAM/GPU/CUDA, installe `requirements/kaggle.txt`, vérifie `prereg.py verify` | CPU ou GPU | `logs/kaggle_env_snapshot.json` |
| **2** | `notebooks/kaggle/02_data_preparation.ipynb` | Résout/télécharge Pancreas & Dentate Gyrus (SHA-256 strict), prétraitement scVelo + Voronoï | CPU (Internet ON) | `prepared*.npz` (< 2 Mo chacun) |
| **3** | `notebooks/kaggle/03_neural_ode_training.ipynb` | Entraîne `train_vel_node` avec checkpoints atomiques `.pt`, reprise automatique et benchmark CPU vs CUDA | GPU (pour test CUDA) ou CPU | `checkpoints/<run_id>/latest.pt`, `results/<run_id>.json` |
| **4** | `notebooks/kaggle/04_experimental_campaigns.ipynb` | Lance les campagnes complètes (`run_everything.py`, dropout, balayage $\lambda$, misspecification) avec reprise automatique | CPU (4 workers) ou GPU | JSON par graine + `bundles/kaggle_<camp>_bundle.tar.gz` |
| **5** | `notebooks/kaggle/05_symbolic_distillation.ipynb` | Charge un checkpoint Neural ODE, échantillonne $D_f$, distille les équations de Hill ($n \in \{1,2,4\}$ ou continu) | CPU | `results/<run_id>_distilled.json` |
| **6** | `notebooks/kaggle/06_evaluation_and_results.ipynb` | Lance `verify_results.py --strict`, `consistency.py`, `prereg.py verify`, régénère les figures et exporte le bundle SHA-256 | CPU | `figures_article/`, `bundles/kaggle_full_results_bundle.tar.gz` |

> **Remarque importante sur le GPU :** les réseaux du projet comportent ~4 500 à 5 300 paramètres. Un seul entraînement Neural ODE n'est pas forcément plus rapide sur GPU que sur CPU (à cause du coût de lancement des noyaux CUDA et des solveurs adaptatifs `dopri5`). Utilisez la cellule de benchmark du Notebook 03 pour mesurer objectivement CPU vs CUDA sur votre session Kaggle.

---

## 4. Reprendre une campagne après une coupure de session

1. En fin de campagne (ou après interruption), cliquez sur **Save Version → Save & Run All** ou téléchargez le dossier `/kaggle/working/neural_ode_outputs/`.
2. Dans la nouvelle session Kaggle, attachez le résultat précédent via **+ Add Input → Notebook Output** (ou re-uploadez le bundle `.tar.gz`).
3. Dans `03_neural_ode_training.ipynb`, laissez `RESUME = True` : l'entraînement reprend exactement à l'époque sauvegardée dans `latest.pt`.
4. Dans `04_experimental_campaigns.ipynb`, relancez la même commande avec `DRY_RUN = False` : toutes les tâches dont le fichier JSON final existe déjà sont automatiquement sautées.

---

## 5. Transférer les résultats de Kaggle vers Google Colab ou votre PC

Dans le Notebook 06, une archive vérifiée est générée :
```
/kaggle/working/neural_ode_outputs/bundles/kaggle_full_results_bundle.tar.gz
```
1. Dans l'interface web Kaggle, ouvrez l'onglet **Output** (à droite ou dans la version sauvegardée).
2. Cliquez sur les trois points à côté de `kaggle_full_results_bundle.tar.gz` → **Download**.
3. Déposez ce fichier dans Google Drive sous :
   ```
   MyDrive/neural_ode_symbolic/bundles/kaggle_full_results_bundle.tar.gz
   ```
4. Ouvrez le notebook Colab `02_data_preparation.ipynb` : il importe et vérifie automatiquement les empreintes SHA-256 de chaque fichier contenu dans `MANIFEST.json`.

---

## 6. Dépannage rapide

- **Erreur `git clone` (dépôt introuvable ou branche absente) :** vérifiez que le dépôt GitHub est public (ou utilisez un token en *Kaggle Secrets*), et ajustez `REPO_BRANCH` (`"main"` une fois la branche `cloud-migration` fusionnée).
- **Erreur `Torch CUDA version mismatch` :** n'utilisez jamais `requirements.txt` brut sur Kaggle (il force `torch>=2.14` / `numpy>=2.4`). Utilisez toujours `requirements/kaggle.txt`.
- **Installation PySR/Julia trop lente :** laissez `NO_PYSR = True` par défaut ; n'activez `pysr>=2.7` que dans une session dédiée avec Internet actif.
