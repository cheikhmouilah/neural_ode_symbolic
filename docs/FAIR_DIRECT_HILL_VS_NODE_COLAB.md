# Exécution Colab — comparaison appariée Hill directe / Neural ODE

Cette expérience est post hoc et n'a pas été pré-enregistrée. Ne remplacez pas les anciens JSON.

## 1. Récupérer la branche de remédiation

Dans une nouvelle cellule Colab :

```python
!git clone --branch review2-remediation https://github.com/cheikhmouilah/neural_ode_symbolic.git
%cd /content/neural_ode_symbolic
```

Si le dépôt est déjà cloné, récupérez la branche correspondante et vérifiez qu'elle est active :

```bash
git fetch origin
git checkout review2-remediation
git pull --ff-only origin review2-remediation
```

## 2. Monter Google Drive et vérifier le fichier préparé

Le fichier préparé utilisé lors de l'audit CPU/GPU du 1er janvier 2027 était enregistré sous `neural_ode_symbolic/audit_runs/20270101_141538/prepared.npz`. Vérifiez d'abord que ce chemin existe toujours :

```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import hashlib, shutil

src = Path('/content/drive/MyDrive/neural_ode_symbolic/audit_runs/20270101_141538/prepared.npz')
expected_sha = '5ca69a6d1144f370655b02a7458a7a5a8653db50a36d7b1498fbfd7eb1c45599'
if not src.is_file():
    raise FileNotFoundError(f'Fichier préparé introuvable : {src}')

actual_sha = hashlib.sha256(src.read_bytes()).hexdigest()
print('SHA-256 :', actual_sha)
assert actual_sha == expected_sha, 'Le fichier préparé ne correspond pas à l’artefact audité.'

dst = Path('/content/neural_ode_symbolic/real_data/results/real/prepared.npz')
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dst)
print('Copié vers :', dst)
```

**Ne poursuivez pas si le SHA-256 ne correspond pas.** Si le fichier n'est plus à cet endroit, recherchez l'artefact `prepared.npz` déjà vérifié plutôt que de choisir arbitrairement une autre version.

## 3. Vérifier les dépendances et le GPU

Le runner utilise PyTorch, SciPy, scikit-learn et torchdiffeq. Scanpy/scVelo ne sont pas nécessaires si `prepared.npz` existe déjà.

```python
!pip -q install scipy scikit-learn torchdiffeq
import torch, numpy, scipy, sklearn
print('Python/PyTorch :', torch.__version__)
print('CUDA disponible :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU :', torch.cuda.get_device_name(0))
```

Le runner fixe explicitement `--device cuda`; il doit s'arrêter en cas de GPU indisponible plutôt que de produire silencieusement une campagne CPU :

```python
assert torch.cuda.is_available(), 'Sélectionner un runtime GPU dans Colab avant de lancer la campagne.'
```

## 4. Lancer les cinq graines

```bash
python real_data/scripts/run_fair_direct_vs_node.py \
  --config real_pancreas.json \
  --seeds 0 1 2 3 4 \
  --device cuda \
  --tag fair_v1
```

Chaque graine produit un JSON distinct dans `real_data/results/real/`. Les sorties historiques `real_none_seed*.json` ne sont pas écrasées.

## 5. Auditer et résumer les sorties

```bash
python real_data/scripts/summarize_fair_direct_vs_node.py \
  --results-dir real_data/results/real \
  --tag fair_v1 \
  --config real_pancreas \
  --seeds 0 1 2 3 4
```

Le résumé contrôle les cinq fichiers, les graines, le SHA de configuration, les métriques finies et les méthodes attendues. Il produit les moyennes ± écarts-types population et les différences appariées par graine. Ces statistiques restent descriptives ; cinq graines ne justifient pas à elles seules une affirmation de significativité.

## 6. Sauvegarder les résultats dans Google Drive

```python
from pathlib import Path
import shutil

src_dir = Path('/content/neural_ode_symbolic/real_data/results/real')
dst_dir = Path('/content/drive/MyDrive/neural_ode_symbolic/fair_direct_vs_node_20270102')
dst_dir.mkdir(parents=True, exist_ok=True)
for p in sorted(src_dir.glob('fair_v1_real_pancreas_seed*.json')):
    shutil.copy2(p, dst_dir / p.name)
```

Transmettez ensuite les cinq JSON et le texte du résumé pour l'audit final. Ne mettez à jour ni les tableaux du manuscrit ni les conclusions avant cette vérification.
