# Guide de déploiement sur Oracle Cloud Infrastructure (`GUIDE_ORACLE_CLOUD.md`)

**Rôle d'Oracle Cloud (OCI) dans l'architecture :** environnement Linux permanent **exclusivement CPU** pour les traitements prolongés compatibles avec l'offre Always Free, les vérifications automatisées, la distillation SciPy et le stockage/synchronisation de résultats.

> **Sécurité financière :** ce guide utilise uniquement des ressources **Always Free**. Ne créez jamais de forme (*shape*) payante et ne fournissez aucun identifiant ou clé privée à des tiers.

---

## 1. Ressources Always Free adaptées au projet

Oracle Cloud propose deux familles gratuites (selon disponibilité de la région) :

| Forme OCI Always Free | Ressources | Recommandation pour `neural_ode_symbolic` |
| :--- | :--- | :--- |
| **VM.Standard.A1.Flex (Ampere ARM64)** *(recommandée)* | Jusqu'à **4 OCPU**, **24 Go RAM**, 200 Go disque | Supporte toutes les chaînes CPU (`workers=2` à `3`), y compris `SERGIO` et le prétraitement `erythroid`. |
| **VM.Standard.E2.1.Micro (AMD x86_64)** | **1 OCPU**, **1 Go RAM**, ~47 Go disque | Utiliser `workers=1`, activer 2–4 Go de swap, et **transférer les caches `prepared*.npz` (< 2 Mo)** au lieu de charger les `.h5ad` bruts. |

Aucun GPU n'est inclus dans l'offre gratuite OCI. Toute la configuration OCI force `NEURAL_ODE_DEVICE=cpu` et installe la roue PyTorch CPU-only (gain de ~2,5 Go de disque).

---

## 2. Création de la VM dans la console Web Oracle Cloud

1. Connectez-vous sur [https://cloud.oracle.com](https://cloud.oracle.com).
2. Allez dans **Compute → Instances → Create instance**.
3. **Name :** `neural-ode-worker`.
4. **Image and shape :**
   - **Image :** `Canonical Ubuntu 22.04` ou `24.04`.
   - **Shape :** choisissez une forme marquée **Always Free-eligible** (`VM.Standard.A1.Flex` en priorité, sinon `VM.Standard.E2.1.Micro`).
5. **Networking :** conservez le VCN par défaut avec **Assign a public IPv4 address**.
6. **Add SSH keys :** téléchargez la clé privée générée (conservez-la précieusement en local) ou collez votre clé publique `~/.ssh/id_ed25519.pub`.
7. Vérifiez le bandeau latéral : **Always Free-eligible**, puis cliquez sur **Create**.

---

## 3. Installation automatique (Option A : Python natif + venv)

Connectez-vous en SSH depuis votre terminal local :
```bash
ssh -i /chemin/vers/cle_privee.key ubuntu@<IP_PUBLIQUE_OCI>
```

Lancez le script d'installation préparé (crée `/opt/neural_ode_symbolic`, le venv, installe PyTorch CPU + `requirements/oci.txt`, crée `oci_workspace/` et vérifie l'environnement) :
```bash
curl -fsSL https://raw.githubusercontent.com/cheikhmouilah/neural_ode_symbolic/cloud-migration/deploy/oci/install_oci.sh | bash
```
*(Ou après `git clone`, exécutez `bash deploy/oci/install_oci.sh`.)*

Sur une VM **1 Go RAM** (`E2.1.Micro`), ajoutez un fichier swap avant d'installer/exécuter :
```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

---

## 4. Déploiement conteneurisé (Option B : Docker / Docker Compose)

Si Docker est installé sur la VM :
```bash
cd /opt/neural_ode_symbolic
docker compose -f deploy/oci/docker-compose.yml build
docker compose -f deploy/oci/docker-compose.yml up
```

Pour lancer une campagne synthétique persistante en tâche de fond :
```bash
docker compose -f deploy/oci/docker-compose.yml run -d --name neural_ode_synth neural-ode-worker \
  python -u run_everything.py --only synthetic --workers 1 --no-pysr
docker logs -f neural_ode_synth
```

Les volumes montent automatiquement :
- `oci_workspace/data`
- `oci_workspace/results`
- `oci_workspace/checkpoints`
- `oci_workspace/logs`
- `oci_workspace/figures_article`
- `oci_workspace/bundles`

---

## 5. Exécution de campagnes longues & gestion des logs

### Lancement en arrière-plan (`nohup`) avec reprise automatique
```bash
bash deploy/oci/run_campaign_oci.sh synthetic 1
```
- Le PID est enregistré dans `oci_workspace/logs/campaign_synthetic.pid`.
- Les logs horodatés sont dans `oci_workspace/logs/campaign_synthetic_*.log`.
- Suivre la progression :
  ```bash
  tail -f oci_workspace/logs/campaign_synthetic_*.log
  ```
- Arrêter proprement (la reprise relancera uniquement les graines restantes) :
  ```bash
  kill "$(cat oci_workspace/logs/campaign_synthetic.pid)"
  ```

### Exécution en service permanent (`systemd`, optionnel)
```bash
sudo cp deploy/oci/neural-ode.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now neural-ode.service
sudo systemctl status neural-ode.service
```

---

## 6. Transfert de résultats vers/depuis OCI

Créer un bundle vérifié SHA-256 sur OCI :
```bash
source /opt/neural_ode_symbolic/.venv/bin/activate
python scripts_cloud/bundle_cli.py export --out oci_workspace/bundles/oci_results.tar.gz --note "OCI CPU campaign"
```

Rapatrier le bundle sur votre ordinateur personnel via `scp` :
```bash
scp -i /chemin/vers/cle_privee.key ubuntu@<IP_PUBLIQUE_OCI>:/opt/neural_ode_symbolic/oci_workspace/bundles/oci_results.tar.gz ./
```

Vérifier l'intégrité localement (ou importer dans Colab/Kaggle) :
```bash
python scripts_cloud/bundle_cli.py import --bundle ./oci_results.tar.gz --dest ./imported_oci
```

---

## 7. Points de vigilance

- **Architecture ARM64 (`A1.Flex`) :** la plupart des roues Python (`numpy`, `scipy`, `torch` CPU, `scikit-learn`) disposent de wheels `aarch64`. En cas de paquet source lent à compiler (`numba`/`scvelo`), installez `g++`/`cmake` ou préférez la roue conda-forge.
- **Ne pas stocker de gros `.h5ad` dans Git :** utilisez `prepared*.npz` (< 2 Mo) ou `scp`.
- **Aucune exposition réseau non sécurisée :** le conteneur n'expose aucun port public par défaut.
