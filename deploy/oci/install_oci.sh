#!/usr/bin/env bash
# Automated installer for Oracle Cloud Infrastructure (OCI) Always Free Linux VM
# Supports Ubuntu 22.04/24.04 (x86_64 AMD Micro & aarch64 Ampere A1)
# NO paid resources are created. CPU-only PyTorch wheel saves ~2.5 GB disk.
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/neural_ode_symbolic}"
WORK_DIR="${OCI_WORK_ROOT:-$APP_DIR/oci_workspace}"
REPO_URL="${NEURAL_ODE_REPO_URL:-https://github.com/cheikhmouilah/neural_ode_symbolic.git}"
BRANCH="${NEURAL_ODE_BRANCH:-cloud-migration}"

echo "=== [1/5] Installing system packages ==="
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip git build-essential curl tmux htop

echo "=== [2/5] Preparing directory layout at $APP_DIR ==="
sudo mkdir -p "$APP_DIR"
sudo chown -R "$USER:$USER" "$APP_DIR"
if [ ! -d "$APP_DIR/.git" ]; then
  git clone -b "$BRANCH" "$REPO_URL" "$APP_DIR"
else
  echo "Repository already exists at $APP_DIR; pulling latest $BRANCH..."
  git -C "$APP_DIR" pull --ff-only || true
fi

mkdir -p "$WORK_DIR"/{data,results,checkpoints,logs,figures_article,bundles}

echo "=== [3/5] Creating virtual environment & installing CPU-only PyTorch ==="
python3 -m venv "$APP_DIR/.venv"
source "$APP_DIR/.venv/bin/activate"
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r "$APP_DIR/requirements/oci.txt"

echo "=== [4/5] Running environment & pre-registration checks ==="
export NEURAL_ODE_PLATFORM=oci
export NEURAL_ODE_DEVICE=cpu
export OCI_WORK_ROOT="$WORK_DIR"
export PYTHONUTF8=1
python "$APP_DIR/scripts_cloud/check_env.py" | tee "$WORK_DIR/logs/oci_env_snapshot.json"
python "$APP_DIR/checks/prereg.py" verify || true

echo "=== [5/5] Done! ==="
echo "Next: transfer prepared*.npz or download datasets with:"
echo "  source $APP_DIR/.venv/bin/activate"
echo "  python $APP_DIR/setup_all.py --no-venv --skip-pip --no-pysr"
echo "Or launch a resumable CPU campaign in background:"
echo "  bash $APP_DIR/deploy/oci/run_campaign_oci.sh synthetic 1"
