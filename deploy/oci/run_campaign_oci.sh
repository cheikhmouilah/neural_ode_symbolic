#!/usr/bin/env bash
# Resumable CPU-only campaign launcher for Oracle Cloud Linux VM
# Usage: bash deploy/oci/run_campaign_oci.sh [toggle|real|synthetic|sergio] [workers]
set -euo pipefail

APP_DIR="${APP_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
WORK_DIR="${OCI_WORK_ROOT:-$APP_DIR/oci_workspace}"
ONLY="${1:-synthetic}"
WORKERS="${2:-1}"

export NEURAL_ODE_PLATFORM=oci
export NEURAL_ODE_DEVICE=cpu
export OCI_WORK_ROOT="$WORK_DIR"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NODE_THREADS=1
export PYTHONUTF8=1

mkdir -p "$WORK_DIR/logs"
LOG_FILE="$WORK_DIR/logs/campaign_${ONLY}_$(date -u +%Y%m%dT%H%M%SZ).log"

PY="$APP_DIR/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "Starting OCI campaign: only=$ONLY workers=$WORKERS log=$LOG_FILE"
nohup "$PY" -u "$APP_DIR/run_everything.py" \
  --only "$ONLY" \
  --workers "$WORKERS" \
  --sergio-parallel 1 \
  --no-pysr \
  > "$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > "$WORK_DIR/logs/campaign_${ONLY}.pid"
echo "Launched PID=$PID. Monitor with: tail -f $LOG_FILE"
