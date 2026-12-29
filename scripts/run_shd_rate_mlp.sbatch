#!/usr/bin/env bash
#SBATCH --job-name=shd-rate-mlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/shd-rate-mlp-%j.out
#SBATCH --error=logs/shd-rate-mlp-%j.err

# Rate-only control: non-spiking ANN MLP on time-collapsed SHD rates.
# Compares against results/shd_lif_mlp (clean 0.577 / shuffled 0.505) and
# results/shd_matched_lif_mlp (clean 0.699 / shuffled 0.554).

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

CONFIG="${CONFIG:-config/shd_rate_mlp.yaml}"
RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .yaml)}"

echo "Job:      $SLURM_JOB_ID"
echo "Config:   $CONFIG"
echo "Run name: $RUN_NAME"
echo "Node:     $(hostname)"
echo "Started:  $(date)"

"$PYTHON_BIN" scripts/train_shd_rate_mlp.py \
  --config "$CONFIG" \
  --experiment-name "$RUN_NAME"

echo "Finished: $(date)"
