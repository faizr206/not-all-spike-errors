#!/usr/bin/env bash
# Bin DVS-Lip raw events into T=30 48x48 count frames (CPU only).
# Output: data/DVS-Lip_frames/T30/{train,test}_{x,y}.npy + .complete
#SBATCH --job-name=prepare-dvslip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/prepare-dvslip-%j.out
#SBATCH --error=logs/prepare-dvslip-%j.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p logs

echo "Node:    $(hostname)"
echo "Started: $(date)"
"$PYTHON_BIN" scripts/prepare_dvslip.py --timesteps 30 --size 48 "$@"
echo "Finished: $(date)"
