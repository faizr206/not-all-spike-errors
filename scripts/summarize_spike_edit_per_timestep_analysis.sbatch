#!/usr/bin/env bash
#SBATCH --job-name=spike-step-summary
#SBATCH --nodelist=ws-l5-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/spike-step-summary-%j.out
#SBATCH --error=logs/spike-step-summary-%j.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p logs
"$PYTHON_BIN" scripts/summarize_spike_edit_analysis.py \
  --analysis-dir-name spike_edit_per_timestep_analysis \
  --output-dir results/spike_edit_per_timestep_summary
