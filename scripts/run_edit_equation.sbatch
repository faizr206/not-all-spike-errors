#!/usr/bin/env bash
# Predictions of the closed-form deletion/insertion equations
# (scripts/analyze_edit_equation.py), one array task per MLP (CPU).
#   -> results/edit_equation/per_model/<exp>.json
# After all tasks: python scripts/analyze_edit_equation.py --summarize-only
#SBATCH --job-name=edit-eq
#SBATCH --partition=ws-ia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-23
#SBATCH --output=logs/edit-eq-%A_%a.out
#SBATCH --error=logs/edit-eq-%A_%a.err

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PYTHON_BIN="${PYTHON:-python}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
"$PYTHON_BIN" scripts/analyze_edit_equation.py --index "$SLURM_ARRAY_TASK_ID" \
  --threads "$SLURM_CPUS_PER_TASK" --max-samples 1000 --repeats 2
