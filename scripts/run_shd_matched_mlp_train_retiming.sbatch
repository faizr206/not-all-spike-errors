#!/usr/bin/env bash
#SBATCH --job-name=shd-matched-mlp
#SBATCH --nodelist=ws-l4-013
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=23:55:00
#SBATCH --array=0-3%1
#SBATCH --output=logs/shd-matched-mlp-%A_%a.out
#SBATCH --error=logs/shd-matched-mlp-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -x scripts/run_retiming_grid.sh ]]; then
  echo "Project not found at $ROOT_DIR" >&2
  exit 2
fi

NEURONS=(lif rf brf qif)
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if (( TASK_ID < 0 || TASK_ID >= ${#NEURONS[@]} )); then
  echo "Invalid array task $TASK_ID; expected 0..$((${#NEURONS[@]} - 1))" >&2
  exit 2
fi

NEURON="${NEURONS[$TASK_ID]}"
RUN_NAME="shd_matched_${NEURON}_mlp"
CONFIG="config/${RUN_NAME}.yaml"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
ATTACK_DIR="${RUN_DIR}/retiming_attack_v2"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi

mkdir -p logs "$ATTACK_DIR"

echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Neuron:    $NEURON"
echo "Config:    $CONFIG"
echo "Node:      $(hostname)"
echo "Started:   $(date)"

if [[ -f "$CHECKPOINT" ]]; then
  echo "Checkpoint already exists; skipping training: $CHECKPOINT"
else
  "$PYTHON_BIN" -m src.run_experiment --config "$CONFIG"
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Training did not produce checkpoint: $CHECKPOINT" >&2
  exit 1
fi

# Binf uses 20 optimization steps. B1 and B0 use their source-aligned default
# of 40 steps. The attack runner resumes completed samples after interruption.
scripts/run_retiming_grid.sh \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$ATTACK_DIR" \
  --device cuda \
  --jobs 3 \
  --max-attacked 100 \
  -- \
  --record-activity \
  --activity-successes 4 \
  --activity-neurons 6

echo "Finished:  $(date)"
