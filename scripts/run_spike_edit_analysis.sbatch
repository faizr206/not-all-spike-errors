#!/usr/bin/env bash
#SBATCH --job-name=spike-edit
#SBATCH --nodelist=ws-l5-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-6%1
#SBATCH --output=logs/spike-edit-%A_%a.out
#SBATCH --error=logs/spike-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

CONFIGS=(
  config/shd_matched_qif_mlp.yaml
  config/shd_matched_lif_mlp.yaml
  config/shd_matched_rf_mlp.yaml
  config/shd_matched_brf_mlp.yaml
  config/cifar10dvs_qif.yaml
  config/cifar10dvs_lif.yaml
  config/cifar10dvs_brf_original_style.yaml
)
RUN_NAMES=(
  shd_matched_qif_mlp
  shd_matched_lif_mlp
  shd_matched_rf_mlp
  shd_matched_brf_mlp
  cifar10dvs_qif
  cifar10dvs_lif
  cifar10dvs_brf_original_style
)
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
TASK_COUNT=${#RUN_NAMES[@]}
if (( TASK_ID < 0 || TASK_ID >= TASK_COUNT )); then
  echo "Invalid array task $TASK_ID; expected 0..$((TASK_COUNT - 1))" >&2
  exit 2
fi

CONFIG="${CONFIGS[$TASK_ID]}"
RUN_NAME="${RUN_NAMES[$TASK_ID]}"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
OUTPUT_DIR="${RUN_DIR}/${SPIKE_EDIT_OUTPUT_NAME:-spike_edit_analysis}"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi

mkdir -p logs "$OUTPUT_DIR"

echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Run:       $RUN_NAME"
echo "Output:    $OUTPUT_DIR"
echo "Started:   $(date)"

# Conditions are stored separately, so a requeued or repeated array resumes
# completed probability/operation pairs. Extra sbatch arguments are forwarded
# to the Python analysis and may override these defaults.
srun "$PYTHON_BIN" scripts/run_spike_edit_analysis.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --experiment-name "$RUN_NAME" \
  --device cuda \
  --levels 0.01,0.025,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5 \
  --repeats 10 \
  --diagnostic-levels 0.1,0.2,0.3,0.4,0.5 \
  --diagnostic-samples 16 \
  --voltage-neurons 6 \
  --num-workers 12 \
  --disallow-geometric-loss \
  "$@"

echo "Finished:  $(date)"
