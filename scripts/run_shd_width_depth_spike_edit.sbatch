#!/usr/bin/env bash
#SBATCH --job-name=shd-width-depth-edit
#SBATCH --nodelist=ws-l5-012
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
# 4 neuron types x 3 widths x 3 depths = 36 tasks.
#SBATCH --array=0-35%1
#SBATCH --output=logs/shd-width-depth-edit-%A_%a.out
#SBATCH --error=logs/shd-width-depth-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
SWEEP_CONFIG="${SHD_WIDTH_DEPTH_CONFIG:-config/shd_width_depth_spike_edit_sweep.yaml}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$SWEEP_CONFIG" ]]; then
  echo "Sweep config not found: $SWEEP_CONFIG" >&2
  exit 2
fi

mapfile -t TASK_SPEC < <(
  "$PYTHON_BIN" scripts/resolve_shd_width_depth_task.py \
    --config "$SWEEP_CONFIG" \
    --task-id "$TASK_ID"
)
if (( ${#TASK_SPEC[@]} != 10 )); then
  echo "Could not resolve task $TASK_ID from $SWEEP_CONFIG" >&2
  exit 2
fi
NEURON="${TASK_SPEC[0]}"
CONFIG="${TASK_SPEC[1]}"
WIDTH="${TASK_SPEC[2]}"
DEPTH="${TASK_SPEC[3]}"
RUN_NAME="${TASK_SPEC[4]}"
LEVELS="${TASK_SPEC[5]}"
REPEATS="${TASK_SPEC[6]}"
DIAGNOSTIC_LEVELS="${TASK_SPEC[7]}"
DIAGNOSTIC_SAMPLES="${TASK_SPEC[8]}"
VOLTAGE_NEURONS="${TASK_SPEC[9]}"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
OUTPUT_DIR="${RUN_DIR}/spike_edit_per_timestep_analysis"

mkdir -p logs "$RUN_DIR" "$OUTPUT_DIR"
echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Neuron:    $NEURON"
echo "Width:     $WIDTH"
echo "Depth:     $DEPTH"
echo "Run:       $RUN_NAME"
echo "Config:    $CONFIG"
echo "Started:   $(date)"

if [[ -f "$CHECKPOINT" ]]; then
  echo "Checkpoint already exists; skipping training: $CHECKPOINT"
else
  srun "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME" \
    --hidden-width "$WIDTH" \
    --hidden-depth "$DEPTH"
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Training did not produce checkpoint: $CHECKPOINT" >&2
  exit 1
fi

# This is the normal analysis: every hidden spiking layer is edited.  The
# additional next-layer diagnostic inside the analyzer uses isolated source
# edits only for causal attribution of immediate downstream spike changes.
srun "$PYTHON_BIN" scripts/run_spike_edit_analysis.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --experiment-name "$RUN_NAME" \
  --hidden-width "$WIDTH" \
  --hidden-depth "$DEPTH" \
  --device cuda \
  --edit-scope timestep \
  --levels "$LEVELS" \
  --repeats "$REPEATS" \
  --diagnostic-levels "$DIAGNOSTIC_LEVELS" \
  --diagnostic-samples "$DIAGNOSTIC_SAMPLES" \
  --voltage-neurons "$VOLTAGE_NEURONS" \
  --num-workers 12 \
  --disallow-geometric-loss \
  "$@"

echo "Finished:  $(date)"
