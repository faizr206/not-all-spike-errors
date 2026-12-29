#!/usr/bin/env bash
#SBATCH --job-name=shd-mlp-geom
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
# 4 neuron types x 5 ratios x 3 seeds = 60 tasks.
#SBATCH --array=0-59%1
#SBATCH --output=logs/shd-mlp-geom-%A_%a.out
#SBATCH --error=logs/shd-mlp-geom-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

NEURONS=(qif lif rf brf)
RATIOS=(1 1.5 2 3 10)
SEEDS=(42 43 44)
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
TASK_COUNT=$((${#NEURONS[@]} * ${#RATIOS[@]} * ${#SEEDS[@]}))
if (( TASK_ID < 0 || TASK_ID >= TASK_COUNT )); then
  echo "Invalid array task $TASK_ID; expected 0..$((TASK_COUNT - 1))" >&2
  exit 2
fi

NEURON_INDEX=$((TASK_ID % ${#NEURONS[@]}))
RATIO_INDEX=$(((TASK_ID / ${#NEURONS[@]}) % ${#RATIOS[@]}))
SEED_INDEX=$((TASK_ID / (${#NEURONS[@]} * ${#RATIOS[@]})))
NEURON="${NEURONS[$NEURON_INDEX]}"
RATIO="${RATIOS[$RATIO_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"
CONFIG="config/shd_matched_${NEURON}_mlp_geometric.yaml"
RUN_NAME="shd_matched_${NEURON}_mlp_geometric_ratio${RATIO}_seed${SEED}"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
PERTURBATION_DIR="${RUN_DIR}/temporal_perturbations"
if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi

echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Neuron:    $NEURON"
echo "Ratio:     $RATIO (final:first timestep loss weight)"
echo "Seed:      $SEED"
echo "Config:    $CONFIG"
echo "Run name:  $RUN_NAME"
echo "Node:      $(hostname)"
echo "Started:   $(date)"

if [[ -f "$CHECKPOINT" ]]; then
  echo "Checkpoint already exists; skipping training: $CHECKPOINT"
else
  "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME" \
    --temporal-loss-geometric-ratio "$RATIO" \
    --seed "$SEED"
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Training did not produce checkpoint: $CHECKPOINT" >&2
  exit 1
fi

# Evaluate every requested perturbation level. Each condition is checkpointed
# separately below PERTURBATION_DIR, so requeued jobs resume completed work.
"$PYTHON_BIN" scripts/run_temporal_perturbations.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$PERTURBATION_DIR" \
  --experiment-name "$RUN_NAME" \
  --device cuda \
  --repeats 10 \
  --num-workers 12

echo "Finished:  $(date)"
