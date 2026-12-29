#!/usr/bin/env bash
# Class-balanced hydraulic valve LIF MLP (depth 2/3/4): train with
# inverse-frequency class weights and run the per-timestep spike-edit
# dose-response analysis.  The unweighted valve models sit close to the
# majority class under 30% edits (every op ~= 0.49), which masks the
# insertion/deletion asymmetry -- the same metric-masking failure as
# unweighted MIT-BIH.
#SBATCH --job-name=valve-bal-edit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-2%2
#SBATCH --output=logs/valve-bal-edit-%A_%a.out
#SBATCH --error=logs/valve-bal-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

RUN_NAMES=(
  hydraulic_valve_matched_lif_mlp_balanced
  hydraulic_valve_matched_lif_mlp_balanced_w512_d3
  hydraulic_valve_matched_lif_mlp_balanced_w512_d4
)
DEPTHS=(2 3 4)

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
CONFIG="config/hydraulic_valve_matched_lif_mlp_balanced.yaml"
RUN_NAME="${RUN_NAMES[$TASK_ID]}"
DEPTH="${DEPTHS[$TASK_ID]}"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
ANALYSIS_DIR="${RUN_DIR}/spike_edit_per_timestep_analysis"

mkdir -p logs "$RUN_DIR" "$ANALYSIS_DIR"
echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Run:       $RUN_NAME (depth $DEPTH)"
echo "Started:   $(date)"

TRAINING_COMPLETE=false
if [[ -f "$CHECKPOINT" ]]; then
  if "$PYTHON_BIN" -c 'import sys, torch, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
state = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
raise SystemExit(0 if int(state.get("epoch", -1)) >= int(cfg["train"]["epochs"]) else 1)' \
    "$CONFIG" "$CHECKPOINT"; then
    TRAINING_COMPLETE=true
  fi
fi

if [[ "$TRAINING_COMPLETE" == true ]]; then
  echo "Checkpoint exists; rebuilding clean/shuffled evaluation without training."
  "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME" \
    --hidden-width 512 \
    --hidden-depth "$DEPTH" \
    --skip-training
else
  echo "Training with balanced class weights."
  "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME" \
    --hidden-width 512 \
    --hidden-depth "$DEPTH"
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Training did not produce checkpoint: $CHECKPOINT" >&2
  exit 1
fi

"$PYTHON_BIN" scripts/run_spike_edit_analysis.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$ANALYSIS_DIR" \
  --experiment-name "$RUN_NAME" \
  --device cuda \
  --edit-scope timestep \
  --levels 0.01,0.025,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5 \
  --repeats 10 \
  --diagnostic-levels 0.1,0.2,0.3,0.4,0.5 \
  --diagnostic-samples 16 \
  --voltage-neurons 6 \
  --num-workers 12 \
  --eval-batch-size 128 \
  --hidden-width 512 \
  --hidden-depth "$DEPTH" \
  --disallow-geometric-loss \
  "$@"

echo "Finished:  $(date)"
