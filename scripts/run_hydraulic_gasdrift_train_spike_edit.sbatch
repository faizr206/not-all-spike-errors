#!/usr/bin/env bash
# Train the LIF MLP on the new real-world temporal datasets (UCI hydraulic
# condition monitoring, 5 targets; UCI gas sensor array drift) at hidden depth
# 2/3/4 and run the per-timestep spike insertion/deletion dose-response
# analysis on every checkpoint. Depth 3/4 reuse the base config through
# --hidden-width/--hidden-depth, matching the temporal (HAR/mitbih) runs.
#
# Submit through scripts/submit_hydraulic_gasdrift_lif_asymmetry.sh so the
# asymmetry analyses run automatically once training finishes.
#SBATCH --job-name=hyd-gas-edit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-17%2
#SBATCH --output=logs/hyd-gas-edit-%A_%a.out
#SBATCH --error=logs/hyd-gas-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

DATASETS=(hydraulic_cooler hydraulic_valve hydraulic_leak hydraulic_accum hydraulic_stable gasdrift)
CONFIGS=()
RUN_NAMES=()
DEPTHS=()
for DATASET in "${DATASETS[@]}"; do
  BASE="${DATASET}_matched_lif_mlp"
  CONFIGS+=("config/${BASE}.yaml" "config/${BASE}.yaml" "config/${BASE}.yaml")
  RUN_NAMES+=("$BASE" "${BASE}_w512_d3" "${BASE}_w512_d4")
  DEPTHS+=(2 3 4)
done

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if (( TASK_ID < 0 || TASK_ID >= ${#RUN_NAMES[@]} )); then
  echo "Invalid array task $TASK_ID; expected 0..$((${#RUN_NAMES[@]} - 1))" >&2
  exit 2
fi

CONFIG="${CONFIGS[$TASK_ID]}"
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
echo "Config:    $CONFIG"
echo "Started:   $(date)"

# A fresh run trains and then automatically writes the standard clean versus
# full-shuffle report. A resumed run reuses the best checkpoint and rebuilds
# those evaluation artifacts without retraining.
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
  echo "No complete checkpoint found; training from the configured initialization."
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

# Matched-budget per-timestep spike edits: round(p * N_t) insertions/deletions
# within each sample, hidden layer, and timestep.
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
