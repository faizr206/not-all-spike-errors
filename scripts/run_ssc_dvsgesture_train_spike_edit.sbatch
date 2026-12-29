#!/usr/bin/env bash
#SBATCH --job-name=ssc-dvsg-edit
#SBATCH --nodelist=ws-l5-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-7%1
#SBATCH --output=logs/ssc-dvsg-edit-%A_%a.out
#SBATCH --error=logs/ssc-dvsg-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

CONFIGS=(
  config/ssc_matched_qif_mlp.yaml
  config/ssc_matched_lif_mlp.yaml
  config/ssc_matched_rf_mlp.yaml
  config/ssc_matched_brf_mlp.yaml
  config/dvsgesture_matched_qif.yaml
  config/dvsgesture_matched_lif.yaml
  config/dvsgesture_matched_rf.yaml
  config/dvsgesture_matched_brf.yaml
)
RUN_NAMES=(
  ssc_matched_qif_mlp
  ssc_matched_lif_mlp
  ssc_matched_rf_mlp
  ssc_matched_brf_mlp
  dvsgesture_matched_qif
  dvsgesture_matched_lif
  dvsgesture_matched_rf
  dvsgesture_matched_brf
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if (( TASK_ID < 0 || TASK_ID >= ${#RUN_NAMES[@]} )); then
  echo "Invalid array task $TASK_ID; expected 0..$((${#RUN_NAMES[@]} - 1))" >&2
  exit 2
fi

CONFIG="${CONFIGS[$TASK_ID]}"
RUN_NAME="${RUN_NAMES[$TASK_ID]}"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
ANALYSIS_DIR="${RUN_DIR}/spike_edit_per_timestep_analysis"

if (( TASK_ID >= 4 )); then
  DVS_CACHE="data/DVSGesture/spikingjelly_cache"
  if [[ ! -f "$DVS_CACHE/.frames_16_time_complete" ]]; then
    echo "DVS Gesture cache is not ready; submit through scripts/submit_ssc_dvsgesture_train_spike_edit.sh" >&2
    exit 2
  fi
fi

mkdir -p logs "$RUN_DIR" "$ANALYSIS_DIR"
echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Run:       $RUN_NAME"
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
  srun "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME" \
    --skip-training
else
  echo "No complete checkpoint found; training from the configured initialization."
  srun "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME"
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Training did not produce checkpoint: $CHECKPOINT" >&2
  exit 1
fi

# This is the new local-in-time edit: round(p * N_t) insertions/deletions are
# selected within each sample, hidden layer, and timestep. Silent timesteps
# remain silent under insertion.
srun "$PYTHON_BIN" scripts/run_spike_edit_analysis.py \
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
  --disallow-geometric-loss \
  "$@"

echo "Finished:  $(date)"
