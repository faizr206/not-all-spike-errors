#!/usr/bin/env bash
# Train the DVS-Lip models (LIF MLP depth 2/3/4 and the LIF VGG CNN, T=30) and
# run the per-timestep spike insertion/deletion dose-response analysis on each
# checkpoint. Depth 3/4 reuse the base MLP config through --hidden-width /
# --hidden-depth, matching the har/mitbih *_w512_d* runs.
#
# Submit through scripts/submit_dvslip.sh so the asymmetry analyses and the
# aggregation run automatically once training finishes.
#SBATCH --job-name=dvslip-edit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-3
#SBATCH --output=logs/dvslip-edit-%A_%a.out
#SBATCH --error=logs/dvslip-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

FRAMES="data/DVS-Lip_frames/T30/.complete"
if [[ ! -f "$FRAMES" ]]; then
  echo "DVS-Lip frames are not ready ($FRAMES); run scripts/prepare_dvslip.sbatch first" >&2
  exit 2
fi

CONFIGS=(
  config/dvslip_matched_lif_mlp.yaml
  config/dvslip_matched_lif_mlp.yaml
  config/dvslip_matched_lif_mlp.yaml
  config/dvslip_matched_lif.yaml
)
RUN_NAMES=(
  dvslip_matched_lif_mlp
  dvslip_matched_lif_mlp_w512_d3
  dvslip_matched_lif_mlp_w512_d4
  dvslip_matched_lif
)
DEPTHS=(2 3 4 0)  # 0 = CNN, no hidden-size override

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

SIZE_ARGS=()
if (( DEPTH > 0 )); then
  SIZE_ARGS=(--hidden-width 512 --hidden-depth "$DEPTH")
fi

mkdir -p logs "$RUN_DIR" "$ANALYSIS_DIR"
echo "Job:       ${SLURM_JOB_ID:-}"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Run:       $RUN_NAME"
echo "Config:    $CONFIG"
echo "Depth:     $DEPTH"
echo "Started:   $(date)"

# A fresh run trains and then writes the standard clean versus full-shuffle
# report. A finished checkpoint is reused and only the evaluation is rebuilt.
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
    "${SIZE_ARGS[@]}" \
    --skip-training
else
  echo "No complete checkpoint found; training from the configured initialization."
  "$PYTHON_BIN" -m src.run_experiment \
    --config "$CONFIG" \
    --experiment-name "$RUN_NAME" \
    "${SIZE_ARGS[@]}"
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
  --num-workers 6 \
  "${SIZE_ARGS[@]}" \
  --disallow-geometric-loss \
  "$@"

echo "Finished:  $(date)"
