#!/usr/bin/env bash
# Insertion/deletion asymmetry analyses for DVS-Lip.
#   task 0 (LIF MLP depth 2/3/4):
#     1. five-op mechanism analysis (deletion/insertion/swap/ins-prop/del-count)
#        for every depth checkpoint,
#     2. threshold-slack census + causal theta sweep (depth trio),
#     3. depth gain-law study (proportional insertion vs deletion).
#   task 1 (LIF VGG CNN): five-op mechanism analysis.
# Requires the checkpoints from run_dvslip_train_spike_edit.sbatch.
#SBATCH --job-name=dvslip-asym
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-1
#SBATCH --output=logs/dvslip-asym-%A_%a.out
#SBATCH --error=logs/dvslip-asym-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
mkdir -p logs
echo "Job:       ${SLURM_JOB_ID:-}"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Started:   $(date)"

five_op() {  # five_op <experiment> <config> [extra args...]
  local exp="$1" config="$2"
  shift 2
  local out_dir="results/${exp}/asymmetry_analysis_sweep"
  mkdir -p "$out_dir"
  echo "[$(date)] five-op asymmetry: $exp"
  # run.log is what scripts/run_asymmetry_sweep.py --aggregate-only checks.
  "$PYTHON_BIN" scripts/analyze_edit_asymmetry.py \
    --config "$config" \
    --checkpoint "results/${exp}/checkpoint_best.pt" \
    --output-dir "$out_dir" \
    --device cuda \
    --levels 0.1,0.3,0.5 \
    --repeats 2 \
    --skip-scope \
    --threads 4 \
    --num-workers 4 \
    "$@" 2>&1 | tee "$out_dir/run.log"
}

if (( TASK_ID == 0 )); then
  CONFIG="config/dvslip_matched_lif_mlp.yaml"
  MODELS="dvslip_matched_lif_mlp@2@512,dvslip_matched_lif_mlp_w512_d3@3@512,dvslip_matched_lif_mlp_w512_d4@4@512"

  # ---- 1. five-op mechanism analysis per depth -----------------------------
  for SPEC in ${MODELS//,/ }; do
    IFS='@' read -r EXP DEPTH _WIDTH <<< "$SPEC"
    five_op "$EXP" "$CONFIG" --hidden-width 512 --hidden-depth "$DEPTH" --eval-batch-size 128
  done

  # ---- 2. threshold-slack census + causal theta sweep ----------------------
  echo "[$(date)] threshold slack: dvslip"
  "$PYTHON_BIN" scripts/analyze_threshold_slack.py \
    --config "$CONFIG" \
    --models "$MODELS" \
    --device cuda \
    --num-workers 4

  # ---- 3. depth gain-law study ---------------------------------------------
  echo "[$(date)] depth gain law: dvslip"
  "$PYTHON_BIN" scripts/run_depth_and_spectral.py \
    --step 4 \
    --config "$CONFIG" \
    --models "$MODELS" \
    --device cuda \
    --num-workers 4
elif (( TASK_ID == 1 )); then
  five_op dvslip_matched_lif config/dvslip_matched_lif.yaml --eval-batch-size 64
else
  echo "Invalid array task $TASK_ID; expected 0..1" >&2
  exit 2
fi

echo "Finished:  $(date)"
