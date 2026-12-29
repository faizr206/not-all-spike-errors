#!/usr/bin/env bash
# Insertion/deletion asymmetry analyses for the new temporal datasets
# (UCI HAR, MIT-BIH LIF MLPs, depth 2/3/4). One array task per dataset:
#   1. five-op mechanism analysis (deletion/insertion/swap/ins-prop/del-count)
#      for every depth checkpoint,
#   2. threshold-slack census + causal theta sweep (depth trio),
#   3. depth gain-law study (proportional insertion vs deletion).
# Requires the checkpoints from run_temporal_train_spike_edit.sbatch.
#SBATCH --job-name=temporal-asym
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/temporal-asym-%A_%a.out
#SBATCH --error=logs/temporal-asym-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

DATASETS=(har mitbih)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]:?This script must be submitted as a Slurm array job}"
BASE="results/${DATASET}_matched_lif_mlp"
MODELS="${DATASET}_matched_lif_mlp@2@512,${DATASET}_matched_lif_mlp_w512_d3@3@512,${DATASET}_matched_lif_mlp_w512_d4@4@512"
CONFIG="config/${DATASET}_matched_lif_mlp.yaml"

# MIT-BIH's test split is ~58k beats; cap the five-op sweep like SSC, and use a
# smaller eval batch to bound activation memory at T=187.
EXTRA_ARGS=()
if [[ "$DATASET" == "mitbih" ]]; then
  EXTRA_ARGS+=(--max-samples 6000 --eval-batch-size 256)
fi

mkdir -p logs
echo "Job:       $SLURM_JOB_ID"
echo "Task:      $SLURM_ARRAY_TASK_ID"
echo "Node:      $(hostname)"
echo "Dataset:   $DATASET"
echo "Started:   $(date)"

# ---- 1. five-op mechanism analysis per depth -------------------------------
for SPEC in ${MODELS//,/ }; do
  IFS='@' read -r EXP DEPTH _WIDTH <<< "$SPEC"
  OUT_DIR="results/${EXP}/asymmetry_analysis_sweep"
  mkdir -p "$OUT_DIR"
  echo "[$(date)] five-op asymmetry: $EXP"
  "$PYTHON_BIN" scripts/analyze_edit_asymmetry.py \
    --config "$CONFIG" \
    --checkpoint "results/${EXP}/checkpoint_best.pt" \
    --output-dir "$OUT_DIR" \
    --device cuda \
    --levels 0.1,0.3,0.5 \
    --repeats 2 \
    --skip-scope \
    --hidden-width 512 \
    --hidden-depth "$DEPTH" \
    --threads 6 \
    --num-workers 4 \
    "${EXTRA_ARGS[@]}"
done

# ---- 2. threshold-slack census + causal theta sweep ------------------------
echo "[$(date)] threshold slack: $DATASET"
"$PYTHON_BIN" scripts/analyze_threshold_slack.py \
  --config "$CONFIG" \
  --models "$MODELS" \
  --device cuda \
  --num-workers 4

# ---- 3. depth gain-law study -----------------------------------------------
echo "[$(date)] depth gain law: $DATASET"
"$PYTHON_BIN" scripts/run_depth_and_spectral.py \
  --step 4 \
  --config "$CONFIG" \
  --models "$MODELS" \
  --device cuda \
  --num-workers 4

echo "Finished:  $(date)"
