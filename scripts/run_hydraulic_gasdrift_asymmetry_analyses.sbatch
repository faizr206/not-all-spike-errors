#!/usr/bin/env bash
# Insertion/deletion asymmetry analyses for the new real-world temporal
# datasets (UCI hydraulic condition monitoring, 5 targets; UCI gas sensor
# array drift; LIF MLPs, depth 2/3/4). One array task per dataset:
#   1. five-op mechanism analysis (deletion/insertion/swap/ins-prop/del-count)
#      for every depth checkpoint,
#   2. threshold-slack census + causal theta sweep (depth trio),
#   3. depth gain-law study (proportional insertion vs deletion),
#   4. code-structure probe (per-class dose response + hidden/input shuffle).
# Requires the checkpoints from run_hydraulic_gasdrift_train_spike_edit.sbatch.
#SBATCH --job-name=hyd-gas-asym
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-5%2
#SBATCH --output=logs/hyd-gas-asym-%A_%a.out
#SBATCH --error=logs/hyd-gas-asym-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

DATASETS=(hydraulic_cooler hydraulic_valve hydraulic_leak hydraulic_accum hydraulic_stable gasdrift)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]:?This script must be submitted as a Slurm array job}"
BASE="${DATASET}_matched_lif_mlp"
MODELS="${BASE}@2@512,${BASE}_w512_d3@3@512,${BASE}_w512_d4@4@512"
CONFIG="config/${BASE}.yaml"

# Gas drift's time axis is only T=16 steps, so the hidden window-shuffle scan
# must use sub-T windows.
PROBE_ARGS=()
if [[ "$DATASET" == "gasdrift" ]]; then
  PROBE_ARGS+=(--windows 2,4,8)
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
    --num-workers 4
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
  --num-workers 4

# ---- 4. code-structure probe ------------------------------------------------
echo "[$(date)] code-structure probe: $DATASET"
"$PYTHON_BIN" scripts/analyze_code_structure.py \
  --config "$CONFIG" \
  --models "$MODELS" \
  --output-dir "results/${DATASET}_code_structure_probe" \
  --device cuda \
  --eval-batch-size 256 \
  "${PROBE_ARGS[@]}"

echo "Finished:  $(date)"
