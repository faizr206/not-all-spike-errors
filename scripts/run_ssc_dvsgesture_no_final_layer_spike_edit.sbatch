#!/usr/bin/env bash
#SBATCH --job-name=no-final-edit
#SBATCH --nodelist=ws-l4-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-7%1
#SBATCH --output=logs/no-final-edit-%A_%a.out
#SBATCH --error=logs/no-final-edit-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"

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
EXCLUDED_LAYERS=(
  hidden1 hidden1 hidden1 hidden1
  classifier classifier classifier classifier
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if (( TASK_ID < 0 || TASK_ID >= ${#RUN_NAMES[@]} )); then
  echo "Invalid array task $TASK_ID; expected 0..$((${#RUN_NAMES[@]} - 1))" >&2
  exit 2
fi

CONFIG="${CONFIGS[$TASK_ID]}"
RUN_NAME="${RUN_NAMES[$TASK_ID]}"
EXCLUDED_LAYER="${EXCLUDED_LAYERS[$TASK_ID]}"
CHECKPOINT="results/${RUN_NAME}/checkpoint_best.pt"
OUTPUT_DIR="results/${RUN_NAME}/spike_edit_per_timestep_no_final_spiking_layer"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi
mkdir -p logs "$OUTPUT_DIR"

echo "Job:             $SLURM_JOB_ID"
echo "Task:            $TASK_ID"
echo "Node:            $(hostname)"
echo "Run:             $RUN_NAME"
echo "Excluded layer:  $EXCLUDED_LAYER"
echo "Started:         $(date)"

srun "$PYTHON_BIN" scripts/run_spike_edit_analysis.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --experiment-name "$RUN_NAME" \
  --device cuda \
  --edit-scope timestep \
  --exclude-perturb-layer "$EXCLUDED_LAYER" \
  --levels 0.01,0.025,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5 \
  --repeats 10 \
  --diagnostic-levels 0.1,0.2,0.3,0.4,0.5 \
  --diagnostic-samples 16 \
  --voltage-neurons 6 \
  --num-workers 12 \
  --disallow-geometric-loss \
  "$@"

echo "Finished: $(date)"
