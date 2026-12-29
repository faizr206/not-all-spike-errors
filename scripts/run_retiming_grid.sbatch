#!/usr/bin/env bash
#SBATCH --job-name=retiming-v2
#SBATCH --nodelist=ws-l4-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=23:55:00
#SBATCH --array=0-5%1
#SBATCH --output=logs/retiming-v2-%A_%a.out
#SBATCH --error=logs/retiming-v2-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

if [[ ! -x scripts/run_retiming_grid.sh ]]; then
  echo "Project not found at $ROOT_DIR (submit from the repository root or set PROJECT_DIR)." >&2
  exit 2
fi

# One array task per run that already has spike-retiming results. The %1 array
# throttle is intentional because every task is pinned to the same GPU node.
RUN_NAMES=(
  cifar10dvs_lif
  cifar10dvs_brf_original_style
  shd_lif
  shd_lif_mlp
  shd_brf_original_style
  shd_brf_original_style_mlp
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if (( TASK_ID < 0 || TASK_ID >= ${#RUN_NAMES[@]} )); then
  echo "Invalid array task $TASK_ID; expected 0..$((${#RUN_NAMES[@]} - 1))" >&2
  exit 2
fi

RUN_NAME="${RUN_NAMES[$TASK_ID]}"
CONFIG="config/${RUN_NAME}.yaml"
RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
OUTPUT_DIR="${RUN_DIR}/retiming_attack_v2"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi

mkdir -p logs "$OUTPUT_DIR"

echo "Job: $SLURM_JOB_ID"
echo "Array task: $TASK_ID"
echo "Run: $RUN_NAME"
echo "Node: $(hostname)"
echo "Output: $OUTPUT_DIR"
echo "Started: $(date)"

# Keep the original nine budgets and 20 attack steps, while placing every new
# attack artifact, summary, and per-budget log below retiming_attack_v2.
# Extra arguments supplied to sbatch are forwarded and can override defaults.
srun scripts/run_retiming_grid.sh \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --jobs all \
  --steps 20 \
  "$@"

echo "Finished: $(date)"
