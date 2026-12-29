#!/usr/bin/env bash
# Rate-proportional move on the 14 feedforward rate-coded families of the poster mechanism
# figure (scripts/run_proportional_move_sweep.py), with deletion re-run as a check.
# One array task per family (CPU).  -> results/proportional_move_sweep/per_model/<exp>.csv
# After all tasks: python scripts/run_proportional_move_sweep.py --summarize-only
# Submit: sbatch scripts/run_proportional_move_sweep.sbatch   (or --array=N for one model)
#SBATCH --job-name=prop-move
#SBATCH --partition=ws-ia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-13
#SBATCH --output=logs/prop-move-%A_%a.out
#SBATCH --error=logs/prop-move-%A_%a.err

set -euo pipefail
ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p logs
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"

MODELS=(shd_matched_lif_mlp ssc_matched_lif_mlp shd_matched_brf_mlp ssc_matched_brf_mlp
  har_matched_lif_mlp gasdrift_matched_lif_mlp dvsgesture_matched_lif_mlp dvslip_matched_lif_mlp
  hydraulic_cooler_matched_lif_mlp hydraulic_leak_matched_lif_mlp hydraulic_stable_matched_lif_mlp
  hydraulic_accum_matched_lif_mlp hydraulic_valve_matched_lif_mlp_balanced mitbih_matched_lif_mlp_balanced)

EXP="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "Node: $(hostname)  task $SLURM_ARRAY_TASK_ID  model $EXP"
echo "Started: $(date)"
"$PYTHON_BIN" scripts/run_proportional_move_sweep.py --models "$EXP" \
  --threads "$SLURM_CPUS_PER_TASK" --levels 0.1 0.3 0.5 --repeats 3
echo "Finished: $(date)"
