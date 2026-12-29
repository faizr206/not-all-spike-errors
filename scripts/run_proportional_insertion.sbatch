#!/usr/bin/env bash
# Why rate-proportional insertion is mild but a bit worse than deletion
# (scripts/analyze_proportional_insertion.py): same-budget insertion ladder (capacity fix,
# exact per-neuron counts, time-anchored), continuous gain references, propagation fits,
# and a gain / allocation / timing current split at hidden1.
# One array task per MLP (CPU; a few minutes to ~20 min each).
#   -> results/proportional_insertion/per_model/<exp>/
# After all tasks finish: python scripts/analyze_proportional_insertion.py --summarize-only
# Submit: sbatch scripts/run_proportional_insertion.sbatch   (or --array=N for one model)
#SBATCH --job-name=prop-ins
#SBATCH --partition=ws-ia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/prop-ins-%A_%a.out
#SBATCH --error=logs/prop-ins-%A_%a.err

set -euo pipefail
ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p logs
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"

MODELS=()
for EXP in shd ssc dvsgesture dvslip har gasdrift hydraulic_accum hydraulic_cooler hydraulic_leak hydraulic_stable; do
  MODELS+=("${EXP}_matched_lif_mlp@@@config/${EXP}_matched_lif_mlp.yaml")
done
MODELS+=("shd_matched_lif_mlp_w512_d3@3@512@config/shd_matched_lif_mlp.yaml")
MODELS+=("shd_matched_lif_mlp_w512_d4@4@512@config/shd_matched_lif_mlp_w512_d4.yaml")
MODELS+=("gasdrift_matched_lif_mlp_w512_d3@3@512@config/gasdrift_matched_lif_mlp.yaml")
MODELS+=("gasdrift_matched_lif_mlp_w512_d4@4@512@config/gasdrift_matched_lif_mlp.yaml")
for DS in shd ssc; do
  for N in brf qif rf; do
    MODELS+=("${DS}_matched_${N}_mlp@@@config/${DS}_matched_${N}_mlp.yaml")
  done
done

SPEC="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "Node: $(hostname)  task $SLURM_ARRAY_TASK_ID  model $SPEC"
echo "Started: $(date)"
"$PYTHON_BIN" scripts/analyze_proportional_insertion.py --models "$SPEC" --device cpu \
  --threads "$SLURM_CPUS_PER_TASK" --max-samples 2000 --levels 0.3 0.5 --extra-levels 1.0 --repeats 2
echo "Finished: $(date)"
