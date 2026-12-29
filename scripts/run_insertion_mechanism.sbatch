#!/usr/bin/env bash
# Mechanism tests for the insertion/deletion asymmetry (scripts/analyze_insertion_mechanism.py):
# direction of the change, support (silent neurons), floor -> rotation via row sums, swap.
# One array task per model (CPU; ~10-20 min per MLP, longer for the two VGG CNNs).
#   -> results/insertion_mechanism/per_model/<exp>/
# After all tasks finish, build the report:
#   python scripts/analyze_insertion_mechanism.py --summarize-only
# Submit: sbatch scripts/run_insertion_mechanism.sbatch   (or --array=N for one model)
#SBATCH --job-name=ins-mech
#SBATCH --partition=ws-ia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=23:55:00
#SBATCH --array=0-21
#SBATCH --output=logs/ins-mech-%A_%a.out
#SBATCH --error=logs/ins-mech-%A_%a.err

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
MODELS+=("dvsgesture_matched_lif@@@config/dvsgesture_matched_lif.yaml")
MODELS+=("cifar10dvs_lif@@@config/cifar10dvs_lif.yaml")

SPEC="${MODELS[$SLURM_ARRAY_TASK_ID]}"
EXTRA=()
case "$SPEC" in
  dvsgesture_matched_lif@*) EXTRA=(--eval-batch-size 32) ;;
  cifar10dvs_lif@*)         EXTRA=(--eval-batch-size 64) ;;
esac
echo "Node: $(hostname)  task $SLURM_ARRAY_TASK_ID  model $SPEC"
echo "Started: $(date)"
"$PYTHON_BIN" scripts/analyze_insertion_mechanism.py --models "$SPEC" --device cpu \
  --threads "$SLURM_CPUS_PER_TASK" --max-samples 2000 --levels 0.3 0.5 --repeats 2 "${EXTRA[@]}"
echo "Finished: $(date)"
