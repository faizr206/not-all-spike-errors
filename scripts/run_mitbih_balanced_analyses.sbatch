#!/usr/bin/env bash
# Asymmetry battery for the class-balanced MIT-BIH models (requires the
# checkpoints from run_mitbih_balanced_train.sbatch): five-op mechanism
# analysis per depth plus the code-structure probe (per-class dose response,
# hidden/input temporal sensitivity) on depth 2.
#SBATCH --job-name=mitbih-bal-asym
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/mitbih-bal-asym-%A.out
#SBATCH --error=logs/mitbih-bal-asym-%A.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

CONFIG="config/mitbih_matched_lif_mlp_balanced.yaml"
MODELS="mitbih_matched_lif_mlp_balanced@2@512,mitbih_matched_lif_mlp_balanced_w512_d3@3@512,mitbih_matched_lif_mlp_balanced_w512_d4@4@512"

echo "Job:       $SLURM_JOB_ID"
echo "Node:      $(hostname)"
echo "Started:   $(date)"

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
    --repeats 3 \
    --skip-scope \
    --hidden-width 512 \
    --hidden-depth "$DEPTH" \
    --threads 6 \
    --num-workers 4 \
    --max-samples 6000 \
    --eval-batch-size 256
done

echo "[$(date)] code structure probe (balanced d2 vs unweighted d2 + har d2)"
"$PYTHON_BIN" scripts/analyze_code_structure.py \
  --config config/mitbih_matched_lif_mlp_balanced.yaml \
  --models "mitbih_matched_lif_mlp_balanced@2@512,mitbih_matched_lif_mlp_balanced_w512_d3@3@512,har_matched_lif_mlp@2@512@config/har_matched_lif_mlp.yaml" \
  --results-root results \
  --output-dir results/mitbih_code_structure_probe_balanced \
  --device cuda \
  --max-samples 12000 \
  --eval-batch-size 256 \
  --num-workers 8 \
  --op-repeats 4 \
  --windows 2,4,8,16,32,64

echo "Finished:  $(date)"
