#!/usr/bin/env bash
# Paper hardening, part 2: five-op battery on the recurrent SHD models.
#
# Every model in the summary report is feedforward and the SHD LIF MLP sits at
# 69.9% clean. Two recurrent SHD checkpoints already exist and are evaluated
# here without retraining:
#   shd_matched_lif  (LIF RSNN, 2x512, 67.4% clean, keeps 25% under shuffle)
#   shd_matched_brf  (BRF RSNN, 2x512, 85.6% clean, keeps 35% under shuffle)
# Both are strongly timing-dependent, so they test whether the asymmetry and
# the cosine law extend to competitive, order-reading recurrent models.
#
# Protocol = the SHD MLP deep dive (Table tab:ops): levels 0.05..0.5,
# 3 paired repeats, full test set, plus the single-layer scope runs.
#
# Edit semantics: edits act on each recurrent layer's OUTPUT spike train, i.e.
# on the feedforward path to the next layer / readout. The layer's own
# recurrent feedback sees the unedited spikes. This is the same hook point the
# clean-vs-shuffle numbers for these models used (RSNNSpikeNet.forward), and
# must be stated as such in the paper.
#
# Submit via scripts/submit_hardening.sh.
#SBATCH --job-name=harden-rsnn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/harden-rsnn-%A_%a.out
#SBATCH --error=logs/harden-rsnn-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

EXPERIMENTS=(shd_matched_lif shd_matched_brf)
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
EXP="${EXPERIMENTS[$TASK_ID]:?Invalid array task $TASK_ID}"

CONFIG="config/${EXP}.yaml"
CHECKPOINT="results/${EXP}/checkpoint_best.pt"
OUT_DIR="results/${EXP}/asymmetry_analysis"

for f in "$CONFIG" "$CHECKPOINT"; do
  [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 2; }
done

mkdir -p logs "$OUT_DIR"
echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Model:     $EXP"
echo "Started:   $(date)"

"$PYTHON_BIN" scripts/analyze_edit_asymmetry.py \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUT_DIR" \
  --device cuda \
  --levels 0.05,0.1,0.2,0.3,0.4,0.5 \
  --repeats 3 \
  --scope-levels 0.1,0.3,0.5 \
  --scope-repeats 2 \
  --threads 6 \
  --num-workers 4

echo "Finished:  $(date)"
