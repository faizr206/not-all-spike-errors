#!/usr/bin/env bash
# Two follow-ups from the paper's open questions (week 13 next steps).
#
# Batch normalization as the cause of the CNN / ReLU-control failures:
#   task 0  eval only: five-op analysis of the three LIF CNNs (DVS Gesture, CIFAR10-DVS,
#           DVS-Lip) with every BatchNorm's running statistics re-estimated on training data
#           edited the same way (scripts/analyze_edit_asymmetry.py --bn-recalibrate).
#           -> results/<cnn>/asymmetry_analysis_bnrecal/
#   task 1  ReLU control: (a) train shd_rate_mlp_nobn (no BN), run the input-edit control
#           on it; (b) rerun the control on the BN model with recalibrated statistics.
#           -> results/shd_rate_mlp_nobn/input_edit_asymmetry/,
#              results/shd_rate_mlp/input_edit_asymmetry_bnrecal/
#   task 2  train the DVS Gesture LIF CNN without BN (dvsgesture_matched_lif_nobn) and run
#           the five-op analysis.  -> results/dvsgesture_matched_lif_nobn/asymmetry_analysis_sweep/
#
# Depth versus initialization on SHD:
#   task 3  train the depth-3 SHD LIF MLP with the depth-4 warm init
#           (shd_matched_lif_mlp_w512_d3_warm) and run the five-op analysis.
#           -> results/shd_matched_lif_mlp_w512_d3_warm/asymmetry_analysis_sweep/
#
# Submit: sbatch scripts/run_bn_and_warm_d3.sbatch   (or --array=N for one task)
#SBATCH --job-name=bn-warm-d3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-3
#SBATCH --output=logs/bn-warm-d3-%A_%a.out
#SBATCH --error=logs/bn-warm-d3-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID:-local}"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
mkdir -p logs
echo "Job:       ${SLURM_JOB_ID:-}  task $TASK_ID  on $(hostname)"
echo "Started:   $(date)"

five_op() {  # five_op <experiment> <config> <out-subdir> [extra args...]
  local exp="$1" config="$2" sub="$3"
  shift 3
  local out_dir="results/${exp}/${sub}"
  if [[ -f "$out_dir/asymmetry_summary.csv" ]]; then
    echo "[$(date)] $out_dir already finished; skipping (move it to backup_* to rerun)"
    return 0
  fi
  mkdir -p "$out_dir"
  echo "[$(date)] five-op asymmetry: $exp -> $sub"
  "$PYTHON_BIN" scripts/analyze_edit_asymmetry.py \
    --config "$config" \
    --checkpoint "results/${exp}/checkpoint_best.pt" \
    --output-dir "$out_dir" \
    --device cuda \
    --levels 0.1,0.3,0.5 \
    --repeats 2 \
    --skip-scope \
    --threads 4 \
    --num-workers 6 \
    "$@" 2>&1 | tee "$out_dir/run.log"
}

train_run_experiment() {  # train_run_experiment <config> <name>; skips if finished
  local config="$1" name="$2"
  local ckpt="results/${name}/checkpoint_best.pt"
  if [[ -f "$ckpt" ]] && "$PYTHON_BIN" -c 'import sys, torch, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
state = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
raise SystemExit(0 if int(state.get("epoch", -1)) >= int(cfg["train"]["epochs"]) else 1)' "$config" "$ckpt"; then
    echo "[$(date)] $name already trained; reusing $ckpt"
  else
    echo "[$(date)] training $name"
    "$PYTHON_BIN" -m src.run_experiment --config "$config" --experiment-name "$name"
  fi
  [[ -f "$ckpt" ]] || { echo "Training did not produce $ckpt" >&2; exit 1; }
}

case "$TASK_ID" in
  0)
    five_op dvsgesture_matched_lif config/dvsgesture_matched_lif.yaml asymmetry_analysis_bnrecal \
      --bn-recalibrate 20 --eval-batch-size 64
    five_op cifar10dvs_lif config/cifar10dvs_lif.yaml asymmetry_analysis_bnrecal \
      --bn-recalibrate 12 --eval-batch-size 64
    five_op dvslip_matched_lif config/dvslip_matched_lif.yaml asymmetry_analysis_bnrecal \
      --bn-recalibrate 40 --eval-batch-size 64
    ;;
  1)
    if [[ ! -f results/shd_rate_mlp_nobn/checkpoint_best.pt ]]; then
      echo "[$(date)] training shd_rate_mlp_nobn"
      "$PYTHON_BIN" scripts/train_shd_rate_mlp.py --config config/shd_rate_mlp_nobn.yaml \
        --experiment-name shd_rate_mlp_nobn
    fi
    echo "[$(date)] input-edit control: shd_rate_mlp_nobn"
    "$PYTHON_BIN" scripts/eval_analog_input_edits.py \
      --config config/shd_rate_mlp_nobn.yaml \
      --checkpoint results/shd_rate_mlp_nobn/checkpoint_best.pt \
      --output-dir results/shd_rate_mlp_nobn/input_edit_asymmetry
    echo "[$(date)] input-edit control: shd_rate_mlp with recalibrated BN"
    "$PYTHON_BIN" scripts/eval_analog_input_edits.py \
      --config config/shd_rate_mlp.yaml \
      --checkpoint results/shd_rate_mlp/checkpoint_best.pt \
      --output-dir results/shd_rate_mlp/input_edit_asymmetry_bnrecal \
      --bn-recalibrate
    ;;
  2)
    train_run_experiment config/dvsgesture_matched_lif_nobn.yaml dvsgesture_matched_lif_nobn
    five_op dvsgesture_matched_lif_nobn config/dvsgesture_matched_lif_nobn.yaml \
      asymmetry_analysis_sweep --eval-batch-size 64
    ;;
  3)
    train_run_experiment config/shd_matched_lif_mlp_w512_d3_warm.yaml shd_matched_lif_mlp_w512_d3_warm
    five_op shd_matched_lif_mlp_w512_d3_warm config/shd_matched_lif_mlp_w512_d3_warm.yaml \
      asymmetry_analysis_sweep
    ;;
  *)
    echo "Invalid array task $TASK_ID; expected 0..3" >&2
    exit 2
    ;;
esac

echo "Finished:  $(date)"
