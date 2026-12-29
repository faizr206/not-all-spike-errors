#!/usr/bin/env bash
# Paper hardening, part 1: seed replicates for the depth-3/4 LIF MLPs.
#
# The depth claim ("insertion damage grows with depth, deletion barely moves")
# rests on single-seed depth-3/4 models; only depth 2 has seed replicates
# (summary report, Table tab:seeds). This array retrains SHD, HAR, and
# hydraulic leakage at depth 3 and 4 with seeds 43 and 44 (12 runs) and runs
# the same five-op battery as the cross-family sweep
# (levels 0.1/0.3/0.5, 2 paired repeats, all-layer scope, --skip-scope), so
# each new run is directly comparable to the seed-42 *_w512_d{3,4} runs.
#
# Initialization matches the seed-42 models exactly: SHD depth 4 uses its
# warm-init config (xavier_uniform, gain 2.0); HAR and hydraulic depth 3/4 and
# SHD depth 3 use the base config with --hidden-width/--hidden-depth.
#
# Outputs go to results/<run>/asymmetry_analysis_sweep/. These runs have no
# spike_edit_per_timestep_analysis folder, so run_asymmetry_sweep.py does NOT
# pick them up and the 1,110-condition law pool stays unchanged.
#
# Submit via scripts/submit_hardening.sh.
#SBATCH --job-name=harden-seed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/harden-seed-%A_%a.out
#SBATCH --error=logs/harden-seed-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

# task -> (family, depth, seed); order: family-major, then depth, then seed.
FAMILIES=(shd shd shd shd har har har har hydraulic_leak hydraulic_leak hydraulic_leak hydraulic_leak)
DEPTHS=(3 3 4 4 3 3 4 4 3 3 4 4)
SEEDS=(43 44 43 44 43 44 43 44 43 44 43 44)

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array job}"
if (( TASK_ID < 0 || TASK_ID >= ${#FAMILIES[@]} )); then
  echo "Invalid array task $TASK_ID; expected 0..$((${#FAMILIES[@]} - 1))" >&2
  exit 2
fi

FAMILY="${FAMILIES[$TASK_ID]}"
DEPTH="${DEPTHS[$TASK_ID]}"
SEED="${SEEDS[$TASK_ID]}"
RUN_NAME="${FAMILY}_matched_lif_mlp_w512_d${DEPTH}_seed${SEED}"

# SHD depth 4 has its own warm-init config; everything else reuses the base
# config with explicit width/depth overrides (as the seed-42 runs did).
SIZE_ARGS=()
if [[ "$FAMILY" == "shd" && "$DEPTH" == "4" ]]; then
  CONFIG="config/shd_matched_lif_mlp_w512_d4.yaml"
else
  CONFIG="config/${FAMILY}_matched_lif_mlp.yaml"
  SIZE_ARGS=(--hidden-width 512 --hidden-depth "$DEPTH")
fi

RUN_DIR="results/${RUN_NAME}"
CHECKPOINT="${RUN_DIR}/checkpoint_best.pt"
OUT_DIR="${RUN_DIR}/asymmetry_analysis_sweep"

mkdir -p logs "$RUN_DIR"
echo "Job:       $SLURM_JOB_ID"
echo "Task:      $TASK_ID"
echo "Node:      $(hostname)"
echo "Run:       $RUN_NAME (depth $DEPTH, seed $SEED)"
echo "Config:    $CONFIG ${SIZE_ARGS[*]}"
echo "Started:   $(date)"

# ---- 1. train (resume-safe) ------------------------------------------------
TRAINING_COMPLETE=false
if [[ -f "$CHECKPOINT" ]]; then
  if "$PYTHON_BIN" -c 'import sys, torch, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
state = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
raise SystemExit(0 if int(state.get("epoch", -1)) >= int(cfg["train"]["epochs"]) else 1)' \
    "$CONFIG" "${RUN_DIR}/checkpoint_latest.pt" 2>/dev/null; then
    TRAINING_COMPLETE=true
  fi
fi

if [[ "$TRAINING_COMPLETE" == true ]]; then
  echo "Training already complete; rebuilding clean/shuffled evaluation only."
  "$PYTHON_BIN" -m src.run_experiment --config "$CONFIG" --experiment-name "$RUN_NAME" \
    --seed "$SEED" "${SIZE_ARGS[@]}" --skip-training
else
  "$PYTHON_BIN" -m src.run_experiment --config "$CONFIG" --experiment-name "$RUN_NAME" \
    --seed "$SEED" "${SIZE_ARGS[@]}"
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Training did not produce checkpoint: $CHECKPOINT" >&2
  exit 1
fi

# ---- 2. five-op battery, sweep protocol -------------------------------------
if [[ -f "${OUT_DIR}/asymmetry_summary.csv" ]]; then
  echo "Battery already done: ${OUT_DIR}/asymmetry_summary.csv"
else
  mkdir -p "$OUT_DIR"
  "$PYTHON_BIN" scripts/analyze_edit_asymmetry.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OUT_DIR" \
    --device cuda \
    --levels 0.1,0.3,0.5 \
    --repeats 2 \
    --skip-scope \
    "${SIZE_ARGS[@]}" \
    --threads 6 \
    --num-workers 4
fi

echo "Finished:  $(date)"
