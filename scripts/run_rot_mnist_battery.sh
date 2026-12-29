#!/usr/bin/env bash
# Train the dr_snn matched LIF MLP on the snn-temporal rotation benchmarks
# (reversal / OddCount, MNIST) and replicate the SHD analysis battery, attacks
# excluded:
#
#   data      render fixed reversal/oddcount MNIST splits to data/rot_tasks/*.npz
#   train     {rev,odd}_mnist_matched_lif_mlp at depth 2/3/4 (width 512)
#   analysis  per experiment: training-time shuffle eval (from training),
#             spike-edit dose response, cross-depth asymmetry sweep;
#             base (d2) experiments additionally: asymmetry deep-dive and the
#             temporal perturbation sweep (shuffle/jitter/del/ins/time-scaling)
#   depth     depth-gain-law fit (d2/d3/d4) per task
#   summary   scoped cross-experiment aggregation (rot_mnist_asymmetry_sweep_summary)
#
# Every step is idempotent: finished artifacts are skipped, so the script can be
# re-run to resume. Logs: logs/rot_mnist_battery/<step>.log
#
# Usage: bash scripts/run_rot_mnist_battery.sh [data|train|analysis|depth|summary|all]
set -uo pipefail

PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LOGDIR="$ROOT/logs/rot_mnist_battery"
mkdir -p "$LOGDIR"
rm -f "$LOGDIR/failures.txt"

TSNN_REPO="${TSNN_REPO:?set TSNN_REPO to the snn-temporal repository root}"
TSNN_DATA="${TSNN_DATA:?set TSNN_DATA to the snn-temporal data directory}"
DATA_ROOT=data/rot_tasks

TASKS=(rev odd)
DEPTHS=(2 3 4)

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

run_logged() { # run_logged <step-name> <cmd...>
  local name=$1; shift
  log "START $name"
  if "$@" >"$LOGDIR/$name.log" 2>&1; then
    log "OK   $name"
  else
    log "FAIL $name (see $LOGDIR/$name.log)"
    echo "$name" >>"$LOGDIR/failures.txt"
    return 1
  fi
}

exp_fields() { # exp_fields <task> <depth> -> "<exp> <config> [extra flags...]"
  local base="$1_mnist_matched_lif_mlp"
  case "$2" in
    2) echo "$base config/${base}.yaml" ;;
    3) echo "${base}_w512_d3 config/${base}.yaml --hidden-width 512 --hidden-depth 3" ;;
    4) echo "${base}_w512_d4 config/${base}_w512_d4.yaml" ;;
    *) echo "UNSUPPORTED_DEPTH" ;;
  esac
}

# ---------------------------------------------------------------- data ------
stage_data() {
  if [[ -f $DATA_ROOT/rev_mnist_test.npz && -f $DATA_ROOT/odd_mnist_test.npz ]]; then
    log "skip data generation (test npz files exist in $DATA_ROOT)"
    return
  fi
  run_logged generate_data $PY scripts/generate_rot_task_data.py \
    --source-root "$TSNN_REPO" --data-root "$TSNN_DATA" --out-root "$DATA_ROOT"
}

# --------------------------------------------------------------- train ------
stage_train() {
  local task depth exp cfg extra
  for task in "${TASKS[@]}"; do
    for depth in "${DEPTHS[@]}"; do
      read -r exp cfg extra <<<"$(exp_fields "$task" "$depth")"
      if [[ -f results/$exp/checkpoint_best.pt ]]; then
        log "skip train $exp (checkpoint exists)"
        continue
      fi
      run_logged "train_$exp" $PY -m src.run_experiment --config "$cfg" --experiment-name "$exp" $extra
    done
  done
}

# ------------------------------------------------------------ analysis ------
analyze_exp() { # analyze_exp <task> <depth>
  local task=$1 depth=$2 exp cfg extra ckpt
  read -r exp cfg extra <<<"$(exp_fields "$task" "$depth")"
  ckpt="results/$exp/checkpoint_best.pt"
  if [[ ! -f $ckpt ]]; then
    log "FAIL analyze $exp (no checkpoint)"
    echo "analyze_$exp" >>"$LOGDIR/failures.txt"
    return 1
  fi
  local ov=()
  case "$depth" in 3) ov=(--hidden-width 512 --hidden-depth 3) ;; esac

  if [[ -f results/$exp/spike_edit_per_timestep_analysis/spike_edit_analysis.json ]]; then
    log "skip spike_edit $exp"
  else
    run_logged "spike_edit_$exp" $PY scripts/run_spike_edit_analysis.py \
      --config "$cfg" --checkpoint "$ckpt" \
      --output-dir "results/$exp/spike_edit_per_timestep_analysis" \
      --experiment-name "$exp" --edit-scope timestep --repeats 10 \
      --device cuda --disallow-geometric-loss "${ov[@]}"
  fi

  if [[ -f results/$exp/asymmetry_analysis_sweep/asymmetry_summary.csv ]]; then
    log "skip asymmetry sweep $exp"
  else
    run_logged "asym_sweep_$exp" $PY scripts/analyze_edit_asymmetry.py \
      --config "$cfg" --checkpoint "$ckpt" \
      --output-dir "results/$exp/asymmetry_analysis_sweep" \
      --levels 0.1,0.3,0.5 --repeats 2 --skip-scope \
      --threads 6 --num-workers 2 --device cuda "${ov[@]}"
  fi
}

analyze_base_extra() { # analyze_base_extra <task>  (deep-dive + temporal perturbations, d2 only)
  local task=$1
  local base="${task}_mnist_matched_lif_mlp"
  local cfg="config/${base}.yaml"
  local ckpt="results/$base/checkpoint_best.pt"

  if [[ -f results/$base/asymmetry_analysis/asymmetry_summary.csv ]]; then
    log "skip asymmetry deep-dive $base"
  else
    run_logged "asym_deep_dive_$base" $PY scripts/analyze_edit_asymmetry.py \
      --config "$cfg" --checkpoint "$ckpt" \
      --output-dir "results/$base/asymmetry_analysis" \
      --levels 0.05,0.1,0.2,0.3,0.4,0.5 --repeats 3 \
      --threads 6 --num-workers 2 --device cuda
  fi

  if [[ -f results/$base/temporal_perturbations/temporal_perturbations.csv ]]; then
    log "skip temporal perturbations $base"
  else
    run_logged "temporal_perturbations_$base" $PY scripts/run_temporal_perturbations.py \
      --config "$cfg" --checkpoint "$ckpt" \
      --output-dir "results/$base/temporal_perturbations" \
      --perturbations full_shuffle,window_shuffle,uniform_jitter,gaussian_jitter,spike_deletion,spike_insertion,time_scaling,global_shift \
      --repeats 10 --device cuda
  fi
}

stage_analysis() {
  local depth p1 p2
  for depth in "${DEPTHS[@]}"; do
    log "analysis wave: depth $depth (rev & odd in parallel)"
    analyze_exp rev "$depth" & p1=$!
    analyze_exp odd "$depth" & p2=$!
    wait $p1 || true
    wait $p2 || true
    if [[ "$depth" == "2" ]]; then
      analyze_base_extra rev & p1=$!
      analyze_base_extra odd & p2=$!
      wait $p1 || true
      wait $p2 || true
    fi
  done
}

# --------------------------------------------------------------- depth ------
stage_depth() {
  local task base
  for task in "${TASKS[@]}"; do
    base="${task}_mnist_matched_lif_mlp"
    if [[ -f results/$base/depth_gain_law/depth_gain_law.csv ]]; then
      log "skip depth gain law $base"
      continue
    fi
    run_logged "depth_gain_law_$task" $PY scripts/run_depth_and_spectral.py \
      --step 4 --config "config/${base}.yaml" \
      --models "${base}@2,${base}_w512_d3@3@512,${base}_w512_d4@4@512" \
      --device cuda
  done
}

# ------------------------------------------------------------- summary ------
stage_summary() {
  run_logged asym_sweep_summary $PY scripts/summarize_rot_mnist_asymmetry.py
}

main() {
  local stage=${1:-all}
  log "rot-MNIST battery: stage=$stage root=$ROOT"
  case "$stage" in
    data) stage_data ;;
    train) stage_train ;;
    analysis) stage_analysis ;;
    depth) stage_depth ;;
    summary) stage_summary ;;
    all) stage_data; stage_train; stage_analysis; stage_depth; stage_summary ;;
    *) echo "unknown stage: $stage (use data|train|analysis|depth|summary|all)"; exit 2 ;;
  esac
  if [[ -s $LOGDIR/failures.txt ]]; then
    log "BATTERY FINISHED WITH FAILURES:"
    sed 's/^/  - /' "$LOGDIR/failures.txt"
    exit 1
  fi
  log "battery stage '$stage' finished cleanly"
}

main "$@"
