#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"

CONFIG="config/cifar10dvs_lif.yaml"
OUTPUT_DIR=""
CHECKPOINT=""
DEVICE="auto"
CUDA_DEVICES="${CUDA_DEVICES:-}"
JOBS=""
STEPS=""
MAX_ATTACKED=100
MAX_SHIFT=""
ATTACK_BATCH_SIZE=1
NUM_WORKERS=0
BUDGETS="binf:1,binf:2,binf:3,b1:2000,b1:4000,b1:8000,b0:1000,b0:2000,b0:4000"
RESTART=0
WRITE_SUMMARY=1
DRY_RUN=0
EXTRA_ARGS=()
RECORD_ACTIVITY=0
ACTIVITY_BASE=""

usage() {
  cat <<'USAGE'
Usage:
  scripts/run_retiming_grid.sh [options] [-- extra run_spike_retiming_attack.py args]

Runs a grid of spike-retiming attacks in parallel and resumes partial results
when the script is run again.

Options:
  --config PATH              Config YAML. Default: config/cifar10dvs_lif.yaml
  --output-dir DIR           Output directory. Default: results/<config_stem>
  --checkpoint PATH          Checkpoint path. Default: <output-dir>/checkpoint_best.pt
  --device DEVICE            Runner device argument. Default: auto
  --cuda-devices LIST        Comma-separated CUDA devices to rotate, e.g. 0,1,2
  --jobs N|all               Max concurrent attacks. Default: device count or 1
  --steps N                  PGD steps. Default: 20 for Binf, 40 for B1/B0
  --max-attacked N           Clean-correct samples to attack. Default: 100
  --max-shift N              Deprecated for L1/L0; those search all timesteps
  --attack-batch-size N      Attack DataLoader batch size. Default: 1
  --num-workers N            Attack DataLoader workers. Default: 0
  --budgets SPEC             Comma list like binf:1,b1:2000,b0:1000
  --restart                  Start over instead of resuming partial results
  --no-summary               Do not rebuild spike_retiming_summary.* at the end
  --dry-run                  Print planned commands without running them
  -h, --help                 Show this help

Examples:
  scripts/run_retiming_grid.sh --config config/cifar10dvs_lif.yaml --cuda-devices 0,1 --jobs 2
  scripts/run_retiming_grid.sh --budgets b1:2000,b1:4000,b1:8000,b0:1000,b0:2000,b0:4000 --jobs all
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --cuda-devices)
      CUDA_DEVICES="$2"
      shift 2
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    --steps)
      STEPS="$2"
      shift 2
      ;;
    --max-attacked)
      MAX_ATTACKED="$2"
      shift 2
      ;;
    --max-shift)
      MAX_SHIFT="$2"
      shift 2
      ;;
    --attack-batch-size)
      ATTACK_BATCH_SIZE="$2"
      shift 2
      ;;
    --num-workers)
      NUM_WORKERS="$2"
      shift 2
      ;;
    --budgets)
      BUDGETS="$2"
      shift 2
      ;;
    --restart)
      RESTART=1
      shift
      ;;
    --no-summary)
      WRITE_SUMMARY=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for ((extra_index=0; extra_index<${#EXTRA_ARGS[@]}; extra_index++)); do
  if [[ "${EXTRA_ARGS[$extra_index]}" == "--record-activity" ]]; then
    RECORD_ACTIVITY=1
  elif [[ "${EXTRA_ARGS[$extra_index]}" == "--activity-output-dir" ]]; then
    ACTIVITY_BASE="${EXTRA_ARGS[$((extra_index + 1))]:-}"
  fi
done

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi

config_base="$(basename "$CONFIG")"
config_stem="${config_base%.*}"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="results/$config_stem"
fi

if [[ ! -d "$OUTPUT_DIR" ]]; then
  echo "Output directory does not exist yet: $OUTPUT_DIR" >&2
  echo "Train/evaluate the config first, or pass --output-dir explicitly." >&2
  exit 2
fi

if [[ -z "$CHECKPOINT" ]]; then
  CHECKPOINT="$OUTPUT_DIR/checkpoint_best.pt"
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi

if [[ -z "$MAX_SHIFT" ]]; then
  if ! MAX_SHIFT="$("$PYTHON_BIN" -c 'import sys, yaml
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
timesteps = (cfg.get("model", {}) or {}).get("timesteps") or (cfg.get("dataset", {}) or {}).get("timesteps")
print(max(int(timesteps) - 1, 0) if timesteps is not None else 9)
' "$CONFIG")"; then
    echo "Could not infer --max-shift from $CONFIG; pass --max-shift explicitly." >&2
    exit 2
  fi
fi

IFS=',' read -r -a BUDGET_ITEMS <<< "$BUDGETS"
if [[ ${#BUDGET_ITEMS[@]} -eq 0 ]]; then
  echo "No budgets configured." >&2
  exit 2
fi

DEVICE_ITEMS=()
if [[ -n "$CUDA_DEVICES" && "$CUDA_DEVICES" != "none" ]]; then
  IFS=',' read -r -a DEVICE_ITEMS <<< "$CUDA_DEVICES"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a DEVICE_ITEMS <<< "$CUDA_VISIBLE_DEVICES"
fi

if [[ -z "$JOBS" ]]; then
  if [[ ${#DEVICE_ITEMS[@]} -gt 0 ]]; then
    JOBS="${#DEVICE_ITEMS[@]}"
  else
    JOBS=1
  fi
fi

if [[ "$JOBS" == "all" ]]; then
  JOBS="${#BUDGET_ITEMS[@]}"
fi
if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || [[ "$JOBS" -lt 1 ]]; then
  echo "--jobs must be a positive integer or 'all'." >&2
  exit 2
fi

LOG_DIR="$OUTPUT_DIR/retiming_logs"
mkdir -p "$LOG_DIR"

RUNNING=0
FAILURES=0

json_path_for() {
  local budget_type="$1"
  local budget_value="$2"
  local shift="$MAX_SHIFT"
  if [[ "$budget_type" == "binf" ]]; then
    shift="$budget_value"
  fi
  local steps="${STEPS:-40}"
  if [[ "$budget_type" == "binf" ]]; then
    steps="${STEPS:-20}"
  fi
  printf '%s/spike_retiming_attack_official_%s%s_D%s_steps%s_n%s.json' \
    "$OUTPUT_DIR" "$budget_type" "$budget_value" "$shift" "$steps" "$MAX_ATTACKED"
}

is_complete() {
  local json_path="$1"
  [[ -s "$json_path" ]] || return 1
  "$PYTHON_BIN" -c 'import json, sys
path, expected = sys.argv[1], int(sys.argv[2])
try:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if int(data.get("attacked", -1)) >= expected else 1)
' "$json_path" "$MAX_ATTACKED" || return 1
  if [[ "$RECORD_ACTIVITY" -eq 1 ]]; then
    local activity_root="${ACTIVITY_BASE:-$OUTPUT_DIR/retiming_activity}"
    local stem="$(basename "${json_path%.json}")"
    local metadata="$activity_root/$stem/metadata.json"
    [[ -s "$metadata" ]] || return 1
    "$PYTHON_BIN" -c 'import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
raise SystemExit(0 if data.get("complete") else 1)
' "$metadata"
  fi
}

wait_for_slot() {
  while [[ "$RUNNING" -ge "$JOBS" ]]; do
    if wait -n; then
      :
    else
      FAILURES=$((FAILURES + 1))
    fi
    RUNNING=$((RUNNING - 1))
  done
}

cleanup() {
  local live_pids
  live_pids="$(jobs -pr)"
  if [[ -n "$live_pids" ]]; then
    kill $live_pids 2>/dev/null || true
  fi
}
trap cleanup INT TERM

run_one() {
  local budget_type="$1"
  local budget_value="$2"
  local index="$3"
  local json_path
  local shift="$MAX_SHIFT"
  local log_path
  local steps="${STEPS:-40}"
  local cmd

  json_path="$(json_path_for "$budget_type" "$budget_value")"
  if [[ "$RESTART" -eq 0 ]] && is_complete "$json_path"; then
    echo "[skip] ${budget_type}:${budget_value} is complete: $json_path"
    return 0
  fi

  if [[ "$budget_type" == "binf" ]]; then
    shift="$budget_value"
    steps="${STEPS:-20}"
  fi
  log_path="$LOG_DIR/${budget_type}${budget_value}_D${shift}_steps${steps}_n${MAX_ATTACKED}.log"

  cmd=(
    "$PYTHON_BIN" scripts/run_spike_retiming_attack.py
    --config "$CONFIG"
    --checkpoint "$CHECKPOINT"
    --output-dir "$OUTPUT_DIR"
    --device "$DEVICE"
    --budget-type "$budget_type"
    --budget-value "$budget_value"
    --max-shift "$shift"
    --steps "$steps"
    --max-attacked "$MAX_ATTACKED"
    --attack-batch-size "$ATTACK_BATCH_SIZE"
    --num-workers "$NUM_WORKERS"
    --no-summary
  )
  if [[ "$RESTART" -eq 1 ]]; then
    cmd+=(--restart)
  fi
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    cmd+=("${EXTRA_ARGS[@]}")
  fi

  if [[ ${#DEVICE_ITEMS[@]} -gt 0 ]]; then
    local cuda_device="${DEVICE_ITEMS[$((index % ${#DEVICE_ITEMS[@]}))]}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf 'CUDA_VISIBLE_DEVICES=%q ' "$cuda_device"
      printf '%q ' "${cmd[@]}"
      printf '> %q 2>&1\n' "$log_path"
    else
      echo "[run] ${budget_type}:${budget_value} on CUDA_VISIBLE_DEVICES=$cuda_device -> $log_path"
      CUDA_VISIBLE_DEVICES="$cuda_device" "${cmd[@]}" >"$log_path" 2>&1
    fi
  else
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf '%q ' "${cmd[@]}"
      printf '> %q 2>&1\n' "$log_path"
    else
      echo "[run] ${budget_type}:${budget_value} -> $log_path"
      "${cmd[@]}" >"$log_path" 2>&1
    fi
  fi
}

echo "Config:      $CONFIG"
echo "Output dir:  $OUTPUT_DIR"
echo "Checkpoint:  $CHECKPOINT"
echo "Budgets:     $BUDGETS"
echo "Jobs:        $JOBS"
if [[ ${#DEVICE_ITEMS[@]} -gt 0 ]]; then
  echo "CUDA devices: ${DEVICE_ITEMS[*]}"
fi

for i in "${!BUDGET_ITEMS[@]}"; do
  item="${BUDGET_ITEMS[$i]}"
  if [[ "$item" != *:* ]]; then
    echo "Invalid budget item '$item'; expected type:value, e.g. b1:2000" >&2
    exit 2
  fi
  budget_type="${item%%:*}"
  budget_value="${item#*:}"
  case "$budget_type" in
    binf|b1|b0) ;;
    *)
      echo "Invalid budget type '$budget_type'; expected binf, b1, or b0" >&2
      exit 2
      ;;
  esac
  if ! [[ "$budget_value" =~ ^[0-9]+$ ]]; then
    echo "Invalid budget value '$budget_value' in '$item'" >&2
    exit 2
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    run_one "$budget_type" "$budget_value" "$i"
  else
    wait_for_slot
    run_one "$budget_type" "$budget_value" "$i" &
    RUNNING=$((RUNNING + 1))
  fi
done

if [[ "$DRY_RUN" -eq 0 ]]; then
  while [[ "$RUNNING" -gt 0 ]]; do
    if wait -n; then
      :
    else
      FAILURES=$((FAILURES + 1))
    fi
    RUNNING=$((RUNNING - 1))
  done
fi

if [[ "$FAILURES" -gt 0 ]]; then
  echo "$FAILURES retiming job(s) failed. Check logs in $LOG_DIR." >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 0 && "$WRITE_SUMMARY" -eq 1 ]]; then
  "$PYTHON_BIN" scripts/run_spike_retiming_attack.py \
    --config "$CONFIG" \
    --output-dir "$OUTPUT_DIR" \
    --summary-only
fi

echo "Done. Logs are in $LOG_DIR"
