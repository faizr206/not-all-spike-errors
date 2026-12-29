#!/usr/bin/env bash
# Render per-timestep spike-edit animations for every experiment that already
# has a spike_edit_per_timestep_analysis directory. Only the missing GIFs are
# rendered; existing ones are resumed, so this is safe to re-run.
#
# Usage:
#   bash scripts/render_spike_edit_animations_all.sh
#
# Environment overrides:
#   LEVELS=0.3,0.5   edit probabilities to render      (default 0.3,0.5)
#   DPI=80           GIF frame resolution              (default 80)
#   DURATION_MS=250  ms per frame (4 fps)              (default 250)
#   JOBS=5           experiments rendered in parallel  (default 5)
#   PYTHON=...       interpreter                       (default conda snn env)

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python}"
LEVELS="${LEVELS:-0.3,0.5}"
DPI="${DPI:-80}"
DURATION_MS="${DURATION_MS:-250}"
JOBS="${JOBS:-5}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_DIR="${LOG_DIR:-logs/spike_edit_animations}"
mkdir -p "$LOG_DIR"

render_one() {
  local analysis_dir="$1"
  local exp_name
  exp_name="$(basename "$(dirname "$analysis_dir")")"
  echo "[start] $exp_name"
  if OMP_NUM_THREADS=2 MPLBACKEND=Agg "$PYTHON" scripts/render_spike_edit_animation.py \
    --analysis-dir "$analysis_dir" \
    --levels "$LEVELS" \
    --duration-ms "$DURATION_MS" \
    --dpi "$DPI" \
    --num-workers "$NUM_WORKERS" \
    > "$LOG_DIR/$exp_name.log" 2>&1; then
    echo "[done]  $exp_name"
  else
    echo "[FAILED] $exp_name (see $LOG_DIR/$exp_name.log)"
  fi
}
export -f render_one
export PYTHON LEVELS DPI DURATION_MS NUM_WORKERS LOG_DIR

mapfile -t analysis_dirs < <(find results -mindepth 2 -maxdepth 2 -type d -name spike_edit_per_timestep_analysis | sort)
echo "Found ${#analysis_dirs[@]} spike-edit analyses; rendering levels $LEVELS at dpi $DPI with $JOBS parallel jobs."

printf '%s\n' "${analysis_dirs[@]}" | xargs -P "$JOBS" -I{} bash -c 'render_one "$@"' _ {}
echo "All finished. Logs: $LOG_DIR/"
