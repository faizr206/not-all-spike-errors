#!/usr/bin/env bash
# Paper-hardening batch:
#   1. depth-3/4 seed replicates (12 trainings + five-op battery)
#   2. five-op battery on the recurrent SHD LIF / BRF checkpoints (no training)
#   3. summary table (afterany, so partial results are still summarized)
#
# Usage: SUBMIT=0 bash scripts/submit_hardening.sh   # print only (dry run)
#        bash scripts/submit_hardening.sh            # submit
#        bash scripts/submit_hardening.sh rsnn       # only the recurrent battery
#        bash scripts/submit_hardening.sh seeds      # only the seed replicates

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$ROOT_DIR"
mkdir -p logs

DRY_RUN="${SUBMIT:-1}"
WHAT="${1:-all}"

submit() {
  if [[ "$DRY_RUN" == "0" ]]; then
    echo "[dry-run] sbatch $*" >&2
    echo "dry"
  else
    sbatch "$@"
  fi
}

deps=()
if [[ "$WHAT" == "all" || "$WHAT" == "seeds" ]]; then
  seed_id="$(submit --parsable "$SCRIPT_DIR/run_hardening_seed_train.sbatch")"
  seed_id="${seed_id%%;*}"
  deps+=("$seed_id")
  echo "Submitted depth seed replicates array:   $seed_id"
fi
if [[ "$WHAT" == "all" || "$WHAT" == "rsnn" ]]; then
  rsnn_id="$(submit --parsable "$SCRIPT_DIR/run_hardening_recurrent_battery.sbatch")"
  rsnn_id="${rsnn_id%%;*}"
  deps+=("$rsnn_id")
  echo "Submitted recurrent battery array:       $rsnn_id"
fi

dep_str="$(IFS=:; echo "${deps[*]}")"
sum_id="$(submit --parsable \
  --job-name=harden-sum \
  --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --output=logs/harden-sum-%A.out \
  --dependency="afterany:${dep_str}" \
  --wrap="${PYTHON:-python} scripts/summarize_hardening.py")"
echo "Submitted summary job (afterany:${dep_str}): ${sum_id%%;*}"
echo "Results -> results/hardening_summary/REPORT.md"
