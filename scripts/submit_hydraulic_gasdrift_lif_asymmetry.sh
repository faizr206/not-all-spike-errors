#!/usr/bin/env bash
# Full pipeline for the new real-world temporal datasets (UCI hydraulic
# condition monitoring + UCI gas sensor array drift, LIF MLP, depth 2/3/4):
# training + per-timestep spike-edit analysis, then the insertion/deletion
# asymmetry battery (five-op mechanism, threshold slack, depth gain law,
# code-structure probe), then the global cross-experiment aggregation.
#
# Usage: SUBMIT=0 bash scripts/submit_hydraulic_gasdrift_lif_asymmetry.sh   # print only
#        bash scripts/submit_hydraulic_gasdrift_lif_asymmetry.sh            # submit

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$ROOT_DIR"
mkdir -p logs

DRY_RUN="${SUBMIT:-1}"

submit() {
  if [[ "$DRY_RUN" == "0" ]]; then
    echo "[dry-run] sbatch $*"
  else
    sbatch "$@"
  fi
}

train_id="$(submit --parsable "$SCRIPT_DIR/run_hydraulic_gasdrift_train_spike_edit.sbatch")" || exit 1
train_id="${train_id%%;*}"

asym_id="$(submit --parsable --dependency="afterok:${train_id}" "$SCRIPT_DIR/run_hydraulic_gasdrift_asymmetry_analyses.sbatch")" || exit 1
asym_id="${asym_id%%;*}"

agg_id="$(submit --parsable \
  --job-name=hyd-gas-agg \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=4 \
  --mem=16G \
  --time=02:00:00 \
  --output=logs/hyd-gas-agg-%A.out \
  --dependency="afterok:${asym_id}" \
  --wrap="${PYTHON:-python} scripts/run_asymmetry_sweep.py --aggregate-only")" || exit 1
agg_id="${agg_id%%;*}"

echo "Submitted hydraulic/gasdrift train + spike-edit array:      ${train_id:-dry-run}"
echo "Submitted asymmetry analyses array (afterok:${train_id}):    ${asym_id:-dry-run}"
echo "Submitted global aggregation job (afterok:${asym_id}):       ${agg_id:-dry-run}"
