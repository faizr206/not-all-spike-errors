#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
analysis_id="$(sbatch --parsable "$SCRIPT_DIR/run_ssc_dvsgesture_no_final_layer_spike_edit.sbatch" "$@")"
analysis_id="${analysis_id%%;*}"
summary_id="$(sbatch --parsable --dependency="afterok:${analysis_id}" "$SCRIPT_DIR/summarize_ssc_dvsgesture_no_final_layer_spike_edit.sbatch")"
summary_id="${summary_id%%;*}"

echo "Submitted SSC/DVS no-final-layer edit array on ws-l4-011: $analysis_id"
echo "Submitted dependent summary on ws-l4-011: $summary_id"
