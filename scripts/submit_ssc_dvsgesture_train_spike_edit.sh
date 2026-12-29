#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
prepare_id="$(sbatch --parsable "$SCRIPT_DIR/prepare_dvsgesture.sbatch")"
prepare_id="${prepare_id%%;*}"
analysis_id="$(sbatch --parsable --dependency="afterok:${prepare_id}" "$SCRIPT_DIR/run_ssc_dvsgesture_train_spike_edit.sbatch" "$@")"
analysis_id="${analysis_id%%;*}"
summary_id="$(sbatch --parsable --dependency="afterok:${analysis_id}" "$SCRIPT_DIR/summarize_ssc_dvsgesture_spike_edit.sbatch")"
summary_id="${summary_id%%;*}"

echo "Submitted DVS Gesture preprocessing on ws-l5-011: $prepare_id"
echo "Submitted SSC/DVS Gesture train+analysis array on ws-l5-011: $analysis_id (afterok:$prepare_id)"
echo "Submitted dependent combined summary on ws-l5-011: $summary_id"
