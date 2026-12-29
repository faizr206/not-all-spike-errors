#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
analysis_id="$(sbatch --parsable "$SCRIPT_DIR/run_spike_edit_per_timestep_analysis.sbatch" "$@")"
analysis_id="${analysis_id%%;*}"
summary_id="$(sbatch --parsable --dependency="afterok:${analysis_id}" "$SCRIPT_DIR/summarize_spike_edit_per_timestep_analysis.sbatch")"
summary_id="${summary_id%%;*}"

echo "Submitted per-timestep spike-edit array on ws-l5-011: $analysis_id"
echo "Submitted dependent per-timestep summary on ws-l5-011: $summary_id"
