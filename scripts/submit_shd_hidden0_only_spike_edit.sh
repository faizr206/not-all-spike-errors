#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
analysis_id="$(sbatch --parsable "$SCRIPT_DIR/run_shd_hidden0_only_spike_edit.sbatch" "$@")"
analysis_id="${analysis_id%%;*}"
summary_id="$(sbatch --parsable --dependency="afterok:${analysis_id}" "$SCRIPT_DIR/summarize_shd_hidden0_only_spike_edit.sbatch")"
summary_id="${summary_id%%;*}"

echo "Submitted SHD hidden0-only spike-edit array on ws-l4-011: $analysis_id"
echo "Submitted dependent hidden0-only summary on ws-l4-011: $summary_id"
