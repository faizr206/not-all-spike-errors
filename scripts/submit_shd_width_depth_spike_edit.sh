#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
job_id="$(sbatch --parsable "$SCRIPT_DIR/run_shd_width_depth_spike_edit.sbatch" "$@")"
job_id="${job_id%%;*}"
summary_id="$(sbatch --parsable --dependency="afterok:${job_id}" "$SCRIPT_DIR/summarize_shd_width_depth_spike_edit.sbatch")"
summary_id="${summary_id%%;*}"

echo "Submitted SHD width/depth per-timestep spike-edit array on ws-l5-012: $job_id"
echo "Submitted dependent width/depth summary on ws-l5-012: $summary_id"
