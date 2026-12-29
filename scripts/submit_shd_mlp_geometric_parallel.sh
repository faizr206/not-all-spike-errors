#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="$SCRIPT_DIR/run_shd_mlp_geometric.sbatch"
SUMMARY_SCRIPT="$SCRIPT_DIR/summarize_shd_mlp_geometric.sbatch"
TARGET="${1:-all}"
JOB_IDS=()

case "$TARGET" in
  all|l4|l5|gpu) ;;
  *)
    echo "Usage: $0 [all|l4|l5|gpu]" >&2
    exit 2
    ;;
esac

# Split the 60 tasks into three disjoint, interleaved shards. The %1 throttle
# gives each resource one active task, for three active experiments in total.
if [[ "$TARGET" == all || "$TARGET" == l4 ]]; then
  job_id="$(sbatch --parsable \
    --job-name=shd-geom-l4-013 \
    --nodelist=ws-l4-013 \
    --time=23:55:00 \
    --array=0-57:3%1 \
    "$JOB_SCRIPT")"
  job_id="${job_id%%;*}"
  JOB_IDS+=("$job_id")
  echo "Submitted L4 shard: $job_id"
fi

if [[ "$TARGET" == all || "$TARGET" == l5 ]]; then
  job_id="$(sbatch --parsable \
    --job-name=shd-geom-l5-011 \
    --nodelist=ws-l5-011 \
    --time=23:55:00 \
    --array=1-58:3%1 \
    "$JOB_SCRIPT")"
  job_id="${job_id%%;*}"
  JOB_IDS+=("$job_id")
  echo "Submitted L5 shard: $job_id"
fi

if [[ "$TARGET" == all || "$TARGET" == gpu ]]; then
  job_id="$(sbatch --parsable \
    --job-name=shd-geom-gpu \
    --partition=gpu \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=12 \
    --mem=24G \
    --gres=gpu:1 \
    --array=2-59:3%1 \
    "$JOB_SCRIPT")"
  job_id="${job_id%%;*}"
  JOB_IDS+=("$job_id")
  echo "Submitted GPU shard: $job_id"
fi

if [[ "$TARGET" == all ]]; then
  dependency="${JOB_IDS[0]}"
  for job_id in "${JOB_IDS[@]:1}"; do
    dependency+=":$job_id"
  done
  summary_id="$(sbatch --parsable --dependency="afterok:$dependency" "$SUMMARY_SCRIPT")"
  summary_id="${summary_id%%;*}"
  echo "Submitted automatic summary: $summary_id (afterok:$dependency)"
fi
