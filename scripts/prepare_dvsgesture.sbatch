#!/usr/bin/env bash
#SBATCH --job-name=prepare-dvsg
#SBATCH --nodelist=ws-l5-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/prepare-dvsg-%j.out
#SBATCH --error=logs/prepare-dvsg-%j.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
DVS_SOURCE="data/DVSGesture/DVS  Gesture dataset"
DVS_CACHE="data/DVSGesture/spikingjelly_cache"
COMPLETE_MARKER="$DVS_CACHE/.frames_16_time_complete"
mkdir -p logs

if [[ -f "$COMPLETE_MARKER" ]]; then
  echo "DVS Gesture cache is already complete: $DVS_CACHE"
  exit 0
fi
if [[ -d "$DVS_CACHE/events_np" || -d "$DVS_CACHE/frames_number_16_split_by_time" ]]; then
  echo "Incomplete DVS Gesture cache found without $COMPLETE_MARKER" >&2
  echo "Inspect or remove only this cache directory before retrying: $DVS_CACHE" >&2
  exit 2
fi

mkdir -p "$DVS_CACHE/download"
for resource in DvsGesture.tar.gz gesture_mapping.csv LICENSE.txt README.txt; do
  if [[ ! -f "$DVS_SOURCE/$resource" ]]; then
    echo "Missing DVS Gesture resource: $DVS_SOURCE/$resource" >&2
    exit 2
  fi
  if [[ ! -e "$DVS_CACHE/download/$resource" ]]; then
    ln -s "$DVS_SOURCE/$resource" "$DVS_CACHE/download/$resource"
  fi
done

echo "Preparing DVS Gesture event and 16-frame caches at $DVS_CACHE"
"$PYTHON_BIN" -c 'import sys
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
root = sys.argv[1]
for train in (True, False):
    dataset = DVS128Gesture(root=root, train=train, data_type="frame", frames_number=16, split_by="time")
    print(f"train={train}: {len(dataset)} samples")' "$DVS_CACHE"
touch "$COMPLETE_MARKER"
echo "DVS Gesture preprocessing complete: $(date)"
