#!/usr/bin/env bash
#SBATCH --job-name=shd-geom-summary
#SBATCH --nodelist=ws-l4-013
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/shd-geom-summary-%j.out
#SBATCH --error=logs/shd-geom-summary-%j.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"
OUTPUT_DIR="results/geometric_perturbation_summary"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

echo "Building consolidated summary after all experiment arrays completed."
"$PYTHON_BIN" scripts/summarize_temporal_perturbation_sweep.py \
  --results-root results \
  --output-dir "$OUTPUT_DIR"
"$PYTHON_BIN" scripts/summarize_geometric_sweep.py \
  --results-root results \
  --output "$OUTPUT_DIR/clean_shuffle_summary.csv" \
  --plot "$OUTPUT_DIR/clean_shuffle_by_ratio.png" \
  --strict
echo "Summary written to $OUTPUT_DIR"
