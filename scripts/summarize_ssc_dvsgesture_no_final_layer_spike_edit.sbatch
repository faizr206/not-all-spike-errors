#!/usr/bin/env bash
#SBATCH --job-name=no-final-summary
#SBATCH --nodelist=ws-l4-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/no-final-summary-%j.out
#SBATCH --error=logs/no-final-summary-%j.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p logs
"$PYTHON_BIN" scripts/summarize_spike_edit_analysis.py \
  --analysis-dir-name spike_edit_per_timestep_no_final_spiking_layer \
  --run-names ssc_matched_qif_mlp,ssc_matched_lif_mlp,ssc_matched_rf_mlp,ssc_matched_brf_mlp,dvsgesture_matched_qif,dvsgesture_matched_lif,dvsgesture_matched_rf,dvsgesture_matched_brf \
  --output-dir results/ssc_dvsgesture_no_final_layer_spike_edit_summary
