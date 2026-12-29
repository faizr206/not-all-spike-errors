#!/usr/bin/env bash
# After the DVS-Lip asymmetry analyses: rebuild the cross-experiment summary,
# refit the cosine-accuracy law, and rerun the derived law and the
# noise-covariance theory on the depth-2 LIF MLP pool with DVS-Lip added.
#
# The derived-law and noise-covariance outputs go to new *_dvslip folders so
# the pre-DVS-Lip results stay in place for comparison (copies of every folder
# this job overwrites are in results/backup_pre_dvslip/).
#SBATCH --job-name=dvslip-law
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --output=logs/dvslip-law-%j.out
#SBATCH --error=logs/dvslip-law-%j.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p logs

# Same pool as results/cosine_accuracy_law_derived/derive_meta.json, plus DVS-Lip.
MODELS="gasdrift_matched_lif_mlp@2@512,gasdrift_matched_lif_mlp_w512_d3@3@512,gasdrift_matched_lif_mlp_w512_d4@4@512"
for EXP in shd ssc dvsgesture har hydraulic_accum hydraulic_cooler hydraulic_leak hydraulic_stable dvslip; do
  MODELS+=",${EXP}_matched_lif_mlp@2@512@config/${EXP}_matched_lif_mlp.yaml"
done

echo "Node:    $(hostname)"
echo "Started: $(date)"

# The summary pool is the paper's (results/backup_pre_dvslip) plus DVS-Lip; the
# later odd/rev MNIST probes have spike-edit folders too and must stay out.
# SKIP_SUMMARY=1 skips the two CPU steps when they were already run by hand.
if [[ "${SKIP_SUMMARY:-0}" != "1" ]]; then
  ONLY="$("$PYTHON_BIN" -c 'import csv; print(",".join(sorted({r["experiment"] for r in csv.DictReader(open("results/backup_pre_dvslip/asymmetry_sweep_summary/all_experiments_scope_all.csv"))})))')"
  ONLY+=",dvslip_matched_lif,dvslip_matched_lif_mlp,dvslip_matched_lif_mlp_w512_d3,dvslip_matched_lif_mlp_w512_d4"

  echo "[$(date)] aggregate asymmetry sweep"
  "$PYTHON_BIN" scripts/run_asymmetry_sweep.py --aggregate-only --only "$ONLY"

  echo "[$(date)] fit cosine-accuracy law"
  "$PYTHON_BIN" scripts/fit_cosine_accuracy_law.py
fi

echo "[$(date)] derived cosine-accuracy law"
"$PYTHON_BIN" scripts/derive_cosine_accuracy_law.py \
  --config config/gasdrift_matched_lif_mlp.yaml \
  --models "$MODELS" \
  --output-dir results/cosine_accuracy_law_derived_dvslip \
  --device cuda

echo "[$(date)] noise-covariance theory"
"$PYTHON_BIN" scripts/analyze_noise_covariance.py \
  --config config/gasdrift_matched_lif_mlp.yaml \
  --models "$MODELS" \
  --output-dir results/noise_covariance_theory_dvslip \
  --device cuda

echo "Finished: $(date)"
