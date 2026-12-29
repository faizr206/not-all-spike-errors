#!/usr/bin/env bash
#SBATCH --job-name=spike-edit-step
#SBATCH --nodelist=ws-l5-011
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=23:55:00
#SBATCH --array=0-6%1
#SBATCH --output=logs/spike-edit-step-%A_%a.out
#SBATCH --error=logs/spike-edit-step-%A_%a.err

set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT_DIR"

export SPIKE_EDIT_OUTPUT_NAME=spike_edit_per_timestep_analysis
bash scripts/run_spike_edit_analysis.sbatch --edit-scope timestep "$@"
