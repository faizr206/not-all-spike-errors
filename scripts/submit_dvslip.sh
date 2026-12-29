#!/usr/bin/env bash
# Full DVS-Lip pipeline: frame prep -> train + per-timestep spike edits
# (LIF MLP depth 2/3/4, LIF VGG) -> asymmetry battery -> summary/law refresh.
#
# Usage: SUBMIT=0 bash scripts/submit_dvslip.sh   # print only
#        bash scripts/submit_dvslip.sh            # submit

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$ROOT_DIR"
mkdir -p logs

DRY_RUN="${SUBMIT:-1}"

EXCLUDE=()
if [[ -n "${EXCLUDE_NODES:-}" ]]; then  # e.g. EXCLUDE_NODES=ws-l2-011 (a node with a busy GPU)
  EXCLUDE=(--exclude="$EXCLUDE_NODES")
fi

submit() {
  set -- "${EXCLUDE[@]}" "$@"
  if [[ "$DRY_RUN" == "0" ]]; then
    echo "[dry-run] sbatch $*" >&2
    echo "0"
  else
    sbatch --parsable "$@"
  fi
}

dep=()
if [[ ! -f data/DVS-Lip_frames/T30/.complete ]]; then
  prep_id="$(submit "$SCRIPT_DIR/prepare_dvslip.sbatch")"
  prep_id="${prep_id%%;*}"
  dep=(--dependency="afterok:${prep_id}")
  echo "Submitted DVS-Lip frame prep:                        $prep_id"
fi

# The MLP and VGG branches are separate jobs: the VGG spike-edit diagnostics
# (conv traces over 30 steps) need 32G, and the MLP analyses need only the MLPs.
mlp_id="$(submit "${dep[@]}" --array=0-2 "$SCRIPT_DIR/run_dvslip_train_spike_edit.sbatch")"
mlp_id="${mlp_id%%;*}"
vgg_id="$(submit "${dep[@]}" --array=3 --mem=32G "$SCRIPT_DIR/run_dvslip_train_spike_edit.sbatch")"
vgg_id="${vgg_id%%;*}"
asym_mlp_id="$(submit --dependency="afterok:${mlp_id}" --array=0 "$SCRIPT_DIR/run_dvslip_asymmetry_analyses.sbatch")"
asym_mlp_id="${asym_mlp_id%%;*}"
asym_vgg_id="$(submit --dependency="afterok:${vgg_id}" --array=1 --mem=32G "$SCRIPT_DIR/run_dvslip_asymmetry_analyses.sbatch")"
asym_vgg_id="${asym_vgg_id%%;*}"
law_id="$(submit --dependency="afterok:${asym_mlp_id}:${asym_vgg_id}" "$SCRIPT_DIR/run_dvslip_law_refresh.sbatch")"
law_id="${law_id%%;*}"

echo "Submitted MLP train + spike-edit array (d2/d3/d4):    $mlp_id"
echo "Submitted VGG train + spike-edit:                     $vgg_id"
echo "Submitted MLP asymmetry battery (afterok:$mlp_id):    $asym_mlp_id"
echo "Submitted VGG five-op (afterok:$vgg_id):              $asym_vgg_id"
echo "Submitted summary/law refresh:                        $law_id"
