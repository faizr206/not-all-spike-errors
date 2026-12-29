from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_spike_edit_analysis.py"
SPEC = importlib.util.spec_from_file_location("run_spike_edit_analysis", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
next_layer_spike_state_rows = MODULE.next_layer_spike_state_rows


def _run_examples(
    source_raw: torch.Tensor,
    source_edited: torch.Tensor,
    target_raw: torch.Tensor,
) -> dict:
    return {
        "layer_examples": {
            "hidden0": (source_raw, source_edited),
            "hidden1": (target_raw, target_raw),
        }
    }


def test_next_layer_diagnostic_counts_only_same_timestep_direct_response() -> None:
    clean_source = torch.tensor([[[1, 0]], [[0, 1]]])
    clean_target = torch.tensor([[[0, 1, 0]], [[1, 0, 0]]])
    clean = _run_examples(clean_source, clean_source, clean_target)

    deletion_source = torch.tensor([[[0, 0]], [[0, 1]]])
    deletion_target = torch.tensor([[[1, 1, 0]], [[0, 0, 0]]])
    insertion_source = torch.tensor([[[1, 1]], [[0, 1]]])
    insertion_target = torch.tensor([[[0, 0, 0]], [[0, 0, 0]]])
    targeted = {
        "deletion": {
            "hidden0": _run_examples(deletion_source, deletion_source, deletion_target),
        },
        "insertion": {
            "hidden0": _run_examples(insertion_source, insertion_source, insertion_target),
        },
    }

    rows = next_layer_spike_state_rows(clean, targeted, ["hidden0", "hidden1"])
    deletion, insertion = rows

    assert deletion["source_edits"] == 1
    assert deletion["edited_timesteps"] == 1
    assert deletion["immediate_state_changes"] == 1
    assert deletion["trajectory_state_changes"] == 2
    assert insertion["source_edits"] == 1
    assert insertion["immediate_state_changes"] == 1
    assert insertion["trajectory_state_changes"] == 2
