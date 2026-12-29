import torch
from torch import nn

from src.models import _maybe_perturb_spikes
from src.perturbation import TemporalPerturbation, perturb_spikes


def _spikes() -> torch.Tensor:
    x = torch.zeros(8, 1, 2)
    x[[1, 3, 6], 0, 0] = 1
    x[[0, 4, 7], 0, 1] = 1
    return x


def test_full_and_window_shuffle_preserve_per_neuron_counts() -> None:
    x = _spikes()
    for spec in (
        TemporalPerturbation("full_shuffle"),
        TemporalPerturbation("window_shuffle", 4),
    ):
        torch.manual_seed(4)
        perturbed = perturb_spikes(x, spec)
        assert torch.equal(perturbed.sum(dim=0), x.sum(dim=0))


def test_global_shift_uses_zero_padding() -> None:
    x = _spikes()
    shifted = perturb_spikes(x, TemporalPerturbation("global_shift", 2))
    assert torch.equal(shifted[2:], x[:-2])
    assert torch.count_nonzero(shifted[:2]) == 0


def test_deletion_only_removes_spikes() -> None:
    x = _spikes()
    assert torch.count_nonzero(perturb_spikes(x, TemporalPerturbation("spike_deletion", 1.0))) == 0
    assert torch.equal(perturb_spikes(x, TemporalPerturbation("spike_deletion", 0.0)), x)


def test_insertion_and_deletion_use_matched_fixed_counts_per_sample() -> None:
    x = torch.cat((_spikes(), _spikes()), dim=1)
    deleted = perturb_spikes(x, TemporalPerturbation("spike_deletion", 0.5))
    inserted = perturb_spikes(x, TemporalPerturbation("spike_insertion", 0.5))
    original_counts = (x != 0).sum(dim=(0, 2))
    deleted_counts = (deleted != 0).sum(dim=(0, 2))
    inserted_counts = (inserted != 0).sum(dim=(0, 2))
    expected_edits = torch.floor(original_counts.float() * 0.5 + 0.5).long()

    assert torch.equal(original_counts - deleted_counts, expected_edits)
    assert torch.equal(inserted_counts - original_counts, expected_edits)


def test_insertion_only_fills_empty_bins() -> None:
    x = _spikes()
    inserted = perturb_spikes(x, TemporalPerturbation("spike_insertion", 1.0))
    assert torch.all(inserted[x != 0] == x[x != 0])
    assert inserted.sum() == 2 * x.sum()


def test_per_timestep_edits_use_local_matched_counts_and_keep_silent_steps_silent() -> None:
    x = torch.zeros(3, 2, 12)
    x[0, 0, :4] = 1
    x[0, 1, :2] = 1
    x[2, 0, :6] = 1
    x[2, 1, :4] = 1

    deleted = perturb_spikes(x, TemporalPerturbation("spike_deletion_per_timestep", 0.5))
    inserted = perturb_spikes(x, TemporalPerturbation("spike_insertion_per_timestep", 0.5))

    original_counts = x.sum(dim=2)
    expected = torch.floor(original_counts * 0.5 + 0.5)
    assert torch.equal((x - deleted).sum(dim=2), expected)
    assert torch.equal((inserted - x).sum(dim=2), expected)
    assert torch.count_nonzero(deleted[1]) == 0
    assert torch.count_nonzero(inserted[1]) == 0


def test_temporal_perturbation_normalizes_and_validates_target_layer() -> None:
    spec = TemporalPerturbation("spike-insertion-per-timestep", 0.2, layer="hidden0")
    assert spec.name == "spike_insertion_per_timestep"
    assert spec.layer == "hidden0"
    try:
        TemporalPerturbation("spike_deletion", 0.2, layer="  ")
    except ValueError as exc:
        assert "layer" in str(exc).lower()
    else:
        raise AssertionError("Expected an empty target layer to be rejected")


def test_targeted_perturbation_only_edits_the_named_layer() -> None:
    model = nn.Module()
    model.spike_perturbation = TemporalPerturbation(
        "spike_insertion_per_timestep", 1.0, layer="hidden0"
    )
    spikes = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    untouched = _maybe_perturb_spikes(model, "hidden1", spikes, {}, {}, False, {})
    edited = _maybe_perturb_spikes(model, "hidden0", spikes, {}, {}, False, {})
    assert torch.equal(untouched, spikes)
    assert edited.sum() == spikes.sum() + 1


def test_excluded_layer_is_not_perturbed() -> None:
    model = nn.Module()
    model.spike_perturbation = TemporalPerturbation(
        "spike_insertion_per_timestep", 1.0, exclude_layer="hidden1"
    )
    spikes = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    edited = _maybe_perturb_spikes(model, "hidden0", spikes, {}, {}, False, {})
    untouched = _maybe_perturb_spikes(model, "hidden1", spikes, {}, {}, False, {})
    assert edited.sum() == spikes.sum() + 1
    assert torch.equal(untouched, spikes)


def test_zero_jitter_is_identity() -> None:
    x = _spikes()
    assert torch.equal(perturb_spikes(x, TemporalPerturbation("uniform_jitter", 0)), x)
    assert torch.equal(perturb_spikes(x, TemporalPerturbation("gaussian_jitter", 0)), x)


def test_time_scaling_maps_timestamps_from_sequence_start() -> None:
    x = torch.zeros(6, 1, 1)
    x[[1, 2], 0, 0] = 1
    scaled = perturb_spikes(x, TemporalPerturbation("time_scaling", 2.0))
    expected = torch.zeros_like(x)
    expected[[2, 4], 0, 0] = 1
    assert torch.equal(scaled, expected)
