from __future__ import annotations

import torch

from .perturbation import TemporalPerturbation, perturb_spikes


def shuffle_spike_order(spike_seq: torch.Tensor) -> torch.Tensor:
    """Shuffle each neuron's temporal spike order while preserving spike counts.

    Args:
        spike_seq: Tensor shaped [T, B, ...]. Values are typically binary spikes.

    Returns:
        A tensor with the same shape where every [B, neuron] spike train has
        been independently permuted along time.
    """

    return perturb_spikes(spike_seq, TemporalPerturbation("full_shuffle"))


def assert_rate_preserved(before: torch.Tensor, after: torch.Tensor, atol: float = 1e-6) -> None:
    before_rate = before.sum(dim=0)
    after_rate = after.sum(dim=0)
    if not torch.allclose(before_rate, after_rate, atol=atol):
        max_err = (before_rate - after_rate).abs().max().item()
        raise AssertionError(f"Spike shuffle changed per-neuron counts; max error={max_err}")
