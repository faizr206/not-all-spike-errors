from __future__ import annotations

from dataclasses import dataclass

import torch


PERTURBATION_NAMES = (
    "uniform_jitter",
    "gaussian_jitter",
    "spike_deletion",
    "spike_insertion",
    "spike_deletion_per_timestep",
    "spike_insertion_per_timestep",
    "time_scaling",
    "global_shift",
    "window_shuffle",
    "full_shuffle",
)


@dataclass(frozen=True)
class TemporalPerturbation:
    """A temporal perturbation applied to a [T, B, ...] spike tensor."""

    name: str
    value: float | int | None = None
    layer: str | None = None
    exclude_layer: str | None = None

    def __post_init__(self) -> None:
        normalized = self.name.strip().lower().replace("-", "_")
        if normalized not in PERTURBATION_NAMES:
            raise ValueError(f"Unknown perturbation {self.name!r}; choose from {PERTURBATION_NAMES}")
        object.__setattr__(self, "name", normalized)
        if self.layer is not None:
            normalized_layer = self.layer.strip()
            if not normalized_layer:
                raise ValueError("Perturbation layer must not be empty")
            object.__setattr__(self, "layer", normalized_layer)
        if self.exclude_layer is not None:
            normalized_excluded = self.exclude_layer.strip()
            if not normalized_excluded:
                raise ValueError("Excluded perturbation layer must not be empty")
            object.__setattr__(self, "exclude_layer", normalized_excluded)
        if self.layer is not None and self.exclude_layer is not None:
            raise ValueError("Use either a target layer or an excluded layer, not both")
        if normalized != "full_shuffle" and self.value is None:
            raise ValueError(f"{normalized} requires a value")


def perturb_spikes(spike_seq: torch.Tensor, spec: TemporalPerturbation) -> torch.Tensor:
    """Perturb temporal spike locations without modifying the input tensor.

    Jitter clips timestamps at the sequence boundaries. Time scaling is
    anchored at t=0 and drops events that move beyond the fixed observation
    window. Collisions are merged so binary hidden-layer spikes stay binary.
    Sequence-wide deletion and insertion alter exactly
    ``round(p * spike_count)`` locations per sample. Their per-timestep
    variants independently use ``round(p * spike_count_at_t)`` within every
    timestep, so silent timesteps remain silent under insertion.
    """

    if spike_seq.ndim < 3:
        raise ValueError(f"Expected [T, B, ...] spikes, got shape {tuple(spike_seq.shape)}")
    name = spec.name
    value = spec.value
    if name == "full_shuffle":
        return _shuffle_windows(spike_seq, spike_seq.shape[0])
    if name == "window_shuffle":
        window = int(value)  # type: ignore[arg-type]
        if window < 1:
            raise ValueError("window_shuffle size must be at least 1")
        return _shuffle_windows(spike_seq, window)
    if name == "spike_deletion":
        probability = _probability(value, name)
        return _fixed_count_spike_edit(spike_seq, probability, insert=False)
    if name == "spike_insertion":
        probability = _probability(value, name)
        return _fixed_count_spike_edit(spike_seq, probability, insert=True)
    if name == "spike_deletion_per_timestep":
        probability = _probability(value, name)
        return _fixed_count_spike_edit_per_timestep(spike_seq, probability, insert=False)
    if name == "spike_insertion_per_timestep":
        probability = _probability(value, name)
        return _fixed_count_spike_edit_per_timestep(spike_seq, probability, insert=True)
    if name == "uniform_jitter":
        radius = int(value)  # type: ignore[arg-type]
        if radius < 0:
            raise ValueError("uniform_jitter radius must be non-negative")
        offsets = torch.randint(
            -radius,
            radius + 1,
            spike_seq.shape,
            device=spike_seq.device,
        )
        return _remap_time(spike_seq, offsets=offsets, clip=True)
    if name == "gaussian_jitter":
        sigma = float(value)  # type: ignore[arg-type]
        if sigma < 0:
            raise ValueError("gaussian_jitter sigma must be non-negative")
        offsets = torch.randn(spike_seq.shape, device=spike_seq.device).mul_(sigma).round_().to(torch.long)
        return _remap_time(spike_seq, offsets=offsets, clip=True)
    if name == "global_shift":
        shift = int(value)  # type: ignore[arg-type]
        output = torch.zeros_like(spike_seq)
        if shift == 0:
            return spike_seq.clone()
        if 0 < shift < spike_seq.shape[0]:
            output[shift:] = spike_seq[:-shift]
        elif -spike_seq.shape[0] < shift < 0:
            output[:shift] = spike_seq[-shift:]
        return output
    if name == "time_scaling":
        scale = float(value)  # type: ignore[arg-type]
        if scale <= 0:
            raise ValueError("time_scaling factor must be greater than zero")
        source_times = torch.arange(spike_seq.shape[0], device=spike_seq.device)
        targets = (source_times.to(torch.float32) * scale).round().to(torch.long)
        return _remap_time(spike_seq, targets=targets, clip=False)
    raise AssertionError(f"Unhandled perturbation: {name}")


def _probability(value: float | int | None, name: str) -> float:
    probability = float(value)  # type: ignore[arg-type]
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} probability must be in [0, 1]")
    return probability


def _fixed_count_spike_edit(
    spike_seq: torch.Tensor,
    probability: float,
    *,
    insert: bool,
) -> torch.Tensor:
    """Insert/delete a fixed fraction of each sample's existing spike count."""

    t_steps, batch = spike_seq.shape[:2]
    sample_major = spike_seq.transpose(0, 1).reshape(batch, -1)
    occupied = sample_major != 0
    spike_counts = occupied.sum(dim=1)
    edit_counts = torch.floor(spike_counts.to(torch.float32) * probability + 0.5).to(torch.long)
    eligible = ~occupied if insert else occupied
    edit_counts = torch.minimum(edit_counts, eligible.sum(dim=1))
    max_edits = int(edit_counts.max().item())
    if max_edits == 0:
        return spike_seq.clone()

    # Top-k random scores select exactly the requested number of eligible bins
    # for every sample without constructing a Python-side index list per item.
    scores = torch.rand(sample_major.shape, device=sample_major.device)
    scores.masked_fill_(~eligible, -1.0)
    selected_columns = scores.topk(max_edits, dim=1).indices
    selected_mask = torch.arange(max_edits, device=sample_major.device).unsqueeze(0) < edit_counts.unsqueeze(1)
    selected_rows = torch.arange(batch, device=sample_major.device).unsqueeze(1).expand_as(selected_columns)
    output = sample_major.clone()
    if insert:
        output[selected_rows[selected_mask], selected_columns[selected_mask]] = 1
    else:
        output[selected_rows[selected_mask], selected_columns[selected_mask]] = 0
    return output.reshape(batch, t_steps, *spike_seq.shape[2:]).transpose(0, 1).contiguous()


def _fixed_count_spike_edit_per_timestep(
    spike_seq: torch.Tensor,
    probability: float,
    *,
    insert: bool,
) -> torch.Tensor:
    """Edit ``round(p * N_t)`` events within each sample and timestep."""

    t_steps, batch = spike_seq.shape[:2]
    time_sample = spike_seq.reshape(t_steps, batch, -1)
    occupied = time_sample != 0
    spike_counts = occupied.sum(dim=2)
    edit_counts = torch.floor(spike_counts.to(torch.float32) * probability + 0.5).to(torch.long)
    eligible = ~occupied if insert else occupied
    edit_counts = torch.minimum(edit_counts, eligible.sum(dim=2))
    max_edits = int(edit_counts.max().item())
    if max_edits == 0:
        return spike_seq.clone()

    scores = torch.rand(time_sample.shape, device=time_sample.device)
    scores.masked_fill_(~eligible, -1.0)
    selected_columns = scores.topk(max_edits, dim=2).indices
    selected_mask = (
        torch.arange(max_edits, device=time_sample.device).view(1, 1, -1)
        < edit_counts.unsqueeze(2)
    )
    selected_times = torch.arange(t_steps, device=time_sample.device).view(-1, 1, 1)
    selected_times = selected_times.expand_as(selected_columns)
    selected_samples = torch.arange(batch, device=time_sample.device).view(1, -1, 1)
    selected_samples = selected_samples.expand_as(selected_columns)
    output = time_sample.clone()
    output[
        selected_times[selected_mask],
        selected_samples[selected_mask],
        selected_columns[selected_mask],
    ] = 1 if insert else 0
    return output.reshape_as(spike_seq)


def _shuffle_windows(spike_seq: torch.Tensor, window: int) -> torch.Tensor:
    t_steps = spike_seq.shape[0]
    flat = spike_seq.reshape(t_steps, -1)
    shuffled = torch.empty_like(flat)
    for start in range(0, t_steps, window):
        stop = min(start + window, t_steps)
        block = flat[start:stop]
        order = torch.rand(block.shape, device=block.device).argsort(dim=0)
        shuffled[start:stop] = block.gather(0, order)
    return shuffled.reshape_as(spike_seq)


def _remap_time(
    spike_seq: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    clip: bool,
) -> torch.Tensor:
    t_steps = spike_seq.shape[0]
    flat = spike_seq.reshape(t_steps, -1)
    columns = torch.arange(flat.shape[1], device=flat.device).view(1, -1).expand_as(flat)
    source_times = torch.arange(t_steps, device=flat.device).view(-1, 1).expand_as(flat)
    if targets is not None:
        destination = targets.view(-1, 1).expand_as(flat)
    elif offsets is not None:
        destination = source_times + offsets.reshape_as(flat)
    else:
        raise ValueError("Either offsets or targets must be provided")
    if clip:
        destination = destination.clamp(0, t_steps - 1)
        valid = flat != 0
    else:
        valid = (flat != 0) & (destination >= 0) & (destination < t_steps)
    output = torch.zeros_like(flat)
    output[destination[valid], columns[valid]] = flat[valid]
    return output.reshape_as(spike_seq)
