import torch
from torch import nn

from src.retiming_attack import (
    SpikeRetimingAttack,
    _project_global_budget,
    _project_offsets_strict,
)


class _TemporalToyModel(nn.Module):
    t_steps = 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] != self.t_steps:
            x = x.transpose(0, 1)
        weights = torch.arange(1, self.t_steps + 1, dtype=x.dtype, device=x.device)
        score = (x[..., 0] * weights[:, None]).sum(dim=0)
        return torch.stack((score, -score), dim=1)


def test_source_step_and_penalty_defaults() -> None:
    model = _TemporalToyModel()
    binf = SpikeRetimingAttack(model, "binf", 1)
    b1 = SpikeRetimingAttack(model, "b1", 3)
    b0 = SpikeRetimingAttack(model, "b0", 2)

    assert (binf.steps, b1.steps, b0.steps) == (20, 40, 40)
    assert binf.lambda_occupancy == 20.0
    assert b1.lambda_budget == 10.0
    assert b0.lambda_budget == 5.0


def test_l1_projection_preserves_reference_early_stop() -> None:
    x = torch.zeros(4, 1, 2)
    x[0, 0, :] = 1
    pi = torch.zeros(4, 1, 2, 4)
    pi[0, 0, 0, 3] = 1.0  # Highest score costs 3 with only budget 2.
    pi[0, 0, 1, 1] = 0.9  # A cheaper candidate exists but is not considered.

    adv, displacement = _project_global_budget(x, pi, "b1", 2)

    assert torch.equal(adv, x)
    assert torch.count_nonzero(displacement) == 0


def test_l0_projection_enforces_global_move_budget() -> None:
    x = torch.zeros(4, 1, 3)
    x[0, 0, :] = 1
    pi = torch.zeros(4, 1, 3, 4)
    pi[0, 0, :, 1:] = torch.tensor([0.7, 0.8, 0.9])

    adv, displacement = _project_global_budget(x, pi, "b0", 2)

    assert torch.count_nonzero(displacement) == 2
    assert adv.sum() == x.sum()


def test_binf_projection_conserves_spikes_and_respects_bound() -> None:
    x = torch.zeros(5, 1, 2)
    x[1, 0, 0] = 1
    x[3, 0, 0] = 1
    x[2, 0, 1] = 1
    pi = torch.rand(5, 1, 2, 5)

    adv, displacement = _project_offsets_strict(x, pi, 2)

    assert adv.sum() == x.sum()
    assert displacement.abs().max() <= 2
    assert torch.all((adv == 0) | (adv == 1))


def test_attack_accepts_batch_major_input() -> None:
    model = _TemporalToyModel()
    attack = SpikeRetimingAttack(model, "binf", 1, steps=1)
    x = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]])

    adv, displacement = attack(x, torch.tensor([0]))

    assert adv.shape == x.shape
    assert displacement.shape == (4, 1, 2)
    assert adv.sum() == x.sum()
    assert displacement.abs().max() <= 1
