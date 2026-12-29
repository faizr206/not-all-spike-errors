import pytest
import torch
from torch.nn import CrossEntropyLoss

from src.train import _classification_loss


def test_geometric_temporal_loss_weights_the_end_more_heavily() -> None:
    targets = torch.tensor([0])
    outputs = torch.tensor(
        [
            [[0.0, 0.0]],
            [[0.0, 0.0]],
            [[0.0, 0.0]],
            [[0.0, 3.0]],
        ]
    )

    geometric = _classification_loss(
        outputs, targets, CrossEntropyLoss(), "geometric", geometric_ratio=8.0
    )
    equal_weight = torch.stack(
        [torch.nn.functional.cross_entropy(step, targets) for step in outputs]
    ).mean()

    assert geometric > equal_weight


def test_geometric_temporal_loss_is_a_normalized_weighted_average() -> None:
    targets = torch.tensor([0, 1])
    outputs = torch.zeros(5, 2, 2)

    loss = _classification_loss(
        outputs, targets, CrossEntropyLoss(), "geometric", geometric_ratio=10.0
    )

    assert loss.item() == pytest.approx(torch.log(torch.tensor(2.0)).item())


def test_geometric_temporal_loss_rejects_nonpositive_ratio() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        _classification_loss(
            torch.zeros(2, 1, 2),
            torch.tensor([0]),
            CrossEntropyLoss(),
            "geometric",
            geometric_ratio=0.0,
        )
