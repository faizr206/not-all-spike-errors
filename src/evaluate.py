from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .perturbation import TemporalPerturbation


@dataclass
class EvalResult:
    loss: float
    accuracy: float
    per_class_accuracy: list[float]
    layer_rates: dict[str, float]
    layer_perturbed_rates: dict[str, float]
    layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    example_clean: torch.Tensor | None = None
    example_shuffled: torch.Tensor | None = None


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    shuffle: bool = False,
    capture_example: bool = False,
    num_classes: int = 10,
    temporal_loss: str = "mean",
    temporal_loss_geometric_ratio: float = 10.0,
    perturbation: TemporalPerturbation | None = None,
) -> EvalResult:
    model.eval()
    if hasattr(model, "set_perturbation"):
        if perturbation is None and shuffle:
            perturbation = TemporalPerturbation("full_shuffle")
        model.set_perturbation(perturbation)
    elif hasattr(model, "set_shuffle"):
        model.set_shuffle(shuffle)

    total_loss = 0.0
    total = 0
    correct = 0
    class_total = torch.zeros(num_classes, dtype=torch.long)
    class_correct = torch.zeros(num_classes, dtype=torch.long)
    rate_sums: dict[str, float] = {}
    perturbed_rate_sums: dict[str, float] = {}
    rate_weight = 0
    layer_examples = None
    example_clean = None
    example_shuffled = None

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        use_sequence = temporal_loss in {"all", "geometric"}
        outputs, stats = model(
            x,
            return_stats=True,
            capture_example=capture_example and example_clean is None,
            return_sequence=use_sequence,
        )
        if temporal_loss == "all":
            loss = sum(F.cross_entropy(outputs[t], y) for t in range(outputs.shape[0]))
            pred_logits = outputs.mean(dim=0)
        elif temporal_loss == "geometric":
            if temporal_loss_geometric_ratio <= 0.0:
                raise ValueError("temporal_loss_geometric_ratio must be greater than zero")
            losses = torch.stack([F.cross_entropy(outputs[t], y) for t in range(outputs.shape[0])])
            if outputs.shape[0] == 1:
                loss = losses[0]
            else:
                exponents = torch.linspace(
                    0.0, 1.0, outputs.shape[0], device=outputs.device, dtype=outputs.dtype
                )
                ratio = torch.as_tensor(
                    temporal_loss_geometric_ratio, device=outputs.device, dtype=outputs.dtype
                )
                weights = ratio.pow(exponents)
                loss = torch.sum((weights / weights.sum()) * losses)
            pred_logits = outputs.mean(dim=0)
        else:
            loss = criterion(outputs, y)
            pred_logits = outputs
        pred = pred_logits.argmax(dim=1)
        total_loss += loss.item() * y.numel()
        total += y.numel()
        correct += (pred == y).sum().item()
        for cls in range(num_classes):
            mask = y == cls
            class_total[cls] += mask.sum().cpu()
            class_correct[cls] += ((pred == y) & mask).sum().cpu()
        for name, value in stats.layer_rates.items():
            rate_sums[name] = rate_sums.get(name, 0.0) + float(value) * y.numel()
        for name, value in stats.layer_perturbed_rates.items():
            perturbed_rate_sums[name] = perturbed_rate_sums.get(name, 0.0) + float(value) * y.numel()
        rate_weight += y.numel()
        if stats.layer_examples is not None and layer_examples is None:
            layer_examples = stats.layer_examples
        if stats.example_clean is not None and example_clean is None:
            example_clean = stats.example_clean
            example_shuffled = stats.example_shuffled

    per_class = []
    for cls in range(num_classes):
        if class_total[cls].item() == 0:
            per_class.append(float("nan"))
        else:
            per_class.append(class_correct[cls].item() / class_total[cls].item())
    layer_rates = {name: value / max(rate_weight, 1) for name, value in rate_sums.items()}
    layer_perturbed_rates = {
        name: value / max(rate_weight, 1) for name, value in perturbed_rate_sums.items()
    }
    return EvalResult(
        loss=total_loss / max(total, 1),
        accuracy=correct / max(total, 1),
        per_class_accuracy=per_class,
        layer_rates=layer_rates,
        layer_perturbed_rates=layer_perturbed_rates,
        layer_examples=layer_examples,
        example_clean=example_clean,
        example_shuffled=example_shuffled,
    )
