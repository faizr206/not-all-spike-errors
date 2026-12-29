from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluate import evaluate


def _balanced_class_weights(
    train_cfg: dict[str, Any], loader, num_classes: int, device: torch.device | None = None
) -> torch.Tensor | None:
    """Inverse-frequency class weights when ``train.class_weighting: balanced``.

    Imbalanced datasets (for example MIT-BIH: ~90% class N) let an unweighted
    model collapse to the majority class, which masks any perturbation effect
    in overall accuracy.  Weights follow sklearn's 'balanced' heuristic
    ``N / (num_classes * count_c)`` computed over the training split.

    ``balanced_sqrt`` softens that heuristic to ``sqrt(N / (num_classes *
    count_c))`` (the square-root inverse-frequency recipe), then rescales the
    present-class weights to mean 1 so the loss magnitude stays comparable
    across weighting recipes.  Full inverse-frequency over-weights rare
    classes on ~90/10 splits (weights ~10x); the sqrt version tops out near
    ~3x, trading majority-class accuracy for minority recall more gently.
    """
    mode = str(train_cfg.get("class_weighting", "none")).lower()
    if mode not in {"balanced", "inverse_frequency", "balanced_sqrt"}:
        return None
    counts = torch.zeros(num_classes, dtype=torch.long)
    dataset = loader.dataset
    for idx in range(len(dataset)):
        label = dataset[idx][1]
        if torch.is_tensor(label):
            label = int(label.item())
        counts[int(label)] += 1
    total = counts.sum()
    present = (counts > 0).sum().clamp_min(1)
    weights = torch.zeros(num_classes, dtype=torch.float32)
    mask = counts > 0
    weights[mask] = (total.to(torch.float32) / (present.to(torch.float32) * counts[mask].to(torch.float32)))
    if mode == "balanced_sqrt":
        weights[mask] = torch.sqrt(weights[mask])
        weights[mask] = weights[mask] / weights[mask].mean()
    if bool((counts == 0).any()):
        weights[~mask] = 0.0
    print(
        "class weights:",
        {c: round(float(w), 3) for c, w in enumerate(weights.tolist())},
        flush=True,
    )
    if device is not None:
        weights = weights.to(device)
    return weights


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    num_classes: int = 10,
) -> tuple[list[dict[str, float | int]], Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg.get("train", {})
    epochs = int(train_cfg.get("epochs", 100))
    lr = float(train_cfg.get("lr", 0.1))
    weight_decay = float(train_cfg.get("weight_decay", 5e-4))
    optimizer_name = str(train_cfg.get("optimizer", "sgd")).lower()
    temporal_loss = str(train_cfg.get("temporal_loss", "mean")).lower()
    temporal_loss_geometric_ratio = float(train_cfg.get("temporal_loss_geometric_ratio", 10.0))
    train_method = str(train_cfg.get("method", train_cfg.get("training_method", "bptt"))).lower()
    criterion = nn.CrossEntropyLoss(
        weight=_balanced_class_weights(train_cfg, train_loader, num_classes, device)
    )

    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(train_cfg.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=bool(train_cfg.get("nesterov", True)),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    scheduler_cfg = train_cfg.get("scheduler", "cosine")
    scheduler_name = str(scheduler_cfg.get("type", "cosine") if isinstance(scheduler_cfg, dict) else scheduler_cfg).lower()
    if scheduler_name == "linear":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: max(0.0, 1.0 - float(epoch) / float(max(epochs, 1))),
        )
    elif scheduler_name in {"cosine", "cosineannealing", "cosine_annealing"}:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    metrics: list[dict[str, float | int]] = []
    use_validation = getattr(test_loader, "is_validation_loader", False)
    monitor = str(train_cfg.get("monitor", "validation_loss" if use_validation else "test_accuracy")).lower()
    best_value = float("inf") if monitor.endswith("loss") else -float("inf")
    metrics_path = output_dir / "metrics.csv"
    checkpoint_path = output_dir / "checkpoint_latest.pt"
    configured_checkpoint = train_cfg.get("checkpoint")
    best_path = Path(configured_checkpoint) if isinstance(configured_checkpoint, str) else output_dir / "checkpoint_best.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        if hasattr(model, "set_shuffle"):
            model.set_shuffle(False)
        total = 0
        correct = 0
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if train_method in {"ratebp", "rate_bp", "rate-based", "rate_based"}:
                if not hasattr(model, "forward_ratebp"):
                    raise ValueError(f"Model {model.__class__.__name__} does not support rate-based backpropagation")
                outputs, _spike_outputs = model.forward_ratebp(x)
                loss = _ratebp_loss(outputs, y, criterion, getattr(model, "t_steps", 1))
                pred_outputs = outputs
            elif train_method in {"bptt", "surrogate", "surrogate_bptt"}:
                outputs = model(x, return_sequence=temporal_loss in {"all", "geometric"})
                loss = _classification_loss(
                    outputs,
                    y,
                    criterion,
                    temporal_loss,
                    geometric_ratio=temporal_loss_geometric_ratio,
                )
                pred_outputs = outputs
            else:
                raise ValueError(f"Unsupported training method: {train_method}")
            loss.backward()
            optimizer.step()
            pred = _prediction_logits(pred_outputs, temporal_loss).argmax(dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
            total_loss += loss.item() * y.numel()
            pbar.set_postfix(loss=total_loss / max(total, 1), acc=correct / max(total, 1))
        scheduler.step()
        test = evaluate(
            model,
            test_loader,
            device,
            criterion,
            shuffle=False,
            num_classes=num_classes,
            temporal_loss=temporal_loss,
            temporal_loss_geometric_ratio=temporal_loss_geometric_ratio,
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total, 1),
            "train_accuracy": correct / max(total, 1),
            "test_loss": test.loss,
            "test_accuracy": test.accuracy,
            "lr": scheduler.get_last_lr()[0],
        }
        row["val_loss" if use_validation else "validation_loss"] = test.loss
        row["val_accuracy" if use_validation else "validation_accuracy"] = test.accuracy
        metrics.append(row)
        _write_metrics(metrics_path, metrics)
        state = {
            "model": model.state_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "test_accuracy": test.accuracy,
            "val_loss": test.loss if use_validation else None,
            "config": cfg,
        }
        torch.save(state, checkpoint_path)
        current = test.loss if monitor.endswith("loss") else test.accuracy
        improved = current < best_value if monitor.endswith("loss") else current > best_value
        if improved:
            best_value = current
            torch.save(state, best_path)
    return metrics, best_path


def _classification_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    temporal_loss: str,
    geometric_ratio: float = 10.0,
) -> torch.Tensor:
    if temporal_loss == "all":
        return sum(F.cross_entropy(outputs[t], targets) for t in range(outputs.shape[0]))
    if temporal_loss == "geometric":
        if outputs.ndim != 3:
            raise ValueError("Geometric temporal loss requires logits shaped [T, B, C]")
        if geometric_ratio <= 0.0:
            raise ValueError("temporal_loss_geometric_ratio must be greater than zero")
        losses = torch.stack([F.cross_entropy(outputs[t], targets) for t in range(outputs.shape[0])])
        if outputs.shape[0] == 1:
            return losses[0]
        # Interpolate geometrically from weight 1 at t=0 to `geometric_ratio`
        # at t=T-1, then normalize so the overall loss scale stays stable.
        exponents = torch.linspace(0.0, 1.0, outputs.shape[0], device=outputs.device, dtype=outputs.dtype)
        ratio = torch.as_tensor(geometric_ratio, device=outputs.device, dtype=outputs.dtype)
        weights = ratio.pow(exponents)
        weights = weights / weights.sum()
        return torch.sum(weights * losses)
    if temporal_loss in {"mean", "final"}:
        return criterion(_prediction_logits(outputs, temporal_loss), targets)
    raise ValueError(f"Unsupported temporal_loss: {temporal_loss}")


def _ratebp_loss(outputs: torch.Tensor, targets: torch.Tensor, criterion: nn.Module, timesteps: int) -> torch.Tensor:
    loss = criterion(outputs, targets)
    scale = 1.0 / float(max(int(timesteps), 1))
    return loss.detach() + loss * scale - (loss * scale).detach()


def _prediction_logits(outputs: torch.Tensor, temporal_loss: str) -> torch.Tensor:
    if outputs.ndim == 3:
        if temporal_loss == "final":
            return outputs[-1]
        return outputs.mean(dim=0)
    return outputs


def _write_metrics(path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
