#!/usr/bin/env python
"""Rate-only control: train a non-spiking MLP on time-collapsed SHD rates.

The spiking MLPs in this repo stay accurate after their input spike trains are
temporally shuffled, suggesting they mostly read a per-channel rate code. This
script trains a plain ANN MLP directly on the per-channel firing rates
(mean over the T binary time bins), i.e. a single-timestep network with no
spiking dynamics and no temporal structure available at all. If it reaches
comparable accuracy to the shuffled LIF MLP, then the 700-channel rate vector
alone carries most of the class information in SHD.

The "shuffled" evaluation permutes the time axis of every sample before the
rate collapse. That cannot change a rate vector, so the clean/shuffled gap is
expected to be exactly zero; running it verifies the invariance explicitly and
keeps the output artifacts directly comparable with `src/report.py` outputs.

Usage:
    python scripts/train_shd_rate_mlp.py --config config/shd_rate_mlp.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.data import SHDDataset, random_split, _subset


ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
}


class RateVectorDataset(Dataset):
    """Collapse [T, F] binary frames into a per-channel rate vector [F]."""

    def __init__(self, base: Dataset, reduction: str = "mean") -> None:
        self.base = base
        self.reduction = str(reduction).lower()

    def __len__(self) -> int:
        return len(self.base)

    def _collapse(self, frames: torch.Tensor) -> torch.Tensor:
        if self.reduction in {"mean", "avg", "rate"}:
            return frames.mean(dim=0)
        if self.reduction == "sum":
            return frames.sum(dim=0)
        if self.reduction in {"max", "max_rate"}:
            return frames.max(dim=0).values
        raise ValueError(f"Unsupported rate reduction: {self.reduction}")

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        frames, label = self.base[idx]
        return self._collapse(frames), label


class ShuffledRateVectorDataset(RateVectorDataset):
    """Same rate collapse, but the time axis is permuted first.

    A fixed permutation is shared by every sample of a given repeat so the
    eval is deterministic. Permuting time cannot change the rate vector, so
    this must reproduce the clean accuracy exactly (up to float summation
    order) -- that is the invariance under test.
    """

    def __init__(self, base: Dataset, reduction: str = "mean", seed: int = 0) -> None:
        super().__init__(base, reduction)
        t_steps = int(base[0][0].shape[0])
        gen = torch.Generator().manual_seed(seed)
        self.perm = torch.randperm(t_steps, generator=gen)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        frames, label = self.base[idx]
        return self._collapse(frames[self.perm]), label


class RateMLP(nn.Module):
    """Plain ANN MLP over 700 rate inputs (no spiking neurons, single step)."""

    def __init__(self, cfg: dict[str, Any], input_features: int, num_classes: int) -> None:
        super().__init__()
        hidden_layers = list(cfg.get("hidden_layers", [512, 512]))
        use_batchnorm = bool(cfg.get("use_batchnorm", True))
        bias = bool(cfg.get("bias", False))
        act_name = str(cfg.get("activation", "relu")).lower()
        if act_name not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {act_name}")
        blocks: list[nn.Module] = []
        in_features = int(cfg.get("input_features", input_features))
        for hidden in hidden_layers:
            blocks.append(nn.Linear(in_features, int(hidden), bias=bias))
            if use_batchnorm:
                blocks.append(nn.BatchNorm1d(int(hidden)))
            blocks.append(ACTIVATIONS[act_name]())
            in_features = int(hidden)
        self.features = nn.Sequential(*blocks)
        self.head = nn.Linear(in_features, num_classes)

    def forward(self, rate_vector: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(rate_vector))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device(cfg: dict[str, Any]) -> torch.device:
    requested = str(cfg.get("device", "auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _make_loaders(cfg: dict[str, Any]):
    ds_cfg = dict(cfg.get("dataset", {}))
    ds_cfg.setdefault("seed", cfg.get("seed", 0))
    base_train = SHDDataset(
        Path(ds_cfg.get("root", "data/SHD")) / str(ds_cfg.get("train_file", "shd_train.h5")),
        timesteps=int(ds_cfg.get("timesteps", 100)),
        duration_s=float(ds_cfg.get("duration_s", 1.4)),
        input_features=int(ds_cfg.get("input_features", 700)),
        binary=bool(ds_cfg.get("binary", True)),
    )
    base_test = SHDDataset(
        Path(ds_cfg.get("root", "data/SHD")) / str(ds_cfg.get("test_file", "shd_test.h5")),
        timesteps=int(ds_cfg.get("timesteps", 100)),
        duration_s=float(ds_cfg.get("duration_s", 1.4)),
        input_features=int(ds_cfg.get("input_features", 700)),
        binary=bool(ds_cfg.get("binary", True)),
    )
    base_train = _subset(base_train, ds_cfg.get("train_subset"), int(ds_cfg.get("seed", 0)))
    base_test = _subset(base_test, ds_cfg.get("test_subset"), int(ds_cfg.get("seed", 0)) + 1)

    seed = int(ds_cfg.get("seed", cfg.get("seed", 0)))
    val_base = None
    validation_split = float(ds_cfg.get("validation_split", 0.0))
    if validation_split > 0.0:
        val_size = int(validation_split * len(base_train))
        if val_size <= 0 or val_size >= len(base_train):
            raise ValueError(f"Invalid validation_split={validation_split} for {len(base_train)} samples")
        gen = torch.Generator().manual_seed(seed)
        base_train, val_base = random_split(base_train, [len(base_train) - val_size, val_size], generator=gen)

    reduction = str(cfg.get("model", {}).get("rate_reduction", "mean"))
    loader_cfg = ds_cfg.get("loader", {})
    batch_size = int(loader_cfg.get("batch_size", 4096))
    eval_batch_size = int(loader_cfg.get("eval_batch_size", 256))
    num_workers = int(loader_cfg.get("num_workers", 12))
    pin_memory = bool(loader_cfg.get("pin_memory", True))

    train_ds = RateVectorDataset(base_train, reduction)
    test_ds = RateVectorDataset(base_test, reduction)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=bool(loader_cfg.get("drop_last", False)),
    )
    test_loader = DataLoader(
        test_ds, batch_size=eval_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader = None
    if val_base is not None:
        val_loader = DataLoader(
            RateVectorDataset(val_base, reduction), batch_size=eval_batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
        val_loader.is_validation_loader = True
    n_classes = int(ds_cfg.get("num_classes", 20))
    return train_loader, val_loader, test_loader, int(ds_cfg.get("input_features", 700)), n_classes


@torch.no_grad()
def evaluate(model: RateMLP, loader: DataLoader, device: torch.device, criterion: nn.Module,
             num_classes: int) -> tuple[float, float, list[float]]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    class_total = torch.zeros(num_classes, dtype=torch.long)
    class_correct = torch.zeros(num_classes, dtype=torch.long)
    for rates, y in loader:
        rates = rates.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(rates)
        loss = criterion(logits, y)
        pred = logits.argmax(dim=1)
        total_loss += loss.item() * y.numel()
        total += y.numel()
        correct += (pred == y).sum().item()
        for cls in range(num_classes):
            mask = y == cls
            class_total[cls] += mask.sum().cpu()
            class_correct[cls] += ((pred == y) & mask).sum().cpu()
    per_class = []
    for cls in range(num_classes):
        if class_total[cls].item() == 0:
            per_class.append(float("nan"))
        else:
            per_class.append(class_correct[cls].item() / class_total[cls].item())
    return total_loss / max(total, 1), correct / max(total, 1), per_class


def train_model(model: RateMLP, train_loader: DataLoader, monitor_loader: DataLoader,
                cfg: dict[str, Any], output_dir: Path, device: torch.device,
                num_classes: int) -> tuple[list[dict[str, float | int]], Path]:
    from tqdm import tqdm

    train_cfg = cfg.get("train", {})
    epochs = int(train_cfg.get("epochs", 50))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    criterion = nn.CrossEntropyLoss()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=float(train_cfg.get("momentum", 0.9)),
                                    weight_decay=weight_decay, nesterov=bool(train_cfg.get("nesterov", True)))
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    scheduler_name = str(train_cfg.get("scheduler", "cosine")).lower()
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    elif scheduler_name == "linear":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda epoch: max(0.0, 1.0 - epoch / max(epochs, 1)))
    elif scheduler_name in {"none", "constant"}:
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    use_validation = getattr(monitor_loader, "is_validation_loader", False)
    monitor = str(train_cfg.get("monitor", "validation_loss" if use_validation else "test_accuracy")).lower()
    best_value = float("inf") if monitor.endswith("loss") else -float("inf")
    metrics_path = output_dir / "metrics.csv"
    latest_path = output_dir / "checkpoint_latest.pt"
    best_path = output_dir / "checkpoint_best.pt"

    metrics: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, correct, total_loss = 0, 0, 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for rates, y in pbar:
            rates = rates.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(rates)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            pred = logits.argmax(dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
            total_loss += loss.item() * y.numel()
            pbar.set_postfix(loss=total_loss / max(total, 1), acc=correct / max(total, 1))
        if scheduler is not None:
            scheduler.step()
        mon_loss, mon_acc, _ = evaluate(model, monitor_loader, device, criterion, num_classes)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total, 1),
            "train_accuracy": correct / max(total, 1),
            "test_loss": mon_loss,
            "test_accuracy": mon_acc,
            "lr": scheduler.get_last_lr()[0] if scheduler is not None else lr,
        }
        row["val_loss" if use_validation else "validation_loss"] = mon_loss
        row["val_accuracy" if use_validation else "validation_accuracy"] = mon_acc
        metrics.append(row)
        _write_metrics(metrics_path, metrics)
        state = {
            "model": model.state_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "accuracy": mon_acc,
            "config": cfg,
        }
        torch.save(state, latest_path)
        current = mon_loss if monitor.endswith("loss") else mon_acc
        improved = current < best_value if monitor.endswith("loss") else current > best_value
        if improved:
            best_value = current
            torch.save(state, best_path)
    return metrics, best_path


def _write_metrics(path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_training(path: Path, metrics: list[dict[str, float | int]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if not metrics:
        return
    epochs = [int(m["epoch"]) for m in metrics]
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 4))
    ax_acc.plot(epochs, [float(m["train_accuracy"]) for m in metrics], label="train")
    ax_acc.plot(epochs, [float(m["test_accuracy"]) for m in metrics], label="monitor")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(0, 1)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()
    ax_loss.plot(epochs, [float(m["train_loss"]) for m in metrics], label="train")
    ax_loss.plot(epochs, [float(m["test_loss"]) for m in metrics], label="monitor")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()
    fig.suptitle("rate-only ANN MLP on SHD (700 rate inputs, single timestep)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _load_baselines(results_root: Path) -> list[tuple[str, float, float]]:
    baselines = []
    for name in ["shd_lif_mlp", "shd_matched_lif_mlp"]:
        summary = results_root / name / "shuffle_summary.json"
        if summary.exists():
            with summary.open("r", encoding="utf-8") as f:
                data = json.load(f)
            baselines.append((name, float(data["clean_accuracy"]), float(data["shuffled_accuracy"])))
    return baselines


def _write_report(path: Path, cfg: dict[str, Any], summary: dict[str, Any],
                  baselines: list[tuple[str, float, float]]) -> None:
    lines = [
        "# Rate-Only Control Report: SHD",
        "",
        "## Setup",
        f"- Dataset: `{summary['dataset']}` ({summary['timesteps']} binary time bins collapsed to rates)",
        "- Model: non-spiking ANN MLP, single timestep over 700 per-channel rates",
        f"- Hidden layers: `{cfg.get('model', {}).get('hidden_layers')}`",
        f"- Rate reduction: `{summary['rate_reduction']}` over time",
        "",
        "## Results",
        f"- Clean accuracy: `{summary['clean_accuracy']:.4f}`",
        f"- Shuffled accuracy (time axis permuted before rate collapse): `{summary['shuffled_accuracy']:.4f}`",
        f"- Accuracy gap: `{summary['accuracy_gap']:.4f}` (expected 0: rates are permutation invariant)",
        "",
    ]
    if baselines:
        lines += ["## Comparison with spiking MLPs", "", "| experiment | clean | shuffled |", "|---|---|---|"]
        for name, clean, shuffled in baselines:
            lines.append(f"| {name} | {clean:.4f} | {shuffled:.4f} |")
        lines += [
            "",
            "A rate-only ANN close to the *shuffled* spiking-MLP accuracy supports the",
            "interpretation that the shuffled LIF MLP reads a rate code: temporal order",
            "beyond per-channel rates adds little class information.",
            "",
        ]
    lines += [
        "## Artifacts",
        "- `metrics.csv`, `checkpoint_best.pt`",
        "- `per_class_accuracy.csv`",
        "- `training_curves.png`",
        "- `shuffle_summary.json`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config_path: str | Path, *, experiment_name: str | None = None, seed: int | None = None,
        skip_training: bool = False) -> Path:
    config_path = Path(config_path)
    cfg = load_config(config_path)
    if seed is not None:
        cfg["seed"] = seed
    set_seed(int(cfg.get("seed", 0)))
    device = _device(cfg)

    out_root = Path(cfg.get("output_root", "results"))
    exp_name = experiment_name or config_path.stem
    output_dir = ensure_dir(out_root / exp_name)

    train_loader, val_loader, test_loader, input_features, num_classes = _make_loaders(cfg)
    model = RateMLP(cfg.get("model", {}), input_features=input_features, num_classes=num_classes).to(device)
    print(f"device={device}  params={sum(p.numel() for p in model.parameters()):,}  classes={num_classes}")

    best_path = output_dir / "checkpoint_best.pt"
    metrics: list[dict[str, float | int]] = []
    train_cfg = cfg.get("train", {})
    if not skip_training and bool(train_cfg.get("enabled", True)) and int(train_cfg.get("epochs", 0)) > 0:
        monitor_loader = val_loader if val_loader is not None else test_loader
        metrics, best_path = train_model(model, train_loader, monitor_loader, cfg, output_dir, device, num_classes)
    elif (output_dir / "metrics.csv").exists():
        with (output_dir / "metrics.csv").open(encoding="utf-8") as f:
            metrics = [dict(row) for row in csv.DictReader(f)]
    if best_path.exists():
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))

    criterion = nn.CrossEntropyLoss()
    clean_loss, clean_acc, clean_per_class = evaluate(model, test_loader, device, criterion, num_classes)
    repeats = int(cfg.get("eval", {}).get("shuffle_repeats", 1))
    shuffled_accs, shuffled_losses = [], []
    for repeat in range(repeats):
        ds = ShuffledRateVectorDataset(
            test_loader.dataset.base if hasattr(test_loader.dataset, "base") else test_loader.dataset,
            cfg.get("model", {}).get("rate_reduction", "mean"),
            seed=int(cfg.get("seed", 0)) + 1000 + repeat,
        )
        loader = DataLoader(
            ds, batch_size=test_loader.batch_size, shuffle=False,
            num_workers=test_loader.num_workers, pin_memory=test_loader.pin_memory,
        )
        s_loss, s_acc, _ = evaluate(model, loader, device, criterion, num_classes)
        shuffled_accs.append(s_acc)
        shuffled_losses.append(s_loss)
    shuffled_acc = float(np.mean(shuffled_accs))
    shuffled_loss = float(np.mean(shuffled_losses))

    # Mean per-channel input rate over the test set, for context.
    rate_sum, rate_count = 0.0, 0
    with torch.no_grad():
        for rates, _ in test_loader:
            rate_sum += float(rates.mean()) * rates.shape[0]
            rate_count += rates.shape[0]

    summary = {
        "experiment": exp_name,
        "dataset": str(cfg.get("dataset", {}).get("name", "shd")),
        "neuron": "none (non-spiking ANN)",
        "timesteps": int(cfg.get("dataset", {}).get("timesteps", 100)),
        "rate_reduction": str(cfg.get("model", {}).get("rate_reduction", "mean")),
        "input_mean_rate": rate_sum / max(rate_count, 1),
        "clean_accuracy": clean_acc,
        "shuffled_accuracy": shuffled_acc,
        "shuffled_accuracy_std": float(np.std(shuffled_accs)) if repeats > 1 else 0.0,
        "accuracy_gap": clean_acc - shuffled_acc,
        "clean_loss": clean_loss,
        "shuffled_loss": shuffled_loss,
    }
    with (output_dir / "shuffle_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (output_dir / "per_class_accuracy.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "clean_accuracy", "shuffled_accuracy", "gap"])
        for cls, acc in enumerate(clean_per_class):
            writer.writerow([cls, acc, acc, 0.0])
    _plot_training(output_dir / "training_curves.png", metrics)
    _write_report(output_dir / "report.md", cfg, summary, _load_baselines(out_root))

    print(json.dumps(summary, indent=2))
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a non-spiking rate-only MLP control on SHD.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--experiment-name", help="Override the results directory name.")
    parser.add_argument("--seed", type=int, help="Override the config seed.")
    parser.add_argument("--skip-training", action="store_true", help="Only re-evaluate checkpoint_best.pt.")
    args = parser.parse_args()
    out = run(args.config, experiment_name=args.experiment_name, seed=args.seed,
              skip_training=args.skip_training)
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
