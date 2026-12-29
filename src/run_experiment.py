from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import ensure_dir, load_config
from .data import make_loaders
from .evaluate import EvalResult, evaluate
from .models import build_model
from .report import append_voltage_activity_list, write_outputs
from .train import train_model
from .voltage_activity import generate_voltage_shuffle_activity_plots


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


def _avg_eval(results: list[EvalResult]) -> EvalResult:
    if len(results) == 1:
        return results[0]
    keys = sorted(set().union(*(r.layer_rates.keys() for r in results)))
    rates = {k: float(np.mean([r.layer_rates.get(k, 0.0) for r in results])) for k in keys}
    perturbed_keys = sorted(set().union(*(r.layer_perturbed_rates.keys() for r in results)))
    perturbed_rates = {
        k: float(np.mean([r.layer_perturbed_rates.get(k, 0.0) for r in results]))
        for k in perturbed_keys
    }
    per_class = [
        float(np.nanmean([r.per_class_accuracy[i] for r in results]))
        for i in range(len(results[0].per_class_accuracy))
    ]
    return EvalResult(
        loss=float(np.mean([r.loss for r in results])),
        accuracy=float(np.mean([r.accuracy for r in results])),
        per_class_accuracy=per_class,
        layer_rates=rates,
        layer_perturbed_rates=perturbed_rates,
        layer_examples=results[0].layer_examples,
        example_clean=results[0].example_clean,
        example_shuffled=results[0].example_shuffled,
    )


def run(
    config_path: str | Path,
    *,
    experiment_name: str | None = None,
    temporal_loss_geometric_ratio: float | None = None,
    seed: int | None = None,
    hidden_width: int | None = None,
    hidden_depth: int | None = None,
    skip_training: bool = False,
) -> Path:
    config_path = Path(config_path)
    cfg = load_config(config_path)
    if seed is not None:
        cfg["seed"] = seed
    if (hidden_width is None) != (hidden_depth is None):
        raise ValueError("hidden_width and hidden_depth must be provided together")
    if hidden_width is not None and hidden_depth is not None:
        if hidden_width < 1 or hidden_depth < 1:
            raise ValueError("hidden_width and hidden_depth must be positive")
        model_overrides = cfg.setdefault("model", {})
        if not isinstance(model_overrides, dict):
            raise ValueError("Config field 'model' must be a mapping when provided")
        model_overrides["hidden_layers"] = [hidden_width] * hidden_depth
    if temporal_loss_geometric_ratio is not None:
        if temporal_loss_geometric_ratio <= 0.0:
            raise ValueError("temporal_loss_geometric_ratio must be greater than zero")
        train_overrides = cfg.setdefault("train", {})
        if not isinstance(train_overrides, dict):
            raise ValueError("Config field 'train' must be a mapping when provided")
        train_overrides["temporal_loss_geometric_ratio"] = temporal_loss_geometric_ratio
    if skip_training:
        train_overrides = cfg.setdefault("train", {})
        if not isinstance(train_overrides, dict):
            raise ValueError("Config field 'train' must be a mapping when provided")
        train_overrides["enabled"] = False
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    out_root = Path(cfg.get("output_root", "results"))
    exp_name = experiment_name or config_path.stem
    experiment_cfg = cfg.setdefault("experiment", {})
    if not isinstance(experiment_cfg, dict):
        raise ValueError("Config field 'experiment' must be a mapping when provided")
    experiment_cfg["name"] = exp_name
    output_dir = ensure_dir(out_root / exp_name)
    device = _device(cfg)

    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), input_channels=loaders.input_channels, num_classes=loaders.num_classes).to(device)
    train_cfg = cfg.setdefault("train", {})
    if not isinstance(train_cfg, dict):
        raise ValueError("Config field 'train' must be a mapping when provided")
    checkpoint_path = output_dir / "checkpoint_best.pt"
    train_cfg["checkpoint"] = str(checkpoint_path)

    metrics: list[dict[str, float | int]] = []
    if bool(train_cfg.get("enabled", True)) and int(train_cfg.get("epochs", 0)) > 0:
        monitor_loader = loaders.val if loaders.val is not None else loaders.test
        metrics, checkpoint_path = train_model(
            model,
            loaders.train,
            monitor_loader,
            cfg,
            output_dir,
            device,
            num_classes=loaders.num_classes,
        )

    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))

    criterion = nn.CrossEntropyLoss()
    temporal_loss = str(train_cfg.get("temporal_loss", "mean")).lower()
    temporal_loss_geometric_ratio = float(train_cfg.get("temporal_loss_geometric_ratio", 10.0))
    clean = evaluate(
        model,
        loaders.test,
        device,
        criterion,
        shuffle=False,
        num_classes=loaders.num_classes,
        temporal_loss=temporal_loss,
        temporal_loss_geometric_ratio=temporal_loss_geometric_ratio,
    )
    repeats = int(cfg.get("eval", {}).get("shuffle_repeats", 1))
    shuffled_runs = []
    for repeat in range(repeats):
        set_seed(seed + 1000 + repeat)
        shuffled_runs.append(
            evaluate(
                model,
                loaders.test,
                device,
                criterion,
                shuffle=True,
                capture_example=repeat == 0,
                num_classes=loaders.num_classes,
                temporal_loss=temporal_loss,
                temporal_loss_geometric_ratio=temporal_loss_geometric_ratio,
            )
        )
    shuffled = _avg_eval(shuffled_runs)
    write_outputs(output_dir, cfg, metrics, clean, shuffled)
    voltage_files = generate_voltage_shuffle_activity_plots(
        output_dir,
        cfg,
        model,
        loaders.test,
        device,
        loaders.num_classes,
    )
    append_voltage_activity_list(output_dir / "report.md", voltage_files)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate spike-shuffle perturbation experiments.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--experiment-name",
        help="Override the result directory/experiment name (defaults to the config filename).",
    )
    parser.add_argument(
        "--temporal-loss-geometric-ratio",
        type=float,
        help="Override the geometric final-to-first timestep loss-weight ratio.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Override the random seed from the config.",
    )
    parser.add_argument(
        "--hidden-width",
        type=int,
        help="Override every MLP hidden-layer width (requires --hidden-depth).",
    )
    parser.add_argument(
        "--hidden-depth",
        type=int,
        help="Override the number of MLP hidden layers (requires --hidden-width).",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Load checkpoint_best.pt and only rebuild clean/shuffled evaluation artifacts.",
    )
    args = parser.parse_args()
    out = run(
        args.config,
        experiment_name=args.experiment_name,
        temporal_loss_geometric_ratio=args.temporal_loss_geometric_ratio,
        seed=args.seed,
        hidden_width=args.hidden_width,
        hidden_depth=args.hidden_depth,
        skip_training=args.skip_training,
    )
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
