from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.evaluate import evaluate
from src.models import build_model
from src.perturbation import PERTURBATION_NAMES, TemporalPerturbation


LEVELS: dict[str, tuple[float | int | None, ...]] = {
    "uniform_jitter": (1, 2, 4, 8),
    "gaussian_jitter": (1, 2, 4, 8),
    "spike_deletion": (0.05, 0.1, 0.2, 0.3),
    "spike_insertion": (0.05, 0.1, 0.2),
    "time_scaling": (0.8, 0.9, 1.1, 1.2),
    "global_shift": (-1, 1, -2, 2, -4, 4, -8, 8),
    "window_shuffle": (2, 4, 8, 16),
    "full_shuffle": (None,),
}
STOCHASTIC = {
    "uniform_jitter",
    "gaussian_jitter",
    "spike_deletion",
    "spike_insertion",
    "window_shuffle",
    "full_shuffle",
}
RESULT_SCHEMA_VERSION = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device(cfg: dict[str, Any], override: str | None) -> torch.device:
    requested = str(override or cfg.get("device", "auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"Requested {requested}, but CUDA is unavailable")
    return torch.device(requested)


def _selected_names(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(PERTURBATION_NAMES)
    names = [item.strip().lower().replace("-", "_") for item in value.split(",") if item.strip()]
    invalid = [name for name in names if name not in LEVELS]
    if invalid:
        raise ValueError(f"Unknown perturbations: {', '.join(invalid)}")
    return names


def _condition_key(name: str, value: float | int | None) -> str:
    if value is None:
        return name
    level = str(value).replace("-", "neg").replace(".", "p")
    return f"{name}_{level}"


def _condition_label(name: str, value: float | int | None) -> str:
    if name == "full_shuffle":
        return "entire sequence"
    if name == "uniform_jitter":
        return f"±{int(value)} bins"
    if name == "gaussian_jitter":
        return f"σ={int(value)} bins"
    if name in {"spike_deletion", "spike_insertion"}:
        return f"p={float(value):g}"
    if name == "time_scaling":
        return f"×{float(value):g}"
    if name == "global_shift":
        return f"{int(value):+d} bins"
    if name == "window_shuffle":
        return f"{int(value)} bins"
    return str(value)


def _run_condition(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    criterion: nn.Module,
    spec: TemporalPerturbation | None,
    repeats: int,
    seed: int,
    num_classes: int,
    temporal_loss: str,
    geometric_ratio: float,
) -> dict[str, Any]:
    accuracies: list[float] = []
    losses: list[float] = []
    rates_before: list[dict[str, float]] = []
    rates_after: list[dict[str, float]] = []
    for repeat in range(repeats):
        set_seed(seed + repeat)
        result = evaluate(
            model,
            loader,
            device,
            criterion,
            num_classes=num_classes,
            temporal_loss=temporal_loss,
            temporal_loss_geometric_ratio=geometric_ratio,
            perturbation=spec,
        )
        accuracies.append(result.accuracy)
        losses.append(result.loss)
        rates_before.append(result.layer_rates)
        rates_after.append(result.layer_perturbed_rates)
    layer_names = sorted(
        set().union(*(item.keys() for item in rates_before), *(item.keys() for item in rates_after))
    )
    layer_rates_before = {
        layer: float(np.mean([item.get(layer, 0.0) for item in rates_before])) for layer in layer_names
    }
    layer_rates_after = {
        layer: float(np.mean([item.get(layer, 0.0) for item in rates_after])) for layer in layer_names
    }
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "repeats": repeats,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "loss_mean": float(np.mean(losses)),
        "loss_std": float(np.std(losses)),
        "accuracies": accuracies,
        "losses": losses,
        "spike_rate_before_mean": float(np.mean(list(layer_rates_before.values()))),
        "spike_rate_after_mean": float(np.mean(list(layer_rates_after.values()))),
        "layer_rates_before_mean": layer_rates_before,
        "layer_rates_after_mean": layer_rates_after,
    }


def _is_current_result(result: dict[str, Any], expected_repeats: int) -> bool:
    return (
        int(result.get("schema_version", 0)) == RESULT_SCHEMA_VERSION
        and int(result.get("repeats", -1)) == expected_repeats
        and "layer_rates_before_mean" in result
        and "layer_rates_after_mean" in result
    )


def _write_outputs(output_dir: Path, metadata: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    csv_path = output_dir / "temporal_perturbations.csv"
    fields = [
        "experiment",
        "perturbation",
        "level",
        "label",
        "repeats",
        "accuracy_mean",
        "accuracy_std",
        "accuracy_gap",
        "loss_mean",
        "loss_std",
        "spike_rate_before_mean",
        "spike_rate_after_mean",
        "spike_rate_delta",
    ]
    layer_names = sorted(
        set().union(
            *(row.get("layer_rates_before_mean", {}).keys() for row in rows),
            *(row.get("layer_rates_after_mean", {}).keys() for row in rows),
        )
    )
    for layer in layer_names:
        fields.extend((f"{layer}_rate_before", f"{layer}_rate_after", f"{layer}_rate_delta"))
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {field: row.get(field) for field in fields}
            before = row.get("layer_rates_before_mean", {})
            after = row.get("layer_rates_after_mean", {})
            for layer in layer_names:
                before_value = float(before.get(layer, 0.0))
                after_value = float(after.get(layer, 0.0))
                record[f"{layer}_rate_before"] = before_value
                record[f"{layer}_rate_after"] = after_value
                record[f"{layer}_rate_delta"] = after_value - before_value
            writer.writerow(record)
    (output_dir / "temporal_perturbations.json").write_text(
        json.dumps({"metadata": metadata, "results": rows}, indent=2), encoding="utf-8"
    )
    _write_plot(output_dir / "temporal_perturbations.png", rows)
    lines = [
        f"# Temporal perturbation report: {metadata['experiment']}",
        "",
        f"Clean accuracy: `{metadata['clean_accuracy']:.4f}`",
        "",
        "| Perturbation | Level | Repeats | Accuracy | Std | Gap | Spike rate before | Spike rate after |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['perturbation']} | {row['label']} | {row['repeats']} | "
            f"{row['accuracy_mean']:.4f} | {row['accuracy_std']:.4f} | {row['accuracy_gap']:.4f} | "
            f"{row['spike_rate_before_mean']:.4f} | {row['spike_rate_after_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Perturbations are applied after every hidden spiking layer. Jitter clips at sequence boundaries; "
            "global shifts use zero padding; scaling is anchored at t=0 and cropped to the original window. "
            "Deletion and insertion each change exactly round(p × existing spike count) events per sample and layer.",
            "",
            "![perturbation sweep](temporal_perturbations.png)",
            "",
        ]
    )
    (output_dir / "temporal_perturbations.md").write_text("\n".join(lines), encoding="utf-8")


def _write_plot(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["perturbation"]), []).append(row)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
    for ax, name in zip(axes.flat, PERTURBATION_NAMES):
        values = groups.get(name, [])
        if not values:
            ax.set_visible(False)
            continue
        x = np.arange(len(values))
        ax.errorbar(
            x,
            [row["accuracy_mean"] for row in values],
            yerr=[row["accuracy_std"] for row in values],
            marker="o",
            capsize=3,
        )
        ax.set_xticks(x, [row["label"] for row in values], rotation=35, ha="right")
        ax.set_title(name.replace("_", " "))
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.25)
    fig.supylabel("test accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate temporal spike perturbations on a saved checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--repeats", type=int, default=10, help="Repeats for stochastic perturbations.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--perturbations", default="all", help="'all' or a comma-separated family list.")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    config_path = Path(args.config)
    cfg = load_config(config_path)
    experiment = args.experiment_name or config_path.stem
    run_dir = Path(cfg.get("output_root", "results")) / experiment
    checkpoint = Path(args.checkpoint) if args.checkpoint else run_dir / "checkpoint_best.pt"
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "temporal_perturbations"
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    output_dir.mkdir(parents=True, exist_ok=True)
    condition_dir = output_dir / "conditions"
    condition_dir.mkdir(exist_ok=True)

    device = _device(cfg, args.device)
    loader_cfg = cfg.setdefault("dataset", {}).setdefault("loader", {})
    if args.num_workers is not None:
        loader_cfg["num_workers"] = args.num_workers
    if args.eval_batch_size is not None:
        loader_cfg["eval_batch_size"] = args.eval_batch_size
    loader_cfg["pin_memory"] = device.type == "cuda"
    loaders = make_loaders(cfg)
    model = build_model(
        cfg.get("model", {}), input_channels=loaders.input_channels, num_classes=loaders.num_classes
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    criterion = nn.CrossEntropyLoss()
    checkpoint_cfg = state.get("config", {})
    if not isinstance(checkpoint_cfg, dict):
        checkpoint_cfg = {}
    train_cfg = checkpoint_cfg.get("train", cfg.get("train", {}))
    if not isinstance(train_cfg, dict):
        train_cfg = {}
    temporal_loss = str(train_cfg.get("temporal_loss", "mean")).lower()
    geometric_ratio = float(train_cfg.get("temporal_loss_geometric_ratio", 10.0))
    base_seed = int(checkpoint_cfg.get("seed", cfg.get("seed", 0))) + 20_000

    clean_path = condition_dir / "clean.json"
    clean_data: dict[str, Any] = {}
    if clean_path.exists() and not args.restart:
        clean_data = json.loads(clean_path.read_text(encoding="utf-8"))
    if args.restart or not _is_current_result(clean_data, 1):
        clean_data = _run_condition(
            model,
            loaders.test,
            device,
            criterion,
            None,
            1,
            base_seed,
            loaders.num_classes,
            temporal_loss,
            geometric_ratio,
        )
        clean_path.write_text(json.dumps(clean_data, indent=2), encoding="utf-8")
    clean_accuracy = float(clean_data["accuracy_mean"])
    print(f"clean accuracy: {clean_accuracy:.4f}")

    rows: list[dict[str, Any]] = []
    condition_index = 0
    for name in _selected_names(args.perturbations):
        for value in LEVELS[name]:
            condition_index += 1
            key = _condition_key(name, value)
            result_path = condition_dir / f"{key}.json"
            repeats = args.repeats if name in STOCHASTIC else 1
            result: dict[str, Any] = {}
            if result_path.exists() and not args.restart:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            if _is_current_result(result, repeats) and not args.restart:
                print(f"[resume] {name} {_condition_label(name, value)}")
            else:
                print(f"[run] {name} {_condition_label(name, value)} ({repeats} repeat(s))")
                result = _run_condition(
                    model,
                    loaders.test,
                    device,
                    criterion,
                    TemporalPerturbation(name, value),
                    repeats,
                    base_seed + condition_index * 100,
                    loaders.num_classes,
                    temporal_loss,
                    geometric_ratio,
                )
                result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            rows.append(
                {
                    "experiment": experiment,
                    "perturbation": name,
                    "level": value if value is not None else "all",
                    "label": _condition_label(name, value),
                    **result,
                    "accuracy_gap": clean_accuracy - float(result["accuracy_mean"]),
                    "spike_rate_delta": float(result["spike_rate_after_mean"])
                    - float(result["spike_rate_before_mean"]),
                }
            )

    metadata = {
        "experiment": experiment,
        "config": str(config_path),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "clean_accuracy": clean_accuracy,
        "stochastic_repeats": args.repeats,
        "seed": base_seed - 20_000,
        "temporal_loss": temporal_loss,
        "temporal_loss_geometric_ratio": geometric_ratio,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "spike_edit_budget": "round(p * existing_spike_count) per sample and hidden layer",
    }
    _write_outputs(output_dir, metadata, rows)
    print(f"wrote temporal perturbation results to {output_dir}")


if __name__ == "__main__":
    main()
