from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .evaluate import EvalResult


def write_outputs(
    output_dir: Path,
    cfg: dict[str, Any],
    metrics: list[dict[str, float | int]],
    clean: EvalResult,
    shuffled: EvalResult,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = cfg.get("experiment", {})
    dataset = cfg.get("dataset", {})
    model = cfg.get("model", {})
    summary = {
        "experiment": experiment.get("name", output_dir.name),
        "dataset": dataset.get("name"),
        "neuron": model.get("neuron", {}).get("type"),
        "clean_accuracy": clean.accuracy,
        "shuffled_accuracy": shuffled.accuracy,
        "accuracy_gap": clean.accuracy - shuffled.accuracy,
        "clean_loss": clean.loss,
        "shuffled_loss": shuffled.loss,
        "clean_layer_rates": clean.layer_rates,
        "shuffled_layer_rates": shuffled.layer_rates,
    }
    with (output_dir / "shuffle_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_summary_csv(output_dir / "shuffle_summary.csv", summary)
    _write_per_class_csv(output_dir / "per_class_accuracy.csv", clean, shuffled)
    _plot_training(output_dir / "training_curves.png", metrics)
    _plot_clean_vs_shuffle(output_dir / "clean_vs_shuffled_accuracy.png", clean, shuffled)
    _plot_per_class(output_dir / "per_class_accuracy.png", clean, shuffled)
    _plot_rates(output_dir / "layer_firing_rates.png", clean, shuffled)
    example_files = _plot_examples(output_dir, cfg, shuffled)
    _write_markdown(output_dir / "report.md", cfg, summary)
    _append_example_list(output_dir / "report.md", example_files)


def _write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    keys = ["experiment", "dataset", "neuron", "clean_accuracy", "shuffled_accuracy", "accuracy_gap", "clean_loss", "shuffled_loss"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerow({k: summary.get(k) for k in keys})


def _write_per_class_csv(path: Path, clean: EvalResult, shuffled: EvalResult) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "clean_accuracy", "shuffled_accuracy", "gap"])
        writer.writeheader()
        for idx, (c, s) in enumerate(zip(clean.per_class_accuracy, shuffled.per_class_accuracy)):
            writer.writerow({"class": idx, "clean_accuracy": c, "shuffled_accuracy": s, "gap": c - s})


def _plot_training(path: Path, metrics: list[dict[str, float | int]]) -> None:
    if not metrics:
        return
    epochs = [int(m["epoch"]) for m in metrics]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [float(m["train_accuracy"]) for m in metrics], label="train")
    plt.plot(epochs, [float(m["test_accuracy"]) for m in metrics], label="test")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_clean_vs_shuffle(path: Path, clean: EvalResult, shuffled: EvalResult) -> None:
    plt.figure(figsize=(5, 4))
    plt.bar(["clean", "shuffled"], [clean.accuracy, shuffled.accuracy], color=["#3a6ea5", "#c43b3b"])
    plt.ylabel("accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_per_class(path: Path, clean: EvalResult, shuffled: EvalResult) -> None:
    x = np.arange(len(clean.per_class_accuracy))
    width = 0.42
    plt.figure(figsize=(9, 4))
    plt.bar(x - width / 2, clean.per_class_accuracy, width, label="clean")
    plt.bar(x + width / 2, shuffled.per_class_accuracy, width, label="shuffled")
    plt.xlabel("class")
    plt.ylabel("accuracy")
    plt.ylim(0, 1)
    plt.xticks(x)
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_rates(path: Path, clean: EvalResult, shuffled: EvalResult) -> None:
    names = sorted(set(clean.layer_rates) | set(shuffled.layer_rates))
    if not names:
        return
    x = np.arange(len(names))
    width = 0.42
    plt.figure(figsize=(max(7, len(names) * 1.2), 4))
    plt.bar(x - width / 2, [clean.layer_rates.get(n, 0.0) for n in names], width, label="clean")
    plt.bar(x + width / 2, [shuffled.layer_rates.get(n, 0.0) for n in names], width, label="shuffled")
    plt.xticks(x, names, rotation=30, ha="right")
    plt.ylabel("mean firing rate")
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_examples(output_dir: Path, cfg: dict[str, Any], shuffled: EvalResult) -> list[str]:
    example_count = int(cfg.get("eval", {}).get("shuffle_examples", 1))
    max_layers = int(cfg.get("eval", {}).get("shuffle_example_layers", 3))
    example_files: list[str] = []
    examples = shuffled.layer_examples
    if not examples and shuffled.example_clean is not None and shuffled.example_shuffled is not None:
        examples = {"layer": (shuffled.example_clean, shuffled.example_shuffled)}
    if not examples:
        return example_files

    for layer_name, (clean, shuf) in list(examples.items())[:max_layers]:
        n_samples = min(example_count, clean.shape[1])
        for sample_idx in range(n_samples):
            filename = f"example_spike_shuffle_{layer_name}_sample{sample_idx:02d}.png"
            _plot_raster(output_dir / filename, clean, shuf, sample_idx=sample_idx, layer_name=layer_name)
            example_files.append(filename)
    if example_files:
        first_layer, (clean, shuf) = next(iter(examples.items()))
        _plot_raster(output_dir / "example_spike_shuffle.png", clean, shuf, sample_idx=0, layer_name=first_layer)
    return example_files


def _plot_raster(
    path: Path,
    clean: Any,
    shuffled: Any,
    max_neurons: int = 128,
    sample_idx: int = 0,
    layer_name: str = "layer",
) -> None:
    clean_np = clean[:, sample_idx].reshape(clean.shape[0], -1).numpy()
    shuf_np = shuffled[:, sample_idx].reshape(shuffled.shape[0], -1).numpy()
    active = np.where((clean_np.sum(axis=0) + shuf_np.sum(axis=0)) > 0)[0][:max_neurons]
    if active.size == 0:
        active = np.arange(min(max_neurons, clean_np.shape[1]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, arr, title in [(axes[0], clean_np, "clean"), (axes[1], shuf_np, "shuffled")]:
        tt, nn = np.where(arr[:, active] > 0)
        ax.scatter(tt, nn, s=5, color="#1f2933")
        ax.set_title(title)
        ax.set_xlabel("timestep")
    fig.suptitle(f"{layer_name}, sample {sample_idx}")
    axes[0].set_ylabel("active neuron index")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _write_markdown(path: Path, cfg: dict[str, Any], summary: dict[str, Any]) -> None:
    exp = summary["experiment"]
    lines = [
        f"# Spike Shuffle Report: {exp}",
        "",
        "## Setup",
        f"- Dataset: `{summary['dataset']}`",
        f"- Neuron: `{summary['neuron']}`",
        f"- Timesteps: `{cfg.get('model', {}).get('timesteps')}`",
        "",
        "## Results",
        f"- Clean accuracy: `{summary['clean_accuracy']:.4f}`",
        f"- Shuffled accuracy: `{summary['shuffled_accuracy']:.4f}`",
        f"- Accuracy gap: `{summary['accuracy_gap']:.4f}`",
        "",
        "## Artifacts",
        "- `shuffle_summary.csv` and `shuffle_summary.json`",
        "- `per_class_accuracy.csv`",
        "- `training_curves.png`",
        "- `clean_vs_shuffled_accuracy.png`",
        "- `per_class_accuracy.png`",
        "- `layer_firing_rates.png`",
        "- `example_spike_shuffle*.png` when at least one captured layer spikes",
        "- `voltage_shuffle_activity_*.png` when voltage activity plotting is enabled",
        "",
        "Interpretation: a small clean-to-shuffled gap indicates that temporal order carries little extra information beyond firing rate for the evaluated checkpoint.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _append_example_list(path: Path, example_files: list[str]) -> None:
    if not example_files:
        return
    lines = ["", "## Spike Shuffle Examples", ""]
    for filename in example_files:
        lines.append(f"- ![{filename}]({filename})")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def append_voltage_activity_list(path: Path, voltage_files: list[str]) -> None:
    if not voltage_files:
        return
    if path.exists():
        text = path.read_text(encoding="utf-8")
        marker = "\n## Voltage Shuffle Activity\n"
        if marker in text:
            text = text.split(marker, 1)[0].rstrip() + "\n"
            path.write_text(text, encoding="utf-8")
    lines = ["", "## Voltage Shuffle Activity", ""]
    for filename in voltage_files:
        lines.append(f"- ![{filename}]({filename})")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
