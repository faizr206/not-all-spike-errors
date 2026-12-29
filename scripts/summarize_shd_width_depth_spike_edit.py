from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
import yaml


NEURONS = ("qif", "lif", "rf", "brf")
OPERATIONS = ("spike_deletion", "spike_insertion")
RUN_PATTERN = re.compile(
    r"^shd_matched_(qif|lif|rf|brf)_mlp_w(?P<width>\d+)_d(?P<depth>\d+)$"
)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def expected_runs(sweep_config: Path) -> tuple[set[str], list[int], list[int]]:
    payload = yaml.safe_load(sweep_config.read_text(encoding="utf-8"))
    widths = [int(value) for value in payload["hidden_widths"]]
    depths = [int(value) for value in payload["hidden_depths"]]
    prefix = str(payload.get("experiment", {}).get("name_prefix", "shd_matched"))
    names = {
        f"{prefix}_{neuron}_mlp_w{width}_d{depth}"
        for neuron in payload["base_configs"]
        for width in widths
        for depth in depths
    }
    return names, widths, depths


def load_results(
    results_root: Path,
    analysis_dir_name: str,
    expected: set[str],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    accuracy_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for run_name in sorted(expected):
        match = RUN_PATTERN.match(run_name)
        if match is None:
            raise ValueError(f"Unexpected sweep run name: {run_name}")
        neuron = match.group(1)
        width = int(match.group("width"))
        depth = int(match.group("depth"))
        analysis_dir = results_root / run_name / analysis_dir_name
        payload_path = analysis_dir / "spike_edit_analysis.json"
        if not payload_path.is_file():
            continue
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        seen.add(run_name)
        run_rows.append({
            "experiment": run_name,
            "neuron": neuron,
            "hidden_width": width,
            "hidden_depth": depth,
            "clean_accuracy": float(metadata["clean_accuracy"]),
            "edit_scope": metadata["edit_scope"],
            "diagnostic_samples": int(metadata["diagnostic_samples"]),
        })
        for result in payload["results"]:
            accuracy_rows.append({
                "experiment": run_name,
                "neuron": neuron,
                "hidden_width": width,
                "hidden_depth": depth,
                "operation": result["operation"],
                "level": float(result["level"]),
                "edited_spike_percent": float(result["edited_spike_percent"]),
                "repeats": int(result["repeats"]),
                "clean_accuracy": float(result["clean_accuracy"]),
                "accuracy_mean": float(result["accuracy_mean"]),
                "accuracy_std": float(result["accuracy_std"]),
                "accuracy_gap": float(result["accuracy_gap"]),
                "loss_mean": float(result["loss_mean"]),
                "loss_std": float(result["loss_std"]),
            })
        for diagnostic in metadata["diagnostic_outputs"].values():
            diagnostic_dir = analysis_dir / diagnostic["directory"]
            summary_path = diagnostic_dir / diagnostic["next_layer_summary"]
            with summary_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    converted: dict[str, Any] = {
                        "experiment": run_name,
                        "neuron": neuron,
                        "hidden_width": width,
                        "hidden_depth": depth,
                        "level": float(row["level"]),
                        "source_layer": row["source_layer"],
                        "target_layer": row["target_layer"],
                    }
                    for key, value in row.items():
                        if key in {"level", "source_layer", "target_layer"}:
                            continue
                        converted[key] = float(value)
                    transition_rows.append(converted)
    missing = sorted(expected - seen)
    if missing:
        raise ValueError(f"Missing {len(missing)} completed runs: {', '.join(missing)}")
    return accuracy_rows, transition_rows, run_rows


def pair_accuracy(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (row["experiment"], row["level"], row["operation"]): row for row in rows
    }
    output = []
    for row in rows:
        if row["operation"] != "spike_insertion":
            continue
        deletion = lookup[(row["experiment"], row["level"], "spike_deletion")]
        output.append({
            "experiment": row["experiment"],
            "neuron": row["neuron"],
            "hidden_width": row["hidden_width"],
            "hidden_depth": row["hidden_depth"],
            "level": row["level"],
            "edited_spike_percent": row["edited_spike_percent"],
            "clean_accuracy": row["clean_accuracy"],
            "deletion_accuracy": deletion["accuracy_mean"],
            "insertion_accuracy": row["accuracy_mean"],
            "deletion_accuracy_gap": deletion["accuracy_gap"],
            "insertion_accuracy_gap": row["accuracy_gap"],
            "insertion_minus_deletion_accuracy_gap": (
                row["accuracy_gap"] - deletion["accuracy_gap"]
            ),
        })
    return output


def aggregate_transitions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["experiment"], row["neuron"], row["hidden_width"],
            row["hidden_depth"], row["level"],
        )
        groups[key].append(row)
    output: list[dict[str, Any]] = []
    for (experiment, neuron, width, depth, level), group in sorted(groups.items()):
        condition_values: dict[str, dict[str, float]] = {}
        for condition in ("deletion", "insertion"):
            edits = sum(row[f"{condition}_source_edits"] for row in group)
            edited_steps = sum(
                row[f"{condition}_edited_sample_timesteps"] for row in group
            )
            changes = sum(row[f"{condition}_immediate_state_changes"] for row in group)
            turned_on = sum(row[f"{condition}_immediate_0_to_1"] for row in group)
            turned_off = sum(row[f"{condition}_immediate_1_to_0"] for row in group)
            target_bins = edited_steps * width
            condition_values[condition] = {
                "source_edits": edits,
                "edited_sample_timesteps": edited_steps,
                "immediate_state_changes": changes,
                "immediate_0_to_1": turned_on,
                "immediate_1_to_0": turned_off,
                "immediate_state_change_fraction": changes / target_bins if target_bins else 0.0,
                "immediate_changes_per_source_edit": changes / edits if edits else 0.0,
            }
        deletion = condition_values["deletion"]
        insertion = condition_values["insertion"]
        deletion_fraction = deletion["immediate_state_change_fraction"]
        insertion_fraction = insertion["immediate_state_change_fraction"]
        output.append({
            "experiment": experiment,
            "neuron": neuron,
            "hidden_width": width,
            "hidden_depth": depth,
            "level": level,
            "transitions": len(group),
            **{f"deletion_{key}": value for key, value in deletion.items()},
            **{f"insertion_{key}": value for key, value in insertion.items()},
            "insertion_minus_deletion_immediate_fraction": (
                insertion_fraction - deletion_fraction
            ),
            "insertion_to_deletion_immediate_fraction_ratio": (
                insertion_fraction / deletion_fraction
                if deletion_fraction > 0.0 else math.nan
            ),
        })
    return output


def weight_statistics(values: np.ndarray) -> dict[str, Any]:
    flattened = np.asarray(values, dtype=np.float64).ravel()
    count = int(flattened.size)
    mean = float(flattened.mean())
    std = float(flattened.std())
    centered = flattened - mean
    skewness = float((centered ** 3).mean() / std ** 3) if std > 0.0 else 0.0
    return {
        "count": count,
        "mean": mean,
        "std": std,
        "median": float(np.median(flattened)),
        "mean_abs": float(np.abs(flattened).mean()),
        "p01": float(np.percentile(flattened, 1.0)),
        "p99": float(np.percentile(flattened, 99.0)),
        "min": float(flattened.min()),
        "max": float(flattened.max()),
        "fraction_positive": float((flattened > 0.0).mean()),
        "fraction_negative": float((flattened < 0.0).mean()),
        "fraction_zero": float((flattened == 0.0).mean()),
        "skewness": skewness,
    }


def load_weight_arrays(
    results_root: Path,
    run_rows: list[dict[str, Any]],
    checkpoint_name: str = "checkpoint_best.pt",
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    layer_rows: list[dict[str, Any]] = []
    hidden_arrays: dict[str, np.ndarray] = {}
    for run in run_rows:
        checkpoint_path = results_root / run["experiment"] / checkpoint_name
        if not checkpoint_path.is_file():
            raise ValueError(f"Missing checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"]
        pooled: list[np.ndarray] = []
        for key, value in state_dict.items():
            if not key.endswith("weight"):
                continue
            if key.startswith("layers."):
                layer = f"hidden{key.split('.')[1]}"
                is_hidden = True
            elif key == "head.weight":
                layer = "head"
                is_hidden = False
            else:
                continue
            values = value.detach().cpu().numpy()
            layer_rows.append({
                "experiment": run["experiment"],
                "neuron": run["neuron"],
                "hidden_width": run["hidden_width"],
                "hidden_depth": run["hidden_depth"],
                "layer": layer,
                "shape": "x".join(str(dimension) for dimension in values.shape),
                **weight_statistics(values),
            })
            if is_hidden:
                pooled.append(values.ravel().astype(np.float64))
        hidden_arrays[run["experiment"]] = np.concatenate(pooled)
    return layer_rows, hidden_arrays


def aggregate_weight_architecture(
    run_rows: list[dict[str, Any]],
    hidden_arrays: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in run_rows:
        rows.append({
            "experiment": run["experiment"],
            "neuron": run["neuron"],
            "hidden_width": run["hidden_width"],
            "hidden_depth": run["hidden_depth"],
            "layer": "hidden_pooled",
            **weight_statistics(hidden_arrays[run["experiment"]]),
        })
    return rows


def histogram_bins(arrays: list[np.ndarray], bins: int = 161) -> tuple[np.ndarray, np.ndarray]:
    values = np.concatenate(arrays)
    low, high = np.percentile(values, (0.1, 99.9))
    edges = np.linspace(low, high, bins)
    clipped = np.clip(values, edges[0], edges[-1])
    return edges, clipped


def plot_weight_fraction_positive(
    path: Path,
    rows: list[dict[str, Any]],
    widths: list[int],
    depths: list[int],
) -> None:
    lookup = {
        (row["neuron"], row["hidden_width"], row["hidden_depth"]): row["fraction_positive"]
        for row in rows
    }
    fig, axes = plt.subplots(1, len(NEURONS), figsize=(15, 3.8), squeeze=False)
    arrays = [
        np.asarray([[lookup[(neuron, width, depth)] for depth in depths] for width in widths])
        for neuron in NEURONS
    ]
    vmin = min(float(array.min()) for array in arrays)
    vmax = max(float(array.max()) for array in arrays)
    spread = max(abs(vmin - 0.5), abs(vmax - 0.5), 0.01)
    for ax, neuron, values in zip(axes.flat, NEURONS, arrays):
        image = ax.imshow(values, vmin=0.5 - spread, vmax=0.5 + spread, cmap="coolwarm", aspect="auto")
        ax.set_title(neuron.upper())
        ax.set_xticks(range(len(depths)), depths)
        ax.set_yticks(range(len(widths)), widths)
        ax.set_xlabel("hidden depth")
        ax.set_ylabel("hidden width")
        for row_index in range(len(widths)):
            for column_index in range(len(depths)):
                fraction = values[row_index, column_index]
                ax.text(
                    column_index, row_index, f"{fraction:.3f}",
                    ha="center", va="center",
                    color="white" if abs(fraction - 0.5) > 0.6 * spread else "black",
                    fontsize=8,
                )
    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.16, top=0.82, wspace=0.34)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="fraction of positive hidden weights", shrink=0.85, pad=0.02)
    fig.suptitle("SHD fraction of positive hidden weights (0.5 = balanced sign)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_weight_distribution_by_neuron(
    path: Path,
    run_rows: list[dict[str, Any]],
    hidden_arrays: dict[str, np.ndarray],
    edges: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, len(NEURONS), figsize=(16, 4.2), squeeze=False)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    for ax, neuron in zip(axes.flat, NEURONS):
        values = np.concatenate([
            hidden_arrays[run["experiment"]] for run in run_rows if run["neuron"] == neuron
        ])
        counts, _ = np.histogram(values, bins=edges)
        density = counts / (counts.sum() * width)
        ax.fill_between(centers, density, color="tab:blue", alpha=0.35)
        ax.plot(centers, density, color="tab:blue", lw=1.5)
        ax.axvline(0.0, color="0.35", lw=1.0, ls="--")
        ax.axvline(float(values.mean()), color="tab:red", lw=1.5,
                   label=f"mean {values.mean():+.4f}")
        stats = weight_statistics(values)
        ax.set_title(
            f"{neuron.upper()}  frac>0 = {stats['fraction_positive']:.4f}  (n = {values.size:,})"
        )
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("hidden-layer weight value")
    fig.supylabel("density")
    fig.suptitle("SHD hidden-weight distributions by neuron type (all architectures pooled)")
    fig.tight_layout(rect=(0.03, 0.04, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_weight_distribution_by_architecture(
    path: Path,
    run_rows: list[dict[str, Any]],
    hidden_arrays: dict[str, np.ndarray],
    widths: list[int],
    depths: list[int],
    edges: np.ndarray,
) -> None:
    lookup = {
        (run["neuron"], run["hidden_width"], run["hidden_depth"]): hidden_arrays[run["experiment"]]
        for run in run_rows
    }
    fig, axes = plt.subplots(
        len(NEURONS), len(depths), figsize=(16, 13), sharex=True, sharey=True, squeeze=False
    )
    colors = dict(zip(widths, ("tab:blue", "tab:orange", "tab:green")))
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]
    for neuron_index, neuron in enumerate(NEURONS):
        for depth_index, depth in enumerate(depths):
            ax = axes[neuron_index, depth_index]
            for width_value in widths:
                values = lookup[(neuron, width_value, depth)]
                counts, _ = np.histogram(values, bins=edges)
                density = counts / (counts.sum() * bin_width)
                stats = weight_statistics(values)
                ax.plot(
                    centers, density, color=colors[width_value], lw=1.6,
                    label=f"w{width_value} frac>0 = {stats['fraction_positive']:.3f}",
                )
            ax.axvline(0.0, color="0.35", lw=0.9, ls="--")
            ax.grid(alpha=0.2)
            ax.set_title(f"{neuron.upper()}, depth {depth}")
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("hidden-layer weight value")
    fig.supylabel("density")
    fig.suptitle("SHD hidden-weight distributions by architecture (hidden layers pooled)")
    fig.tight_layout(rect=(0.025, 0.025, 1, 0.97))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_clean_accuracy(
    path: Path,
    rows: list[dict[str, Any]],
    widths: list[int],
    depths: list[int],
) -> None:
    lookup = {
        (row["neuron"], row["hidden_width"], row["hidden_depth"]): row["clean_accuracy"]
        for row in rows
    }
    fig, axes = plt.subplots(1, len(NEURONS), figsize=(15, 3.8), squeeze=False)
    arrays = [
        np.asarray([[lookup[(neuron, width, depth)] for depth in depths] for width in widths])
        for neuron in NEURONS
    ]
    vmin = min(float(array.min()) for array in arrays)
    vmax = max(float(array.max()) for array in arrays)
    for ax, neuron, values in zip(axes.flat, NEURONS, arrays):
        image = ax.imshow(values, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
        ax.set_title(neuron.upper())
        ax.set_xticks(range(len(depths)), depths)
        ax.set_yticks(range(len(widths)), widths)
        ax.set_xlabel("hidden depth")
        ax.set_ylabel("hidden width")
        for row_index in range(len(widths)):
            for column_index in range(len(depths)):
                ax.text(
                    column_index, row_index, f"{values[row_index, column_index]:.3f}",
                    ha="center", va="center", color="white" if values[row_index, column_index] < (vmin + vmax) / 2 else "black",
                    fontsize=8,
                )
    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.16, top=0.82, wspace=0.34)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="clean test accuracy", shrink=0.85, pad=0.02)
    fig.suptitle("SHD clean accuracy across hidden widths and depths")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_accuracy_dose_response(
    path: Path,
    rows: list[dict[str, Any]],
    widths: list[int],
    depths: list[int],
) -> None:
    fig, axes = plt.subplots(
        len(NEURONS), len(depths), figsize=(16, 13), sharex=True, sharey=True, squeeze=False
    )
    colors = dict(zip(widths, ("tab:blue", "tab:orange", "tab:green")))
    styles = {"spike_deletion": "--", "spike_insertion": "-"}
    for neuron_index, neuron in enumerate(NEURONS):
        for depth_index, depth in enumerate(depths):
            ax = axes[neuron_index, depth_index]
            for width in widths:
                for operation in OPERATIONS:
                    selected = sorted(
                        (
                            row for row in rows
                            if row["neuron"] == neuron
                            and row["hidden_width"] == width
                            and row["hidden_depth"] == depth
                            and row["operation"] == operation
                        ),
                        key=lambda row: row["level"],
                    )
                    ax.plot(
                        [row["edited_spike_percent"] for row in selected],
                        [row["accuracy_gap"] for row in selected],
                        color=colors[width], linestyle=styles[operation], marker="o", ms=2.5,
                        label=f"w{width} {operation.removeprefix('spike_')}",
                    )
            ax.axhline(0.0, color="0.35", lw=0.8)
            ax.grid(alpha=0.2)
            ax.set_title(f"{neuron.upper()}, depth {depth}")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.supxlabel("edited spikes (% of existing spikes per timestep)")
    fig.supylabel("accuracy decrease from clean")
    fig.suptitle("SHD all-layer per-timestep spike-edit dose response")
    fig.tight_layout(rect=(0.025, 0.025, 1, 0.97))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_next_layer_comparison(
    path: Path,
    rows: list[dict[str, Any]],
    widths: list[int],
    depths: list[int],
) -> None:
    fig, axes = plt.subplots(
        len(NEURONS), len(depths), figsize=(16, 13), sharex=True, sharey=True, squeeze=False
    )
    colors = dict(zip(widths, ("tab:blue", "tab:orange", "tab:green")))
    for neuron_index, neuron in enumerate(NEURONS):
        for depth_index, depth in enumerate(depths):
            ax = axes[neuron_index, depth_index]
            for width in widths:
                selected = sorted(
                    (
                        row for row in rows
                        if row["neuron"] == neuron
                        and row["hidden_width"] == width
                        and row["hidden_depth"] == depth
                    ),
                    key=lambda row: row["level"],
                )
                ax.plot(
                    [100.0 * row["level"] for row in selected],
                    [row["insertion_minus_deletion_immediate_fraction"] for row in selected],
                    color=colors[width], marker="o", label=f"width {width}",
                )
            ax.axhline(0.0, color="0.35", lw=0.8)
            ax.grid(alpha=0.2)
            ax.set_title(f"{neuron.upper()}, depth {depth}")
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("edited spikes (% of existing spikes per timestep)")
    fig.supylabel("insertion − deletion next-layer state-change fraction")
    fig.suptitle("Immediate next-layer effect: positive means insertion changes more spike states")
    fig.tight_layout(rect=(0.025, 0.025, 1, 0.97))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the SHD width/depth spike-edit sweep.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=Path("config/shd_width_depth_spike_edit_sweep.yaml"),
    )
    parser.add_argument(
        "--analysis-dir-name", default="spike_edit_per_timestep_analysis"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/shd_width_depth_spike_edit_summary"),
    )
    args = parser.parse_args()
    expected, widths, depths = expected_runs(args.sweep_config)
    accuracy_rows, transition_rows, run_rows = load_results(
        args.results_root, args.analysis_dir_name, expected
    )
    accuracy_pairs = pair_accuracy(accuracy_rows)
    architecture_rows = aggregate_transitions(transition_rows)
    weight_layer_rows, hidden_arrays = load_weight_arrays(args.results_root, run_rows)
    weight_architecture_rows = aggregate_weight_architecture(run_rows, hidden_arrays)
    edges, _ = histogram_bins(list(hidden_arrays.values()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "runs_and_clean_accuracy.csv", run_rows)
    write_csv(args.output_dir / "accuracy_all_conditions.csv", accuracy_rows)
    write_csv(args.output_dir / "accuracy_insertion_vs_deletion.csv", accuracy_pairs)
    write_csv(args.output_dir / "next_layer_all_transitions.csv", transition_rows)
    write_csv(args.output_dir / "next_layer_by_architecture.csv", architecture_rows)
    write_csv(args.output_dir / "weight_distribution_by_layer.csv", weight_layer_rows)
    write_csv(args.output_dir / "weight_by_architecture.csv", weight_architecture_rows)
    plot_clean_accuracy(args.output_dir / "clean_accuracy_heatmaps.png", run_rows, widths, depths)
    plot_accuracy_dose_response(
        args.output_dir / "accuracy_dose_response.png", accuracy_rows, widths, depths
    )
    plot_next_layer_comparison(
        args.output_dir / "next_layer_insertion_minus_deletion.png",
        architecture_rows,
        widths,
        depths,
    )
    plot_weight_fraction_positive(
        args.output_dir / "weight_fraction_positive_heatmaps.png",
        weight_architecture_rows,
        widths,
        depths,
    )
    plot_weight_distribution_by_neuron(
        args.output_dir / "weight_distribution_by_neuron.png",
        run_rows,
        hidden_arrays,
        edges,
    )
    plot_weight_distribution_by_architecture(
        args.output_dir / "weight_distribution_by_architecture.png",
        run_rows,
        hidden_arrays,
        widths,
        depths,
        edges,
    )

    immediate_differences = [
        row["insertion_minus_deletion_immediate_fraction"] for row in architecture_rows
    ]
    accuracy_differences = [
        row["insertion_minus_deletion_accuracy_gap"] for row in accuracy_pairs
    ]
    pooled_all = weight_statistics(np.concatenate(list(hidden_arrays.values())))
    pro_positive = sum(
        row["fraction_positive"] > 0.5 for row in weight_architecture_rows
    )
    pro_negative = sum(
        row["fraction_positive"] < 0.5 for row in weight_architecture_rows
    )
    neuron_table = ["| neuron | fraction positive | mean weight | mean \\|w\\| | skewness |", "|---|---|---|---|---|"]
    for neuron in NEURONS:
        values = np.concatenate([
            hidden_arrays[run["experiment"]] for run in run_rows if run["neuron"] == neuron
        ])
        stats = weight_statistics(values)
        neuron_table.append(
            f"| {neuron} | {stats['fraction_positive']:.4f} | {stats['mean']:+.5f} "
            f"| {stats['mean_abs']:.4f} | {stats['skewness']:+.4f} |"
        )
    report = [
        "# SHD width/depth spike-edit summary", "",
        f"Completed architectures: `{len(run_rows)}/{len(expected)}`.", "",
        "The normal dose-response analysis edits every hidden spiking layer. The next-layer "
        "diagnostic uses isolated source-layer edits and compares the next layer's pre-edit "
        "output spike state at the same edited timesteps.", "",
        "Positive insertion-minus-deletion values mean insertion had the larger effect.", "",
        f"Immediate next-layer comparisons favoring insertion: "
        f"`{sum(value > 0 for value in immediate_differences)}/{len(immediate_differences)}`.", "",
        f"Accuracy-gap comparisons favoring insertion: "
        f"`{sum(value > 0 for value in accuracy_differences)}/{len(accuracy_differences)}`.", "",
        "## Clean accuracy", "",
        "![clean accuracy](clean_accuracy_heatmaps.png)", "",
        "## Accuracy dose response", "",
        "Dashed curves are deletion and solid curves are insertion.", "",
        "![accuracy dose response](accuracy_dose_response.png)", "",
        "## Immediate next-layer spike-state comparison", "",
        "Values above zero mean insertion changed a larger fraction of immediate next-layer "
        "spike states than deletion at the matched edit budget.", "",
        "![next-layer comparison](next_layer_insertion_minus_deletion.png)", "",
        "## Weight distribution", "",
        "Statistics pool the trained hidden-layer weight matrices of each model "
        "(`checkpoint_best.pt`). Per-layer values, including the readout head, are in the "
        "CSV data files.", "",
        f"Across all {len(run_rows)} models the pooled hidden weights are "
        f"`{pooled_all['fraction_positive']:.4f}` positive "
        f"(mean `{pooled_all['mean']:+.5f}`, mean |w| `{pooled_all['mean_abs']:.4f}`, "
        f"skewness `{pooled_all['skewness']:+.4f}`).", "",
        f"Models with more positive than negative hidden weights: `{pro_positive}/{len(run_rows)}`; "
        f"more negative than positive: `{pro_negative}/{len(run_rows)}`.", "",
        "Pooled per neuron type:", "",
        *neuron_table, "",
        "Per-architecture fraction of positive weights (diverging around 0.5 = sign-balanced):", "",
        "![fraction positive heatmaps](weight_fraction_positive_heatmaps.png)", "",
        "Hidden-weight distributions per neuron type, all architectures pooled:", "",
        "![weight distribution by neuron](weight_distribution_by_neuron.png)", "",
        "Hidden-weight distributions per architecture (columns: depth, colors: width):", "",
        "![weight distribution by architecture](weight_distribution_by_architecture.png)", "",
        "## Data files", "",
        "- `runs_and_clean_accuracy.csv`", "",
        "- `accuracy_all_conditions.csv`", "",
        "- `accuracy_insertion_vs_deletion.csv`", "",
        "- `next_layer_all_transitions.csv`", "",
        "- `next_layer_by_architecture.csv`", "",
        "- `weight_distribution_by_layer.csv`", "",
        "- `weight_by_architecture.csv`", "",
    ]
    (args.output_dir / "README.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote SHD width/depth spike-edit summary to {args.output_dir}")


if __name__ == "__main__":
    main()
