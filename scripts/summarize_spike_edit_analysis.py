from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


RUN_SPECS = {
    "shd_matched_qif_mlp": ("SHD", "qif"),
    "shd_matched_lif_mlp": ("SHD", "lif"),
    "shd_matched_rf_mlp": ("SHD", "rf"),
    "shd_matched_brf_mlp": ("SHD", "brf"),
    "cifar10dvs_qif": ("CIFAR10-DVS", "qif"),
    "cifar10dvs_lif": ("CIFAR10-DVS", "lif"),
    "cifar10dvs_brf_original_style": ("CIFAR10-DVS", "brf"),
    "ssc_matched_qif_mlp": ("SSC", "qif"),
    "ssc_matched_lif_mlp": ("SSC", "lif"),
    "ssc_matched_rf_mlp": ("SSC", "rf"),
    "ssc_matched_brf_mlp": ("SSC", "brf"),
    "dvsgesture_matched_qif": ("DVS Gesture", "qif"),
    "dvsgesture_matched_lif": ("DVS Gesture", "lif"),
    "dvsgesture_matched_rf": ("DVS Gesture", "rf"),
    "dvsgesture_matched_brf": ("DVS Gesture", "brf"),
}
LEGACY_RUNS = (
    "shd_matched_qif_mlp",
    "shd_matched_lif_mlp",
    "shd_matched_rf_mlp",
    "shd_matched_brf_mlp",
    "cifar10dvs_qif",
    "cifar10dvs_lif",
    "cifar10dvs_brf_original_style",
)
DATASETS = ("SHD", "CIFAR10-DVS", "SSC", "DVS Gesture")
NEURONS = ("qif", "lif", "rf", "brf")
OPERATIONS = ("spike_deletion", "spike_insertion")


def load_rows(
    results_root: Path,
    analysis_dir_name: str,
    run_names: tuple[str, ...],
    strict: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted(results_root.glob(f"*/{analysis_dir_name}/spike_edit_analysis.json")):
        run_name = path.parents[1].name
        if run_name not in run_names:
            continue
        dataset, neuron = RUN_SPECS[run_name]
        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        if int(metadata.get("schema_version", 0)) != 1:
            raise ValueError(f"Unsupported schema in {path}")
        seen.add(run_name)
        by_key = {(row["operation"], float(row["level"])): row for row in payload["results"]}
        for operation in OPERATIONS:
            for level in map(float, metadata["levels"]):
                row = by_key[(operation, level)]
                rows.append({
                    "experiment": run_name,
                    "dataset": dataset,
                    "neuron": neuron,
                    "checkpoint_temporal_loss": metadata.get("checkpoint_temporal_loss", "unknown"),
                    "edit_scope": metadata.get("edit_scope", "sequence"),
                    "operation": operation,
                    "level": level,
                    "clean_accuracy": float(metadata["clean_accuracy"]),
                    "accuracy_mean": float(row["accuracy_mean"]),
                    "accuracy_repeat_std": float(row["accuracy_std"]),
                    "accuracy_gap": float(row["accuracy_gap"]),
                })
    expected = set(run_names)
    missing = sorted(expected - seen)
    if strict and missing:
        raise ValueError(f"Missing {len(missing)} completed runs: {', '.join(missing)}")
    if not rows:
        raise ValueError(f"No spike-edit results found below {results_root}")
    return rows


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["neuron"], row["checkpoint_temporal_loss"], row["edit_scope"], row["operation"], row["level"])].append(row)
    output: list[dict[str, Any]] = []
    for (dataset, neuron, checkpoint_temporal_loss, edit_scope, operation, level), group in groups.items():
        gaps = [row["accuracy_gap"] for row in group]
        accuracies = [row["accuracy_mean"] for row in group]
        output.append({
            "dataset": dataset,
            "neuron": neuron,
            "checkpoint_temporal_loss": checkpoint_temporal_loss,
            "edit_scope": edit_scope,
            "operation": operation,
            "level": level,
            "n_runs": len(group),
            "clean_accuracy_mean": statistics.mean(row["clean_accuracy"] for row in group),
            "accuracy_mean": statistics.mean(accuracies),
            "accuracy_seed_std": statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0,
            "accuracy_gap_mean": statistics.mean(gaps),
            "accuracy_gap_seed_std": statistics.stdev(gaps) if len(gaps) > 1 else 0.0,
            "accuracy_repeat_std_mean": statistics.mean(row["accuracy_repeat_std"] for row in group),
        })
    return sorted(output, key=lambda row: (DATASETS.index(row["dataset"]), NEURONS.index(row["neuron"]), OPERATIONS.index(row["operation"]), row["level"]))


def paired_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(row["experiment"], row["level"], row["operation"]): row for row in rows}
    pairs: dict[tuple[str, str, str, str, float], list[float]] = defaultdict(list)
    for row in rows:
        if row["operation"] != "spike_insertion":
            continue
        deletion = lookup[(row["experiment"], row["level"], "spike_deletion")]
        pairs[(row["dataset"], row["neuron"], row["checkpoint_temporal_loss"], row["edit_scope"], row["level"])].append(
            row["accuracy_gap"] - deletion["accuracy_gap"]
        )
    output = []
    for (dataset, neuron, checkpoint_temporal_loss, edit_scope, level), values in pairs.items():
        output.append({
            "dataset": dataset,
            "neuron": neuron,
            "checkpoint_temporal_loss": checkpoint_temporal_loss,
            "edit_scope": edit_scope,
            "level": level,
            "n_runs": len(values),
            "insertion_minus_deletion_gap_mean": statistics.mean(values),
            "insertion_minus_deletion_gap_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        })
    return sorted(output, key=lambda row: (DATASETS.index(row["dataset"]), NEURONS.index(row["neuron"]), row["level"]))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path: Path, aggregate_rows: list[dict[str, Any]]) -> None:
    present_datasets = [
        dataset for dataset in DATASETS
        if any(row["dataset"] == dataset for row in aggregate_rows)
    ]
    fig, axes = plt.subplots(
        len(present_datasets), len(NEURONS),
        figsize=(16, 3.5 * len(present_datasets)),
        sharex=True, sharey=True, squeeze=False,
    )
    for dataset_index, dataset in enumerate(present_datasets):
        for neuron_index, neuron in enumerate(NEURONS):
            ax = axes[dataset_index, neuron_index]
            available = [row for row in aggregate_rows if row["dataset"] == dataset and row["neuron"] == neuron]
            if not available:
                ax.set_visible(False)
                continue
            for operation, color in (("spike_deletion", "tab:blue"), ("spike_insertion", "tab:red")):
                selected = [row for row in available if row["operation"] == operation]
                ax.errorbar(
                    np.asarray([row["level"] for row in selected]) * 100,
                    [row["accuracy_gap_mean"] for row in selected],
                    yerr=[row["accuracy_gap_seed_std"] for row in selected],
                    color=color,
                    marker="o",
                    ms=3,
                    capsize=2,
                    label=operation.removeprefix("spike_"),
                )
            loss_name = available[0]["checkpoint_temporal_loss"]
            ax.axhline(0, color="0.4", lw=0.8)
            ax.set_title(f"{dataset} {neuron.upper()} ({loss_name} loss)", fontsize=9)
            ax.grid(alpha=0.2)
            if dataset_index == 0 and neuron_index == 0:
                ax.legend(fontsize=8)
    fig.supxlabel("edited spikes (% of existing spike count)")
    fig.supylabel("accuracy decrease from clean")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def diagnostic_gallery(
    results_root: Path,
    output_dir: Path,
    analysis_dir_name: str,
    run_names: tuple[str, ...],
) -> str:
    lines = [
        "# Spike and voltage diagnostic gallery", "",
        "Each spike-activity plot contains every hidden spiking layer. Voltage plots show six neurons with the largest downstream response to insertion/deletion at the diagnostic budget.", "",
    ]
    for run_name in run_names:
        dataset, neuron = RUN_SPECS[run_name]
        run_dir = results_root / run_name / analysis_dir_name
        payload_path = run_dir / "spike_edit_analysis.json"
        if not payload_path.is_file():
            continue
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        diagnostic_samples = int(payload["metadata"]["diagnostic_samples"])
        relative_run_dir = Path("..") / run_name / analysis_dir_name
        lines.extend([
            f"## {dataset} {neuron.upper()}", "",
            f"Fixed samples: `{diagnostic_samples}`; neurons are ranked by mean absolute voltage response, "
            "not randomly selected.", "",
        ])
        diagnostic_outputs = metadata.get("diagnostic_outputs", {})
        if diagnostic_outputs:
            diagnostics = sorted(diagnostic_outputs.values(), key=lambda item: float(item["level"]))
        else:
            diagnostics = [{
                "level": float(metadata["diagnostic_level"]),
                "directory": ".",
                "voltage_files": [path.name for path in sorted(run_dir.glob("affected_voltage_*.png"))],
                "spike_files": [path.name for path in sorted(run_dir.glob("affected_spike_*.png"))],
            }]
        for diagnostic in diagnostics:
            level = float(diagnostic["level"])
            relative_diagnostic_dir = relative_run_dir / diagnostic["directory"]
            lines.extend([
                f"### p={level:g}", "",
                f"[Activity data]({relative_diagnostic_dir / 'active_neurons_over_time.csv'}) · "
                f"[Voltage data]({relative_diagnostic_dir / 'affected_neuron_voltage.csv'}) · "
                f"[Spike-difference data]({relative_diagnostic_dir / 'affected_neuron_spikes.csv'}) · "
                f"[Per-class accuracy]({relative_diagnostic_dir / 'per_class_accuracy.csv'}) · "
                f"[Budget audit]({relative_diagnostic_dir / 'edit_budget_audit.csv'})", "",
                f"![{run_name} p={level:g} per-class accuracy]"
                f"({relative_diagnostic_dir / 'per_class_accuracy.png'})", "",
                f"![{run_name} p={level:g} layer spike activity]"
                f"({relative_diagnostic_dir / 'active_neurons_over_time.png'})", "",
            ])
            for filename in diagnostic["voltage_files"]:
                lines.extend([
                    f"![{run_name} p={level:g} {Path(filename).stem}]"
                    f"({relative_diagnostic_dir / filename})", "",
                ])
            for filename in diagnostic.get("spike_files", []):
                lines.extend([
                    f"![{run_name} p={level:g} {Path(filename).stem}]"
                    f"({relative_diagnostic_dir / filename})", "",
                ])
    gallery_name = "diagnostic_gallery.md"
    (output_dir / gallery_name).write_text("\n".join(lines), encoding="utf-8")
    return gallery_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate the focused insertion/deletion sweep.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="results/spike_edit_summary")
    parser.add_argument("--analysis-dir-name", default="spike_edit_analysis")
    parser.add_argument(
        "--run-names",
        default=",".join(LEGACY_RUNS),
        help="Comma-separated experiment directories to include.",
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_root = Path(args.results_root)
    run_names = tuple(name.strip() for name in args.run_names.split(",") if name.strip())
    unknown = sorted(set(run_names) - set(RUN_SPECS))
    if unknown:
        parser.error(f"Unknown run names: {', '.join(unknown)}")
    rows = load_rows(
        results_root, args.analysis_dir_name, run_names,
        strict=not args.allow_incomplete,
    )
    aggregate_rows = aggregate(rows)
    pair_rows = paired_rows(rows)
    write_csv(output_dir / "all_runs.csv", rows)
    write_csv(output_dir / "aggregate_by_model.csv", aggregate_rows)
    write_csv(output_dir / "paired_insertion_vs_deletion.csv", pair_rows)
    plot_summary(output_dir / "spike_edit_summary.png", aggregate_rows)
    gallery_name = diagnostic_gallery(
        results_root, output_dir, args.analysis_dir_name, run_names
    )
    positive = [row["insertion_minus_deletion_gap_mean"] for row in pair_rows]
    edit_scopes = sorted({row["edit_scope"] for row in rows})
    report = [
        "# Focused spike insertion/deletion summary", "",
        f"Completed runs: `{len({row['experiment'] for row in rows})}`", "",
        f"Edit scope: `{', '.join(edit_scopes)}`", "",
        "A positive paired difference means insertion reduced accuracy more than deletion at the same event-relative budget.",
        f"Positive aggregate comparisons: `{sum(value > 0 for value in positive)}/{len(positive)}`.", "",
        "![summary](spike_edit_summary.png)", "",
        f"[Open the per-layer spike and multi-neuron voltage gallery]({gallery_name})", "",
    ]
    (output_dir / "README.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote aggregate spike-edit results to {output_dir}")


if __name__ == "__main__":
    main()
