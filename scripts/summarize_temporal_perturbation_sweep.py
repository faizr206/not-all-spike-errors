from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


EXPERIMENT_RE = re.compile(
    r"^shd_matched_(?P<neuron>lif|qif|rf|brf)_mlp_geometric_"
    r"ratio(?P<ratio>1|1\.5|2|3|10)_seed(?P<seed>42|43|44)$"
)
NEURONS = ("lif", "qif", "rf", "brf")
RATIOS = (1.0, 1.5, 2.0, 3.0, 10.0)
SEEDS = (42, 43, 44)
PERTURBATIONS = (
    "uniform_jitter",
    "gaussian_jitter",
    "spike_deletion",
    "spike_insertion",
    "time_scaling",
    "global_shift",
    "window_shuffle",
    "full_shuffle",
)
LEVEL_ORDER: dict[str, tuple[str, ...]] = {
    "uniform_jitter": ("1", "2", "4", "8"),
    "gaussian_jitter": ("1", "2", "4", "8"),
    "spike_deletion": ("0.05", "0.1", "0.2", "0.3"),
    "spike_insertion": ("0.05", "0.1", "0.2"),
    "time_scaling": ("0.8", "0.9", "1.1", "1.2"),
    "global_shift": ("-1", "1", "-2", "2", "-4", "4", "-8", "8"),
    "window_shuffle": ("2", "4", "8", "16"),
    "full_shuffle": ("all",),
}
RUN_FIELDS = (
    "experiment",
    "neuron",
    "ratio",
    "seed",
    "perturbation",
    "level",
    "label",
    "repeats",
    "clean_accuracy",
    "accuracy_mean",
    "accuracy_std",
    "accuracy_gap",
    "loss_mean",
    "loss_std",
    "spike_rate_before_mean",
    "spike_rate_after_mean",
    "spike_rate_delta",
)
AGGREGATE_FIELDS = (
    "neuron",
    "ratio",
    "perturbation",
    "level",
    "label",
    "n_seeds",
    "clean_accuracy_mean",
    "clean_accuracy_seed_std",
    "accuracy_mean",
    "accuracy_seed_std",
    "repeat_std_mean",
    "accuracy_gap_mean",
    "accuracy_gap_seed_std",
    "spike_rate_before_mean",
    "spike_rate_after_mean",
    "spike_rate_delta_mean",
    "spike_rate_delta_seed_std",
)


def _mean_std(values: Iterable[float]) -> tuple[float, float]:
    items = list(values)
    return statistics.mean(items), statistics.stdev(items) if len(items) > 1 else 0.0


def _float(row: dict[str, str], field: str, path: Path) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field!r} in {path}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field!r} in {path}")
    return value


def _level_key(perturbation: str, level: str) -> int:
    try:
        return LEVEL_ORDER[perturbation].index(level)
    except (KeyError, ValueError):
        return 999


def load_runs(results_root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    seen_experiments: set[str] = set()
    paths = sorted(results_root.glob("*/temporal_perturbations/temporal_perturbations.csv"))
    for path in paths:
        experiment = path.parents[1].name
        match = EXPERIMENT_RE.fullmatch(experiment)
        if match is None:
            continue
        if experiment in seen_experiments:
            raise ValueError(f"Duplicate perturbation summary for {experiment}")
        seen_experiments.add(experiment)
        metadata_path = path.with_suffix(".json")
        if not metadata_path.is_file():
            raise ValueError(f"Missing metadata JSON for {path}")
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if int(payload.get("metadata", {}).get("result_schema_version", 0)) != 2:
            raise ValueError(f"Stale perturbation result schema in {metadata_path}; rerun the experiment array")
        clean_accuracy = float(payload["metadata"]["clean_accuracy"])
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 32:
            raise ValueError(f"Expected 32 perturbation rows in {path}, found {len(rows)}")
        for row in rows:
            runs.append(
                {
                    "experiment": experiment,
                    "neuron": match.group("neuron"),
                    "ratio": float(match.group("ratio")),
                    "seed": int(match.group("seed")),
                    "perturbation": row["perturbation"],
                    "level": row["level"],
                    "label": row["label"],
                    "repeats": int(row["repeats"]),
                    "clean_accuracy": clean_accuracy,
                    "accuracy_mean": _float(row, "accuracy_mean", path),
                    "accuracy_std": _float(row, "accuracy_std", path),
                    "accuracy_gap": _float(row, "accuracy_gap", path),
                    "loss_mean": _float(row, "loss_mean", path),
                    "loss_std": _float(row, "loss_std", path),
                    "spike_rate_before_mean": _float(row, "spike_rate_before_mean", path),
                    "spike_rate_after_mean": _float(row, "spike_rate_after_mean", path),
                    "spike_rate_delta": _float(row, "spike_rate_delta", path),
                }
            )
    expected = {
        f"shd_matched_{neuron}_mlp_geometric_ratio{ratio:g}_seed{seed}"
        for neuron in NEURONS
        for ratio in RATIOS
        for seed in SEEDS
    }
    missing = sorted(expected - seen_experiments)
    extras = sorted(seen_experiments - expected)
    if missing or extras:
        message = []
        if missing:
            message.append(f"missing {len(missing)} runs: {', '.join(missing)}")
        if extras:
            message.append(f"unexpected {len(extras)} runs: {', '.join(extras)}")
        raise ValueError("; ".join(message))
    return sorted(
        runs,
        key=lambda row: (
            NEURONS.index(row["neuron"]),
            RATIOS.index(row["ratio"]),
            row["seed"],
            PERTURBATIONS.index(row["perturbation"]),
            _level_key(row["perturbation"], row["level"]),
        ),
    )


def aggregate_conditions(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in runs:
        grouped[(row["neuron"], row["ratio"], row["perturbation"], row["level"])].append(row)
    output = []
    for (neuron, ratio, perturbation, level), group in grouped.items():
        group.sort(key=lambda row: row["seed"])
        if tuple(row["seed"] for row in group) != SEEDS:
            raise ValueError(f"Incomplete seeds for {neuron}, ratio={ratio:g}, {perturbation}, level={level}")
        clean_mean, clean_std = _mean_std(row["clean_accuracy"] for row in group)
        accuracy_mean, accuracy_std = _mean_std(row["accuracy_mean"] for row in group)
        gap_mean, gap_std = _mean_std(row["accuracy_gap"] for row in group)
        rate_delta_mean, rate_delta_std = _mean_std(row["spike_rate_delta"] for row in group)
        output.append(
            {
                "neuron": neuron,
                "ratio": ratio,
                "perturbation": perturbation,
                "level": level,
                "label": group[0]["label"],
                "n_seeds": len(group),
                "clean_accuracy_mean": clean_mean,
                "clean_accuracy_seed_std": clean_std,
                "accuracy_mean": accuracy_mean,
                "accuracy_seed_std": accuracy_std,
                "repeat_std_mean": statistics.mean(row["accuracy_std"] for row in group),
                "accuracy_gap_mean": gap_mean,
                "accuracy_gap_seed_std": gap_std,
                "spike_rate_before_mean": statistics.mean(row["spike_rate_before_mean"] for row in group),
                "spike_rate_after_mean": statistics.mean(row["spike_rate_after_mean"] for row in group),
                "spike_rate_delta_mean": rate_delta_mean,
                "spike_rate_delta_seed_std": rate_delta_std,
            }
        )
    return sorted(
        output,
        key=lambda row: (
            NEURONS.index(row["neuron"]),
            RATIOS.index(row["ratio"]),
            PERTURBATIONS.index(row["perturbation"]),
            _level_key(row["perturbation"], row["level"]),
        ),
    )


def summarize_models(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate:
        grouped[(row["neuron"], row["ratio"])].append(row)
    output = []
    for neuron in NEURONS:
        for ratio in RATIOS:
            rows = grouped[(neuron, ratio)]
            worst = min(rows, key=lambda row: row["accuracy_mean"])
            output.append(
                {
                    "neuron": neuron,
                    "ratio": ratio,
                    "clean_accuracy_mean": statistics.mean(row["clean_accuracy_mean"] for row in rows),
                    "perturbed_accuracy_mean": statistics.mean(row["accuracy_mean"] for row in rows),
                    "accuracy_gap_mean": statistics.mean(row["accuracy_gap_mean"] for row in rows),
                    "spike_rate_before_mean": statistics.mean(row["spike_rate_before_mean"] for row in rows),
                    "spike_rate_after_mean": statistics.mean(row["spike_rate_after_mean"] for row in rows),
                    "spike_rate_delta_mean": statistics.mean(row["spike_rate_delta_mean"] for row in rows),
                    "worst_accuracy": worst["accuracy_mean"],
                    "worst_condition": f"{worst['perturbation']} ({worst['label']})",
                }
            )
    return output


def summarize_families(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate:
        grouped[(row["neuron"], row["ratio"], row["perturbation"])].append(row)
    output = []
    for neuron in NEURONS:
        for ratio in RATIOS:
            for perturbation in PERTURBATIONS:
                rows = grouped[(neuron, ratio, perturbation)]
                output.append(
                    {
                        "neuron": neuron,
                        "ratio": ratio,
                        "perturbation": perturbation,
                        "levels": len(rows),
                        "accuracy_mean": statistics.mean(row["accuracy_mean"] for row in rows),
                        "accuracy_gap_mean": statistics.mean(row["accuracy_gap_mean"] for row in rows),
                        "spike_rate_before_mean": statistics.mean(row["spike_rate_before_mean"] for row in rows),
                        "spike_rate_after_mean": statistics.mean(row["spike_rate_after_mean"] for row in rows),
                        "spike_rate_delta_mean": statistics.mean(row["spike_rate_delta_mean"] for row in rows),
                        "worst_accuracy": min(row["accuracy_mean"] for row in rows),
                    }
                )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {field: f"{row[field]:.10g}" if isinstance(row.get(field), float) else row.get(field) for field in fields}
            )


def plot_robustness(path: Path, models: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, neuron in zip(axes.flat, NEURONS):
        rows = [row for row in models if row["neuron"] == neuron]
        x = np.arange(len(rows))
        ax.plot(x, [row["clean_accuracy_mean"] for row in rows], marker="o", label="clean")
        ax.plot(x, [row["perturbed_accuracy_mean"] for row in rows], marker="s", label="mean perturbation")
        ax.plot(x, [row["worst_accuracy"] for row in rows], marker="^", label="worst condition")
        ax.set_title(neuron.upper())
        ax.set_xticks(x, [f"{row['ratio']:g}" for row in rows])
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.supxlabel("Geometric final-to-first loss ratio")
    fig.supylabel("Accuracy")
    fig.suptitle("Clean and temporal-perturbation robustness")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_heatmap(path: Path, aggregate: list[dict[str, Any]]) -> None:
    conditions = [
        (perturbation, level)
        for perturbation in PERTURBATIONS
        for level in LEVEL_ORDER[perturbation]
    ]
    lookup = {
        (row["neuron"], row["ratio"], row["perturbation"], row["level"]): row["accuracy_mean"]
        for row in aggregate
    }
    matrix = np.asarray(
        [
            [lookup[(neuron, ratio, perturbation, level)] for perturbation, level in conditions]
            for neuron in NEURONS
            for ratio in RATIOS
        ]
    )
    ylabels = [f"{neuron.upper()} r={ratio:g}" for neuron in NEURONS for ratio in RATIOS]
    labels_by_condition = {
        (row["perturbation"], row["level"]): row["label"] for row in aggregate
    }
    xlabels = [f"{name.replace('_', ' ')}\n{labels_by_condition[(name, level)]}" for name, level in conditions]
    fig, ax = plt.subplots(figsize=(20, 9))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    ax.set_xticks(np.arange(len(xlabels)), xlabels, rotation=65, ha="right", fontsize=8)
    ax.set_title("Mean accuracy across three seeds for every perturbation condition")
    fig.colorbar(image, ax=ax, label="Accuracy", fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_families(path: Path, families: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey=True)
    colors = {"lif": "#2563a6", "qif": "#7c3aed", "rf": "#059669", "brf": "#c2410c"}
    for ax, perturbation in zip(axes.flat, PERTURBATIONS):
        for neuron in NEURONS:
            rows = [
                row for row in families if row["neuron"] == neuron and row["perturbation"] == perturbation
            ]
            ax.plot(
                np.arange(len(rows)),
                [row["accuracy_mean"] for row in rows],
                marker="o",
                label=neuron.upper(),
                color=colors[neuron],
            )
        ax.set_title(perturbation.replace("_", " "))
        ax.set_xticks(np.arange(len(RATIOS)), [f"{ratio:g}" for ratio in RATIOS])
        ax.grid(True, alpha=0.25)
        ax.set_ylim(0, 1)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Geometric final-to-first loss ratio")
    fig.supylabel("Accuracy averaged over family levels")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(
    path: Path,
    runs: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    models: list[dict[str, Any]],
    families: list[dict[str, Any]],
) -> None:
    best_clean = {
        neuron: max((row for row in models if row["neuron"] == neuron), key=lambda row: row["clean_accuracy_mean"])
        for neuron in NEURONS
    }
    best_robust = {
        neuron: max(
            (row for row in models if row["neuron"] == neuron), key=lambda row: row["perturbed_accuracy_mean"]
        )
        for neuron in NEURONS
    }
    best_family = {
        perturbation: max(
            (row for row in families if row["perturbation"] == perturbation), key=lambda row: row["accuracy_mean"]
        )
        for perturbation in PERTURBATIONS
    }
    worst = min(aggregate, key=lambda row: row["accuracy_mean"])
    best_overall = max(models, key=lambda row: row["perturbed_accuracy_mean"])
    lines = [
        "# SHD temporal perturbation sweep summary",
        "",
        "## Coverage",
        "",
        f"- 60/60 geometric-loss experiments completed ({len(runs):,} per-seed condition rows).",
        f"- {len(aggregate):,} condition results after aggregation across seeds 42, 43, and 44.",
        "- Four neuron types, five geometric loss ratios, eight perturbation families, and 32 levels/conditions.",
        "",
        "## Best ratios by neuron",
        "",
        "| Neuron | Best clean ratio | Clean accuracy | Best robust ratio | Mean perturbed accuracy | Mean gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for neuron in NEURONS:
        clean = best_clean[neuron]
        robust = best_robust[neuron]
        lines.append(
            f"| {neuron.upper()} | {clean['ratio']:g} | {clean['clean_accuracy_mean']:.4f} | "
            f"{robust['ratio']:g} | {robust['perturbed_accuracy_mean']:.4f} | {robust['accuracy_gap_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Best setting by perturbation family",
            "",
            "| Family | Neuron | Ratio | Accuracy averaged over levels | Mean gap |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for perturbation in PERTURBATIONS:
        row = best_family[perturbation]
        lines.append(
            f"| {perturbation.replace('_', ' ')} | {row['neuron'].upper()} | {row['ratio']:g} | "
            f"{row['accuracy_mean']:.4f} | {row['accuracy_gap_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Overall observations",
            "",
            f"- Best mean robustness across all 32 conditions: **{best_overall['neuron'].upper()}**, "
            f"ratio **{best_overall['ratio']:g}**, accuracy **{best_overall['perturbed_accuracy_mean']:.4f}**.",
            f"- Lowest aggregated condition: **{worst['neuron'].upper()}**, ratio **{worst['ratio']:g}**, "
            f"{worst['perturbation'].replace('_', ' ')} at **{worst['label']}**, accuracy **{worst['accuracy_mean']:.4f}**.",
            "- `model_ratio_summary.csv` gives the main clean/average/worst-condition comparison; "
            "`condition_summary_across_seeds.csv` retains every perturbation level.",
            "- `all_run_conditions.csv` contains all 1,920 source rows, while `family_summary.csv` "
            "provides family-level averages.",
            "- `spike_rate_summary.csv` contains before/after firing rates and their change for every run and condition.",
            "- `clean_shuffle_summary.csv` is the original clean-versus-full-shuffle aggregation.",
            "",
            "## Figures",
            "",
            "![Original clean versus shuffle](clean_shuffle_by_ratio.png)",
            "",
            "![Robustness by ratio](robustness_by_ratio.png)",
            "",
            "![Perturbation families](family_accuracy_by_ratio.png)",
            "",
            "![All conditions](all_conditions_heatmap.png)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolidate the completed SHD temporal-perturbation sweep.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/geometric_perturbation_summary")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.results_root)
    aggregate = aggregate_conditions(runs)
    models = summarize_models(aggregate)
    families = summarize_families(aggregate)

    write_csv(args.output_dir / "all_run_conditions.csv", runs, RUN_FIELDS)
    write_csv(
        args.output_dir / "spike_rate_summary.csv",
        runs,
        (
            "experiment",
            "neuron",
            "ratio",
            "seed",
            "perturbation",
            "level",
            "label",
            "spike_rate_before_mean",
            "spike_rate_after_mean",
            "spike_rate_delta",
        ),
    )
    write_csv(args.output_dir / "condition_summary_across_seeds.csv", aggregate, AGGREGATE_FIELDS)
    write_csv(
        args.output_dir / "model_ratio_summary.csv",
        models,
        (
            "neuron",
            "ratio",
            "clean_accuracy_mean",
            "perturbed_accuracy_mean",
            "accuracy_gap_mean",
            "spike_rate_before_mean",
            "spike_rate_after_mean",
            "spike_rate_delta_mean",
            "worst_accuracy",
            "worst_condition",
        ),
    )
    write_csv(
        args.output_dir / "family_summary.csv",
        families,
        (
            "neuron",
            "ratio",
            "perturbation",
            "levels",
            "accuracy_mean",
            "accuracy_gap_mean",
            "spike_rate_before_mean",
            "spike_rate_after_mean",
            "spike_rate_delta_mean",
            "worst_accuracy",
        ),
    )
    plot_robustness(args.output_dir / "robustness_by_ratio.png", models)
    plot_families(args.output_dir / "family_accuracy_by_ratio.png", families)
    plot_heatmap(args.output_dir / "all_conditions_heatmap.png", aggregate)
    write_report(args.output_dir / "README.md", runs, aggregate, models, families)
    print(f"Consolidated {len(runs):,} run-condition rows into {args.output_dir}")


if __name__ == "__main__":
    main()
