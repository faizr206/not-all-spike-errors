from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


EXPERIMENT_RE = re.compile(
    r"^shd_matched_(?P<neuron>[^_]+)_mlp_geometric_"
    r"ratio(?P<ratio>\d+(?:\.\d+)?)_seed(?P<seed>-?\d+)$"
)
NEURON_ORDER = ["lif", "qif", "rf", "brf"]
EXPECTED_RATIOS = [1.0, 1.5, 2.0, 3.0, 10.0]
CSV_FIELDS = [
    "neuron",
    "ratio",
    "n_seeds",
    "seeds",
    "clean_accuracies_by_seed",
    "shuffled_accuracies_by_seed",
    "accuracy_gaps_by_seed",
    "clean_accuracy_mean",
    "clean_accuracy_std",
    "shuffled_accuracy_mean",
    "shuffled_accuracy_std",
    "accuracy_gap_mean",
    "accuracy_gap_std",
]


def _accuracy(row: dict[str, str], field: str, path: Path) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field!r} in {path}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{field!r} must be finite and between 0 and 1 in {path}: {value}")
    return value


def load_runs(results_root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    seen: set[tuple[str, float, int]] = set()
    for path in sorted(results_root.glob("*/shuffle_summary.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue

        row = rows[0]
        experiment = row.get("experiment") or path.parent.name
        match = EXPERIMENT_RE.fullmatch(experiment)
        if match is None:
            continue

        neuron = match.group("neuron").lower()
        ratio = float(match.group("ratio"))
        seed = int(match.group("seed"))
        key = (neuron, ratio, seed)
        if key in seen:
            raise ValueError(f"Duplicate result for neuron={neuron}, ratio={ratio:g}, seed={seed}")
        seen.add(key)

        clean = _accuracy(row, "clean_accuracy", path)
        shuffled = _accuracy(row, "shuffled_accuracy", path)
        runs.append(
            {
                "neuron": neuron,
                "ratio": ratio,
                "seed": seed,
                "clean_accuracy": clean,
                "shuffled_accuracy": shuffled,
                "accuracy_gap": clean - shuffled,
            }
        )
    return runs


def _mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[(run["neuron"], run["ratio"])].append(run)

    neuron_rank = {name: index for index, name in enumerate(NEURON_ORDER)}
    summaries: list[dict[str, Any]] = []
    for (neuron, ratio), group in sorted(
        grouped.items(), key=lambda item: (neuron_rank.get(item[0][0], len(neuron_rank)), item[0][0], item[0][1])
    ):
        group.sort(key=lambda run: run["seed"])
        clean_mean, clean_std = _mean_std([run["clean_accuracy"] for run in group])
        shuffled_mean, shuffled_std = _mean_std([run["shuffled_accuracy"] for run in group])
        gap_mean, gap_std = _mean_std([run["accuracy_gap"] for run in group])
        summaries.append(
            {
                "neuron": neuron,
                "ratio": ratio,
                "n_seeds": len(group),
                "seeds": ";".join(str(run["seed"]) for run in group),
                "clean_accuracies_by_seed": ";".join(f"{run['clean_accuracy']:.10g}" for run in group),
                "shuffled_accuracies_by_seed": ";".join(f"{run['shuffled_accuracy']:.10g}" for run in group),
                "accuracy_gaps_by_seed": ";".join(f"{run['accuracy_gap']:.10g}" for run in group),
                "clean_accuracy_mean": clean_mean,
                "clean_accuracy_std": clean_std,
                "shuffled_accuracy_mean": shuffled_mean,
                "shuffled_accuracy_std": shuffled_std,
                "accuracy_gap_mean": gap_mean,
                "accuracy_gap_std": gap_std,
            }
        )
    return summaries


def write_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    field: f"{summary[field]:.10g}" if isinstance(summary[field], float) else summary[field]
                    for field in CSV_FIELDS
                }
            )


def write_plot(path: Path, summaries: list[dict[str, Any]]) -> None:
    by_neuron: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for summary in summaries:
        by_neuron[summary["neuron"]].append(summary)

    neurons = [name for name in NEURON_ORDER if name in by_neuron]
    neurons.extend(sorted(set(by_neuron) - set(neurons)))
    columns = 2
    rows = math.ceil(len(neurons) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(11, 4.2 * rows), sharey=True, squeeze=False)

    for ax, neuron in zip(axes.flat, neurons):
        values = sorted(by_neuron[neuron], key=lambda row: row["ratio"])
        x = list(range(len(values)))
        labels = ["1 (flat)" if row["ratio"] == 1.0 else f"{row['ratio']:g}" for row in values]
        ax.errorbar(
            x,
            [row["clean_accuracy_mean"] for row in values],
            yerr=[row["clean_accuracy_std"] for row in values],
            color="#2563a6",
            marker="o",
            capsize=4,
            linewidth=2,
            label="Clean",
        )
        ax.errorbar(
            x,
            [row["shuffled_accuracy_mean"] for row in values],
            yerr=[row["shuffled_accuracy_std"] for row in values],
            color="#c43b3b",
            marker="s",
            capsize=4,
            linewidth=2,
            label="Shuffled",
        )
        ax.set_title(neuron.upper())
        ax.set_xticks(x, labels)
        ax.set_xlabel("Final-to-first geometric ratio")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        ax.legend()

    for ax in list(axes.flat)[len(neurons) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy")

    fig.suptitle("SHD geometric-loss sweep (mean ± sample SD across seeds)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize clean and shuffled accuracy across the seeded SHD geometric-ratio sweep."
    )
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/geometric_ratio_summary.csv"))
    parser.add_argument("--plot", type=Path, default=Path("results/geometric_ratio_accuracy.png"))
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--strict", action="store_true", help="Fail if a neuron/ratio is missing an expected seed.")
    args = parser.parse_args()

    runs = load_runs(args.results_root)
    if not runs:
        raise SystemExit(f"No seeded geometric-sweep summaries found under {args.results_root}")
    summaries = summarize(runs)

    expected = set(args.expected_seeds)
    summary_by_setting = {(row["neuron"], row["ratio"]): row for row in summaries}
    incomplete = []
    for neuron in NEURON_ORDER:
        for ratio in EXPECTED_RATIOS:
            row = summary_by_setting.get((neuron, ratio))
            if row is None:
                incomplete.append(f"{neuron}/ratio{ratio:g}: missing all seeds")
            elif set(map(int, row["seeds"].split(";"))) != expected:
                incomplete.append(f"{neuron}/ratio{ratio:g}: found seeds {row['seeds']}")
    if incomplete and args.strict:
        raise SystemExit("Incomplete seed sets:\n  " + "\n  ".join(incomplete))
    if incomplete:
        print("Warning: incomplete seed sets:\n  " + "\n  ".join(incomplete))

    write_csv(args.output, summaries)
    write_plot(args.plot, summaries)
    print(f"Aggregated {len(runs)} runs into {len(summaries)} settings")
    print(f"Wrote {args.output}")
    print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
