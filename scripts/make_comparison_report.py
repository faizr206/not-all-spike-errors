from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate spike-shuffle summaries across experiment directories.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output", default="results/comparison_report.md")
    args = parser.parse_args()
    root = Path(args.results_root)
    rows = []
    for path in sorted(root.glob("*/shuffle_summary.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    if not rows:
        raise SystemExit(f"No shuffle_summary.csv files found under {root}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_path = out.with_name("comparison_clean_vs_shuffled.png")
    labels = [f"{r['dataset']} {r['neuron']}" for r in rows]
    clean = [float(r["clean_accuracy"]) for r in rows]
    shuffled = [float(r["shuffled_accuracy"]) for r in rows]
    x = range(len(rows))
    plt.figure(figsize=(max(7, len(rows) * 1.4), 4))
    plt.bar([i - 0.2 for i in x], clean, width=0.4, label="clean")
    plt.bar([i + 0.2 for i in x], shuffled, width=0.4, label="shuffled")
    plt.xticks(list(x), labels, rotation=30, ha="right")
    plt.ylabel("accuracy")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()

    lines = ["# LIF vs RF Spike-Shuffle Comparison", "", "| Experiment | Dataset | Neuron | Clean | Shuffled | Gap |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['dataset']} | {r['neuron']} | "
            f"{float(r['clean_accuracy']):.4f} | {float(r['shuffled_accuracy']):.4f} | {float(r['accuracy_gap']):.4f} |"
        )
    lines.extend(["", f"![clean vs shuffled]({plot_path.name})", ""])
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

