"""Aggregate the rot-MNIST asymmetry sweeps into a scoped summary directory.

Runs the same per-experiment table join as scripts/run_asymmetry_sweep.py
(scope==all rows of results/<exp>/asymmetry_analysis_sweep/asymmetry_summary.csv)
but only for the reversal/OddCount MNIST experiments and writes everything to
results/rot_mnist_asymmetry_sweep_summary/ so the existing SHD
results/asymmetry_sweep_summary/ artifacts are never touched.

Outputs:
  all_experiments_scope_all.csv   one row per (experiment, op, level)
  derived_per_experiment.csv      per-level deletion/insertion accuracy + gap
  deletion_insertion_gap.png      insertion-deletion gap vs level per experiment
  dose_response_by_depth.png      deletion/insertion dose response per depth
  REPORT.md                       small markdown summary
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXPERIMENTS = (
    "rev_mnist_matched_lif_mlp",
    "rev_mnist_matched_lif_mlp_w512_d3",
    "rev_mnist_matched_lif_mlp_w512_d4",
    "odd_mnist_matched_lif_mlp",
    "odd_mnist_matched_lif_mlp_w512_d3",
    "odd_mnist_matched_lif_mlp_w512_d4",
)


def parse_group(exp: str) -> dict:
    task = exp.split("_")[0]
    depth = 4 if exp.endswith("_w512_d4") else 3 if exp.endswith("_w512_d3") else 2
    return {"dataset": "rot_mnist", "task": task, "depth": depth, "neuron": "lif"}


def load_rows(results_root: Path, experiments: list[str]) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    statuses = []
    for exp in experiments:
        sweep_dir = results_root / exp / "asymmetry_analysis_sweep"
        summary_path = sweep_dir / "asymmetry_summary.csv"
        if not summary_path.exists():
            statuses.append({"experiment": exp, "status": "missing"})
            continue
        meta_path = sweep_dir / "asymmetry_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        group = parse_group(exp)
        with summary_path.open() as handle:
            for row in csv.DictReader(handle):
                if row["scope"] != "all":
                    continue
                rows.append(
                    {
                        "experiment": exp,
                        **group,
                        "clean_accuracy": meta.get("clean_accuracy", ""),
                        "num_samples": meta.get("num_samples", ""),
                        **row,
                    }
                )
        statuses.append({"experiment": exp, "status": "ok"})
    return rows, statuses


def get(rows: list[dict], exp: str, op: str, level: float, key: str) -> float:
    for r in rows:
        if r["experiment"] == exp and r["op"] == op and abs(float(r["level"]) - level) < 1e-9:
            return float(r[key])
    return float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument(
        "--experiments",
        default=",".join(DEFAULT_EXPERIMENTS),
        help="Comma-separated experiment names (with asymmetry_analysis_sweep outputs).",
    )
    parser.add_argument("--output-dir", default=None, help="Default: results/rot_mnist_asymmetry_sweep_summary")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    experiments = [e.strip() for e in args.experiments.split(",") if e.strip()]
    out_dir = Path(args.output_dir) if args.output_dir else results_root / "rot_mnist_asymmetry_sweep_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, statuses = load_rows(results_root, experiments)

    with (out_dir / "run_statuses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "status"])
        writer.writeheader()
        writer.writerows(statuses)

    if not rows:
        print("no asymmetry sweep rows found; run the battery first")
        return

    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with (out_dir / "all_experiments_scope_all.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # ---- derived per-experiment metrics -----------------------------------
    levels = sorted({float(r["level"]) for r in rows})
    ops = sorted({r["op"] for r in rows})
    derived = []
    for exp in experiments:
        exp_rows = [r for r in rows if r["experiment"] == exp]
        if not exp_rows:
            continue
        group = parse_group(exp)
        clean = exp_rows[0].get("clean_accuracy", "")
        for level in levels:
            record = {
                "experiment": exp,
                **group,
                "clean_accuracy": clean,
                "level": level,
            }
            for op in ops:
                record[f"accuracy_{op}"] = get(exp_rows, exp, op, level, "accuracy_mean")
            record["gap_deletion_minus_insertion"] = (
                record.get("accuracy_deletion", float("nan"))
                - record.get("accuracy_insertion", float("nan"))
            )
            derived.append(record)
    derived_fields = list(derived[0].keys())
    with (out_dir / "derived_per_experiment.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=derived_fields)
        writer.writeheader()
        writer.writerows(derived)

    # ---- figures -----------------------------------------------------------
    colors = {"rev": "tab:blue", "odd": "tab:red"}
    depth_style = {2: "-", 3: "--", 4: ":"}

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for exp in experiments:
        exp_rows = [r for r in derived if r["experiment"] == exp]
        if not exp_rows:
            continue
        task, depth = exp_rows[0]["task"], exp_rows[0]["depth"]
        xs = [r["level"] for r in exp_rows]
        ys = [r["gap_deletion_minus_insertion"] for r in exp_rows]
        ax.plot(xs, ys, depth_style.get(depth, "-"), color=colors.get(task, "tab:green"),
                marker="o", markersize=3, label=f"{task} d{depth}")
    ax.set_xlabel("edit level (fraction)")
    ax.set_ylabel("accuracy gap: deletion - insertion")
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title("rot-MNIST matched LIF MLP: edit asymmetry gap")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "deletion_insertion_gap.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, op in zip(axes, ("deletion", "insertion")):
        for depth in (2, 3, 4):
            for task in ("rev", "odd"):
                exp = f"{task}_mnist_matched_lif_mlp" + ("" if depth == 2 else f"_w512_d{depth}")
                exp_rows = [r for r in derived if r["experiment"] == exp]
                if not exp_rows:
                    continue
                key = f"accuracy_{op}"
                ax.plot([r["level"] for r in exp_rows], [r[key] for r in exp_rows],
                        depth_style[depth], color=colors[task], marker="o", markersize=3,
                        label=f"{task} d{depth}")
        ax.set_xlabel("edit level (fraction)")
        ax.set_title(op)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("rot-MNIST matched LIF MLP: deletion/insertion dose response (scope=all)")
    fig.tight_layout()
    fig.savefig(out_dir / "dose_response_by_depth.png", dpi=170)
    plt.close(fig)

    # ---- markdown report ---------------------------------------------------
    lines = [
        "# rot-MNIST asymmetry sweep summary",
        "",
        "Cross-depth aggregation of `asymmetry_analysis_sweep` results for the",
        "reversal/OddCount MNIST matched LIF MLP experiments (SHD battery replica,",
        "attacks excluded). Aggregation mirrors `run_asymmetry_sweep.py` but is",
        "scoped to these experiments so the SHD summary stays untouched.",
        "",
        "| experiment | task | depth | clean acc |",
        "|---|---|---|---|",
    ]
    for exp in experiments:
        exp_rows = [r for r in rows if r["experiment"] == exp]
        if not exp_rows:
            lines.append(f"| {exp} | - | - | (missing) |")
            continue
        g = exp_rows[0]
        lines.append(
            f"| {exp} | {g['task']} | {g['depth']} | {float(g['clean_accuracy']):.4f} |"
        )
    lines += [
        "",
        "## Deletion - insertion gap (accuracy, scope=all)",
        "",
        "| experiment | " + " | ".join(f"lvl {lvl:g}" for lvl in levels) + " |",
        "|---|" + "---|" * len(levels),
    ]
    for exp in experiments:
        exp_rows = [r for r in derived if r["experiment"] == exp]
        if not exp_rows:
            continue
        cells = [f"{r['gap_deletion_minus_insertion']:+.4f}" for r in exp_rows]
        lines.append(f"| {exp} | " + " | ".join(cells) + " |")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
