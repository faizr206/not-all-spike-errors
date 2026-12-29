"""Run the insertion/deletion asymmetry analysis on every experiment that
already has a ``spike_edit_per_timestep_analysis`` folder, then aggregate all
runs into one comparison table + figures.

Sweep settings (deliberately lighter than the single-model deep dive):
  levels 0.1/0.3/0.5, 2 paired repeats, all 5 edit ops, no layer-scoped runs.
Large test sets are capped (SSC 4000, CIFAR10-DVS 2000 samples) for runtime;
caps are recorded in the aggregated output.

Outputs:
  results/<experiment>/asymmetry_analysis_sweep/   per-experiment artifacts
  results/asymmetry_sweep_summary/                 aggregation + report
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

OP_ORDER = ["deletion", "insertion", "swap_uniform", "ins_proportional", "del_countmatched"]


def experiment_settings(name: str) -> dict:
    """Per-experiment runtime knobs."""
    max_samples = 0
    eval_batch = 0
    if name.startswith("ssc_"):
        max_samples = 4000
    elif name.startswith("mitbih"):
        max_samples = 6000
        eval_batch = 256
    elif name.startswith("cifar10dvs"):
        max_samples = 2000
        eval_batch = 128
    elif name.startswith("dvsgesture") and "_t100" in name:
        eval_batch = 32
    elif name.startswith("dvsgesture"):
        eval_batch = 64
    elif name.startswith("dvslip"):
        eval_batch = 128 if "_mlp" in name else 64
    return {"max_samples": max_samples, "eval_batch": eval_batch}


def parse_group(name: str) -> dict:
    """Split an experiment name into dataset / neuron / geometry fields."""
    if name.startswith("hydraulic_"):
        parts = name.split("_")
        # hydraulic_<target>_matched_<neuron>_mlp[_w<width>_d<depth>]
        info = {"dataset": f"hydraulic_{parts[1]}", "neuron": parts[3], "variant": "base"}
        for part in parts[5:]:
            if part.startswith("w"):
                info["width"] = int(part[1:])
            elif part.startswith("d"):
                info["depth"] = int(part[1:])
        if "width" in info:
            info["variant"] = f"w{info.get('width', '?')}_d{info.get('depth', '?')}"
        return info
    if name.startswith(("shd_matched", "ssc_matched", "har_matched", "mitbih_matched", "gasdrift_matched")):
        parts = name.split("_")
        # <dataset>_matched_<neuron>_mlp[_w<width>_d<depth>]
        neuron = parts[2]
        info = {"dataset": parts[0], "neuron": neuron, "variant": "base"}
        for part in parts[4:]:
            if part.startswith("w"):
                info["width"] = int(part[1:])
            elif part.startswith("d"):
                info["depth"] = int(part[1:])
        if "width" in info:
            info["variant"] = f"w{info.get('width', '?')}_d{info.get('depth', '?')}"
        return info
    if name.startswith("dvsgesture"):
        neuron = name.split("_")[2]
        return {
            "dataset": "dvsgesture",
            "neuron": neuron,
            "variant": "t100" if "_t100" in name else "t16",
        }
    if name.startswith("dvslip"):
        # dvslip_matched_lif (VGG) or dvslip_matched_lif_mlp[_w<width>_d<depth>]
        parts = name.split("_")
        info = {"dataset": "dvslip", "neuron": parts[2], "variant": "vgg"}
        if "_mlp" in name:
            info["variant"] = "base"
            for part in parts[4:]:
                if part.startswith("w"):
                    info["width"] = int(part[1:])
                elif part.startswith("d"):
                    info["depth"] = int(part[1:])
            if "width" in info:
                info["variant"] = f"w{info.get('width', '?')}_d{info.get('depth', '?')}"
        return info
    if name.startswith("cifar10dvs"):
        parts = name.split("_")
        neuron = parts[1]
        variant = "original_style" if "original_style" in name else "base"
        return {"dataset": "cifar10dvs", "neuron": neuron, "variant": variant}
    return {"dataset": name.split("_")[0], "neuron": "?", "variant": "base"}


def discover_experiments() -> list[dict]:
    """One entry per results/<exp>/spike_edit_per_timestep_analysis folder.

    Config/checkpoint paths come from the recorded metadata when available
    (width/depth sweep variants reuse the base config with hidden-size
    overrides); otherwise config/<exp>.yaml is assumed.
    """
    experiments = []
    for folder in sorted(ROOT.glob("results/*/spike_edit_per_timestep_analysis")):
        exp = folder.parent.name
        if exp.startswith("backup"):
            # cold-init backups are kept for provenance only (e.g.
            # backup_coldinit_shd_lif_w256_d4); they must never enter the
            # sweep pool as pseudo-experiments.
            continue
        meta_path = folder / "spike_edit_analysis.json"
        width = depth = None
        cfg_path = ROOT / "config" / f"{exp}.yaml"
        ckpt_path = ROOT / "results" / exp / "checkpoint_best.pt"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())["metadata"]
                if meta.get("config") and (ROOT / meta["config"]).exists():
                    cfg_path = ROOT / meta["config"]
                if meta.get("checkpoint") and (ROOT / meta["checkpoint"]).exists():
                    ckpt_path = ROOT / meta["checkpoint"]
                width = meta.get("hidden_width")
                depth = meta.get("hidden_depth")
            except (json.JSONDecodeError, KeyError):
                pass
        if not cfg_path.exists():
            print(f"[skip] {exp}: missing config {cfg_path}", flush=True)
            continue
        if not ckpt_path.exists():
            print(f"[skip] {exp}: missing checkpoint {ckpt_path}", flush=True)
            continue
        experiments.append(
            {
                "name": exp,
                "config": cfg_path,
                "checkpoint": ckpt_path,
                "width": width,
                "depth": depth,
            }
        )
    return experiments


def run_one(exp_info: dict, args) -> dict:
    exp = exp_info["name"]
    out_dir = ROOT / "results" / exp / "asymmetry_analysis_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = experiment_settings(exp)
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "analyze_edit_asymmetry.py"),
        "--config", str(exp_info["config"]),
        "--checkpoint", str(exp_info["checkpoint"]),
        "--output-dir", str(out_dir),
        "--levels", args.levels,
        "--repeats", str(args.repeats),
        "--skip-scope",
        "--threads", str(args.threads_per_job),
        "--num-workers", str(args.num_workers),
    ]
    if exp_info.get("width") and exp_info.get("depth"):
        cmd += ["--hidden-width", str(exp_info["width"]), "--hidden-depth", str(exp_info["depth"])]
    if settings["max_samples"]:
        cmd += ["--max-samples", str(settings["max_samples"])]
    if settings["eval_batch"]:
        cmd += ["--eval-batch-size", str(settings["eval_batch"])]
    log_path = out_dir / "run.log"
    with log_path.open("w") as log:
        proc = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
        )
    status = "ok" if proc.returncode == 0 else f"FAILED({proc.returncode})"
    print(f"[{status}] {exp}", flush=True)
    return {"experiment": exp, "status": status}


def aggregate(experiments: list[str], args) -> None:
    out_dir = ROOT / "results" / "asymmetry_sweep_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    statuses = []
    for exp in experiments:
        status_file = ROOT / "results" / exp / "asymmetry_analysis_sweep" / "run.log"
        status = "ok" if status_file.exists() else "missing"
        summary_path = (
            ROOT / "results" / exp / "asymmetry_analysis_sweep" / "asymmetry_summary.csv"
        )
        if not summary_path.exists():
            statuses.append({"experiment": exp, "status": "failed"})
            continue
        meta_path = (
            ROOT / "results" / exp / "asymmetry_analysis_sweep" / "asymmetry_meta.json"
        )
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        group = parse_group(exp)
        with summary_path.open() as handle:
            for row in csv.DictReader(handle):
                if row["scope"] != "all":
                    continue
                record = {
                    "experiment": exp,
                    **group,
                    "clean_accuracy": meta.get("clean_accuracy", ""),
                    "readout_linearity_max_err": meta.get("readout_linearity_max_err", ""),
                    "num_samples": meta.get("num_samples", ""),
                    **row,
                }
                rows.append(record)
        statuses.append({"experiment": exp, "status": status})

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
    with (out_dir / "run_statuses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "status"])
        writer.writeheader()
        writer.writerows(statuses)

    if not rows:
        print("no completed runs to aggregate yet", flush=True)
        return

    # ---- derived per-experiment metrics -----------------------------------
    def get(exp: str, op: str, level: float, key: str) -> float:
        for r in rows:
            if (
                r["experiment"] == exp
                and r["op"] == op
                and abs(float(r["level"]) - level) < 1e-9
            ):
                return float(r[key])
        return float("nan")

    derived = []
    for exp in experiments:
        exp_rows = [r for r in rows if r["experiment"] == exp]
        if not exp_rows:
            continue
        group = parse_group(exp)
        entry = {"experiment": exp, **group, "clean_acc": exp_rows[0]["clean_accuracy"]}
        for level in [float(v) for v in args.levels.split(",")]:
            lv = f"{level:g}"
            acc = {op: get(exp, op, level, "accuracy_mean") for op in OP_ORDER}
            cos = {op: get(exp, op, level, "cosine_centered_mean") for op in OP_ORDER}
            entry[f"acc_deletion_p{lv}"] = acc["deletion"]
            entry[f"acc_insertion_p{lv}"] = acc["insertion"]
            entry[f"acc_swap_p{lv}"] = acc["swap_uniform"]
            entry[f"acc_insprop_p{lv}"] = acc["ins_proportional"]
            entry[f"acc_delcm_p{lv}"] = acc["del_countmatched"]
            # NOTE: despite the historical name, this column stores
            # acc(deletion) - acc(insertion)  (positive = insertion worse).
            # Kept under this name for backward compatibility with downstream
            # readers (e.g. make_slack_asymmetry_figure.py).
            entry[f"gap_ins_minus_del_p{lv}"] = (
                acc["deletion"] - acc["insertion"]
            )
            entry[f"cos_insertion_p{lv}"] = cos["insertion"]
            entry[f"cos_deletion_p{lv}"] = cos["deletion"]
        derived.append(entry)

    if derived:
        dfields: list[str] = []
        dseen: set[str] = set()
        for row in derived:
            for key in row.keys():
                if key not in dseen:
                    dseen.add(key)
                    dfields.append(key)
        with (out_dir / "derived_per_experiment.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=dfields)
            writer.writeheader()
            writer.writerows(derived)

    make_plots(out_dir, rows, derived, experiments, args)
    print("aggregated ->", out_dir, flush=True)


def make_plots(out_dir: Path, rows, derived, experiments, args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    levels = [float(v) for v in args.levels.split(",")]
    op_colors = {
        "deletion": "tab:blue",
        "insertion": "tab:red",
        "swap_uniform": "tab:brown",
        "ins_proportional": "tab:orange",
        "del_countmatched": "tab:cyan",
    }

    # 1. insertion-minus-deletion gap for every experiment
    entries = [d for d in derived if not np.isnan(d.get("gap_ins_minus_del_p0.5", float("nan")))]
    entries.sort(key=lambda d: d["gap_ins_minus_del_p0.5"])
    fig, ax = plt.subplots(figsize=(13, max(6, 0.28 * len(entries))))
    y = np.arange(len(entries))
    ax.barh(
        y - 0.2,
        [d["gap_ins_minus_del_p0.3"] for d in entries],
        height=0.38,
        color="tab:blue",
        label="p=0.3",
    )
    ax.barh(
        y + 0.2,
        [d["gap_ins_minus_del_p0.5"] for d in entries],
        height=0.38,
        color="tab:red",
        label="p=0.5",
    )
    ax.set_yticks(y, [d["experiment"] for d in entries])
    ax.tick_params(axis="y", labelsize=6)
    ax.set_xlabel("deletion accuracy − insertion accuracy")
    ax.set_title("Insertion–deletion asymmetry (all experiments, scope=all)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "gap_all_experiments.png", dpi=170)
    plt.close(fig)

    # 2. mean dose-response per dataset x neuron
    groups: dict[tuple, dict[str, dict[float, list]]] = {}
    for row in rows:
        key = (row["dataset"], row["neuron"])
        op, level = row["op"], float(row["level"])
        groups.setdefault(key, {}).setdefault(op, {}).setdefault(level, []).append(
            float(row["accuracy_mean"])
        )
    dataset_order = ["shd", "ssc", "har", "mitbih", "dvsgesture", "dvslip", "cifar10dvs"]
    combos = sorted(groups.keys(), key=lambda k: (dataset_order.index(k[0]) if k[0] in dataset_order else 9, k[1]))
    ncols = 4
    nrows = int(np.ceil(len(combos) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.4 * nrows), squeeze=False)
    for ax, key in zip(axes.ravel(), combos):
        for op in OP_ORDER:
            series = groups[key].get(op, {})
            xs = sorted(series)
            means = [float(np.mean(series[x])) for x in xs]
            ax.plot([100 * x for x in xs], means, marker="o", ms=3, color=op_colors[op], label=op)
        ax.set_title(f"{key[0]} · {key[1]}", fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1)
    axes[0][0].legend(fontsize=7)
    for ax in axes.ravel():
        ax.set_xlabel("edited (%)", fontsize=7)
        ax.set_ylabel("accuracy", fontsize=7)
    for ax in axes.ravel()[len(combos):]:
        ax.axis("off")
    fig.suptitle("Dose response by dataset and neuron model (mean over width/depth variants)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "dose_response_by_group.png", dpi=170)
    plt.close(fig)

    # 3. code direction vs accuracy (universal mechanism check)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    dataset_markers = {"shd": "o", "ssc": "s", "har": "^", "mitbih": "v", "dvsgesture": "D", "dvslip": "X", "cifar10dvs": "P"}
    for row in rows:
        ax.scatter(
            float(row["cosine_centered_mean"]),
            float(row["accuracy_mean"]),
            s=14,
            alpha=0.55,
            marker=dataset_markers.get(row["dataset"], "o"),
            color=op_colors.get(row["op"], "gray"),
        )
    ax.set_xlabel("code direction preservation (centered cosine of readout rates)")
    ax.set_ylabel("accuracy")
    ax.set_title("Direction preservation predicts accuracy across every model and dataset")
    ax.grid(alpha=0.25)
    handles = [
        plt.Line2D([], [], color=op_colors[op], marker="o", ls="", label=op)
        for op in OP_ORDER
    ]
    ax.legend(handles=handles, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "direction_vs_accuracy.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep the asymmetry analysis over experiments.")
    parser.add_argument("--levels", default="0.1,0.3,0.5")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threads-per-job", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--only", default="", help="comma-separated experiment filter")
    parser.add_argument("--force", action="store_true", help="rerun even if summary exists")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    experiment_infos = discover_experiments()
    if args.only:
        wanted = {v.strip() for v in args.only.split(",") if v.strip()}
        experiment_infos = [e for e in experiment_infos if e["name"] in wanted]
    experiments = [e["name"] for e in experiment_infos]
    print(f"{len(experiments)} experiments", flush=True)

    if not args.aggregate_only:
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = [pool.submit(run_one, info, args) for info in experiment_infos]
            for future in as_completed(futures):
                future.result()

    aggregate(experiments, args)


if __name__ == "__main__":
    main()
