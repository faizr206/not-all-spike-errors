from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model
from src.retiming_activity import RetimingActivityConfig
from src.retiming_attack import evaluate_spike_retiming_attack


PAPER_BUDGETS = (
    ("binf", 1),
    ("binf", 2),
    ("binf", 3),
    ("b1", 2000),
    ("b1", 4000),
    ("b1", 8000),
    ("b0", 1000),
    ("b0", 2000),
    ("b0", 4000),
)
RETIMING_RE = re.compile(r"spike_retiming_attack_(?:official_)?(?P<budget>binf|b1|b0)(?P<value>\d+)_D(?P<max_shift>\d+)_steps(?P<steps>\d+)_n(?P<n>\d+)\.json$")
LEGACY_RE = re.compile(r"spike_retiming_attack_D(?P<max_shift>\d+)_steps(?P<steps>\d+)_n(?P<n>\d+)\.json$")
BUDGET_ORDER = {"binf": 0, "b1": 1, "b0": 2}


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
        print(f"requested device {requested!r} is unavailable; falling back to cpu")
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate spike-retiming attacks on a saved SNN checkpoint.")
    parser.add_argument("--config", default="config/cifar10dvs_lif.yaml", help="Experiment YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to results/<config_stem>/checkpoint_best.pt.")
    parser.add_argument("--output-dir", default=None, help="Output directory. Defaults to results/<config_stem>.")
    parser.add_argument("--device", default=None, help="Device override, e.g. cuda, cpu, or auto.")
    parser.add_argument("--max-attacked", type=int, default=100, help="Number of clean-correct samples to attack.")
    parser.add_argument("--budget-type", choices=("binf", "b1", "b0"), default="binf", help="Retiming budget family.")
    parser.add_argument("--budget-value", type=int, default=None, help="Budget value. Defaults to --shift-window for Binf.")
    parser.add_argument("--max-shift", type=int, default=None, help="Deprecated for L1/L0; the source implementation searches all T timesteps.")
    parser.add_argument("--shift-window", type=int, default=1, help="Legacy Binf alias: maximum absolute time shift D.")
    parser.add_argument("--paper-budgets", action="store_true", help="Run Binf={1,2,3}, B1={2k,4k,8k}, and B0={1k,2k,4k}.")
    parser.add_argument("--steps", type=int, default=None, help="PGD steps. Source defaults: 20 for Binf, 40 for B1/B0.")
    parser.add_argument("--alpha-phi", type=float, default=1.0, help="PGD step size for shift logits.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature for shift logits.")
    parser.add_argument("--lambda-occupancy", type=float, default=20.0, help="Capacity penalty weight (source default: 20).")
    parser.add_argument("--lambda-budget", type=float, default=None, help="Budget penalty coefficient (source defaults: 10 for B1, 5 for B0).")
    parser.add_argument("--attack-batch-size", type=int, default=1, help="Eval loader batch size used while attacking.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for attack evaluation.")
    parser.add_argument("--random-start", action="store_true", help="Add small random noise to shift logits before PGD.")
    parser.add_argument("--targeted", action="store_true", help="Run a targeted attack.")
    parser.add_argument("--target-label", type=int, default=None, help="Target class for targeted attack.")
    parser.add_argument("--record-activity", action="store_true", help="Record neuron state and arrival-phase data during retiming.")
    parser.add_argument("--activity-layers", default="all", help="Comma-separated spiking layers to record, or 'all'.")
    parser.add_argument("--activity-successes", type=int, default=4, help="Successful samples retaining detailed traces.")
    parser.add_argument("--activity-neurons", type=int, default=6, help="Detailed neurons retained per successful sample and layer.")
    parser.add_argument("--phase-bins", type=int, default=12, help="Number of native phase bins for RF/BRF analysis.")
    parser.add_argument("--activity-current-atol", type=float, default=1e-6, help="Minimum clean/adversarial current difference treated as affected.")
    parser.add_argument("--activity-output-dir", default=None, help="Activity root. Defaults to <output-dir>/retiming_activity.")
    parser.add_argument("--restart", action="store_true", help="Ignore any existing partial retiming attack CSV/JSON and start over.")
    parser.add_argument("--summary-only", action="store_true", help="Only build summary CSV/Markdown/plot from existing retiming results.")
    parser.add_argument("--no-summary", action="store_true", help="Skip writing the aggregate summary CSV/Markdown/plot.")
    parser.add_argument("--summary-csv", default=None, help="Output CSV path. Defaults to <output-dir>/spike_retiming_summary.csv.")
    parser.add_argument("--report-md", default=None, help="Output Markdown path. Defaults to <output-dir>/spike_retiming_report.md.")
    parser.add_argument("--summary-plot", default=None, help="Output plot path. Defaults to <output-dir>/spike_retiming_summary.png.")
    args = parser.parse_args()
    if args.targeted and args.target_label is None:
        parser.error("--target-label is required with --targeted")
    if args.activity_successes < 0 or args.activity_neurons < 1 or args.phase_bins < 2:
        parser.error("activity successes must be non-negative, neurons >= 1, and phase bins >= 2")

    config_path = Path(args.config)
    cfg = load_config(config_path)
    out_root = Path(cfg.get("output_root", "results"))
    output_dir = Path(args.output_dir) if args.output_dir else out_root / config_path.stem
    checkpoint = Path(args.checkpoint) if args.checkpoint else output_dir / "checkpoint_best.pt"

    if args.summary_only:
        if args.no_summary:
            raise SystemExit("--summary-only and --no-summary cannot be used together")
        summary_csv = Path(args.summary_csv) if args.summary_csv else output_dir / "spike_retiming_summary.csv"
        report_md = Path(args.report_md) if args.report_md else output_dir / "spike_retiming_report.md"
        summary_plot = Path(args.summary_plot) if args.summary_plot else output_dir / "spike_retiming_summary.png"
        write_retiming_summary(output_dir, summary_csv, report_md, summary_plot)
        print(f"wrote retiming summary to {summary_csv}, {report_md}, {summary_plot}")
        return

    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    device = _device(cfg, args.device)

    loader_cfg = cfg.setdefault("dataset", {}).setdefault("loader", {})
    loader_cfg["eval_batch_size"] = int(args.attack_batch_size)
    loader_cfg["batch_size"] = int(args.attack_batch_size)
    loader_cfg["num_workers"] = int(args.num_workers)
    loader_cfg["pin_memory"] = bool(device.type == "cuda")
    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), input_channels=loaders.input_channels, num_classes=loaders.num_classes).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))

    budget_value = args.shift_window if args.budget_value is None else args.budget_value
    budgets = PAPER_BUDGETS if args.paper_budgets else ((args.budget_type, budget_value),)
    activity_root = Path(args.activity_output_dir) if args.activity_output_dir else output_dir / "retiming_activity"
    for budget_type, budget_value in budgets:
        max_shift = args.max_shift
        if budget_type == "binf":
            max_shift = int(budget_value)
        print(f"running retiming attack budget={budget_type}:{budget_value}, max_shift={max_shift or 'T-1'}")
        result = evaluate_spike_retiming_attack(
            model,
            loaders.test,
            device,
            output_dir,
            budget_type=budget_type,
            budget_value=int(budget_value),
            max_shift=max_shift,
            steps=args.steps,
            alpha_phi=args.alpha_phi,
            temperature=args.temperature,
            lambda_occupancy=args.lambda_occupancy,
            lambda_budget=args.lambda_budget,
            max_attacked=args.max_attacked,
            random_start=args.random_start,
            targeted=args.targeted,
            target_label=args.target_label,
            resume=not args.restart,
            activity_config=RetimingActivityConfig(
                output_dir=activity_root,
                layers=args.activity_layers,
                successful_samples=args.activity_successes,
                neurons=args.activity_neurons,
                phase_bins=args.phase_bins,
                current_atol=args.activity_current_atol,
                seed=seed,
                resume=not args.restart,
            ) if args.record_activity else None,
        )
        print(f"clean accuracy observed: {result.clean_accuracy:.4f}")
        print(f"attacked clean-correct samples: {result.attacked}")
        print(f"fooling rate: {result.fooling_rate:.4f}")
        print(f"adversarial accuracy on attacked samples: {result.adversarial_accuracy:.4f}")
        print(f"mean moved spikes: {result.mean_moved_spikes:.2f}")
        print(f"mean l1 shift: {result.mean_l1_shift:.2f}")
        if args.record_activity:
            print(f"retiming activity: {activity_root}")
    print(f"wrote retiming attack results to {output_dir}")

    if not args.no_summary:
        summary_csv = Path(args.summary_csv) if args.summary_csv else output_dir / "spike_retiming_summary.csv"
        report_md = Path(args.report_md) if args.report_md else output_dir / "spike_retiming_report.md"
        summary_plot = Path(args.summary_plot) if args.summary_plot else output_dir / "spike_retiming_summary.png"
        write_retiming_summary(output_dir, summary_csv, report_md, summary_plot)
        print(f"wrote retiming summary to {summary_csv}, {report_md}, {summary_plot}")


def write_retiming_summary(result_dir: Path, summary_csv: Path, report_md: Path, plot_path: Path) -> None:
    rows = _load_summary_rows(result_dir)
    if not rows:
        raise SystemExit(f"No spike_retiming_attack_*.json files found in {result_dir}")
    _write_summary_csv(summary_csv, rows)
    _write_summary_plot(plot_path, rows)
    _write_summary_report(report_md, result_dir, rows, summary_csv, plot_path)


def _load_summary_rows(result_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = sorted(result_dir.glob("spike_retiming_attack_*.json"))
    official_paths = [path for path in paths if path.name.startswith("spike_retiming_attack_official_")]
    for path in official_paths or paths:
        meta = _metadata_from_filename(path.name)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        budget_type = str(data.get("budget_type", meta["budget_type"]))
        budget_value = int(data.get("budget_value", meta["budget_value"]))
        max_shift = int(data.get("max_shift", meta["max_shift"]))
        steps = int(data.get("steps", meta["steps"]))
        rows.append(
            {
                "file": path.name,
                "budget_type": budget_type,
                "budget_value": budget_value,
                "max_shift": max_shift,
                "steps": steps,
                "max_attacked": int(meta["max_attacked"]),
                "attacked": int(data.get("attacked", 0)),
                "success": int(data.get("success", 0)),
                "clean_accuracy": float(data.get("clean_accuracy", 0.0)),
                "fooling_rate": float(data.get("fooling_rate", 0.0)),
                "adversarial_accuracy": float(data.get("adversarial_accuracy", 0.0)),
                "mean_frame_l0": float(data.get("mean_frame_l0", 0.0)),
                "mean_moved_spikes": float(data.get("mean_moved_spikes", 0.0)),
                "mean_l1_shift": float(data.get("mean_l1_shift", 0.0)),
            }
        )
    return sorted(rows, key=_sort_summary_key)


def _metadata_from_filename(name: str) -> dict[str, int | str]:
    match = RETIMING_RE.match(name)
    if match:
        return {
            "budget_type": match.group("budget"),
            "budget_value": int(match.group("value")),
            "max_shift": int(match.group("max_shift")),
            "steps": int(match.group("steps")),
            "max_attacked": int(match.group("n")),
        }
    legacy = LEGACY_RE.match(name)
    if legacy:
        max_shift = int(legacy.group("max_shift"))
        return {
            "budget_type": "binf",
            "budget_value": max_shift,
            "max_shift": max_shift,
            "steps": int(legacy.group("steps")),
            "max_attacked": int(legacy.group("n")),
        }
    raise ValueError(f"Unrecognized retiming attack filename: {name}")


def _sort_summary_key(row: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        BUDGET_ORDER.get(str(row["budget_type"]), 99),
        int(row["budget_value"]),
        int(row["steps"]),
        int(row["max_attacked"]),
    )


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "budget_type",
        "budget_value",
        "max_shift",
        "steps",
        "max_attacked",
        "attacked",
        "success",
        "clean_accuracy",
        "fooling_rate",
        "adversarial_accuracy",
        "mean_frame_l0",
        "mean_moved_spikes",
        "mean_l1_shift",
        "file",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_plot(path: Path, rows: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [_summary_label(row) for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(3, 1, figsize=(max(8, len(rows) * 0.75), 8), sharex=True)
    _bar(axes[0], x, [float(row["fooling_rate"]) for row in rows], "fooling rate", 0.0, 1.0)
    _bar(axes[1], x, [float(row["mean_moved_spikes"]) for row in rows], "mean moved spikes")
    _bar(axes[2], x, [float(row["mean_l1_shift"]) for row in rows], "mean L1 shift")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _bar(ax: Any, x: list[int], values: list[float], ylabel: str, ymin: float | None = None, ymax: float | None = None) -> None:
    ax.bar(x, values, color="#3a6ea5")
    ax.set_ylabel(ylabel)
    if ymin is not None or ymax is not None:
        ax.set_ylim(ymin, ymax)
    ax.grid(True, axis="y", alpha=0.25)


def _write_summary_report(report_path: Path, result_dir: Path, rows: list[dict[str, Any]], summary_csv: Path, plot_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Spike Retiming Attack Report: {result_dir.name}",
        "",
        "## Summary",
        "",
        "| Budget | Max shift | Steps | Attacked | Success | Fooling rate | Adv acc | Mean moved | Mean L1 shift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {_summary_label(row)} | {int(row['max_shift'])} | {int(row['steps'])} | {int(row['attacked'])} | "
            f"{int(row['success'])} | {float(row['fooling_rate']):.4f} | "
            f"{float(row['adversarial_accuracy']):.4f} | {float(row['mean_moved_spikes']):.2f} | "
            f"{float(row['mean_l1_shift']):.2f} |"
        )
    lines.extend(
        [
            "",
            "## Plot",
            "",
            f"![spike retiming summary]({plot_path.name})",
            "",
            "## Artifacts",
            "",
            f"- `{summary_csv.name}`",
            f"- `{plot_path.name}`",
            "- Raw `spike_retiming_attack_*.json` and `.csv` files are kept for per-sample inspection.",
            "",
            "Notes: `Binf` is the per-spike jitter cap, `B1` is the aggregate absolute timing shift cap, and `B0` is the moved-spike count cap.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _summary_label(row: dict[str, Any]) -> str:
    return f"{row['budget_type']}{int(row['budget_value'])}"


if __name__ == "__main__":
    main()
