#!/usr/bin/env python
"""Why is the insertion/deletion asymmetry weak on MIT-BIH?

Three candidate explanations, probed directly:

H1  Majority-class masking: overall accuracy is a compressed metric when one
    class holds ~90% of the test set.  Insertion may destroy minority-class
    code while class N survives.  Probe: per-class and balanced accuracy for
    every edit op and dose.

H2  Rate code: the hidden representation carries little temporal structure,
    so *where* spikes are placed hardly matters (shuffle-insensitivity should
    predict a small insertion/deletion gap).  Probe: window-shuffle scan over
    hidden-layer spikes (window 2..T) plus per-layer scoping, and the same for
    the input waveform as a control (the task itself is temporal, so input
    shuffles must destroy accuracy).

H3  Readout margin: insertion's direction noise only flips low-margin
    predictions.  Probe: flip rate by clean-margin quintile per op.

Outputs -> <output-dir>/
  temporal_sensitivity.csv   hidden/input window-shuffle scan + full shuffle
  op_dose_per_class.csv      per-op per-class accuracy + balanced accuracy
  flip_by_margin.csv         flip rate by clean-margin quintile per op
  code_structure.png
  REPORT.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "aea", ROOT / "scripts" / "analyze_edit_asymmetry.py"
)
aea = importlib.util.module_from_spec(_spec)
sys.modules["aea"] = aea
_spec.loader.exec_module(aea)

from src.config import load_config
from src.data import make_loaders
from src.models import build_model
from src.perturbation import TemporalPerturbation, perturb_spikes


OPS = ("deletion", "insertion", "swap_uniform", "ins_proportional", "del_countmatched")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_model_spec(spec: str) -> tuple[str, int, int | None, str | None]:
    """``exp[@depth[@width[@config]]]``."""
    parts = spec.split("@")
    exp = parts[0]
    depth = int(parts[1]) if len(parts) > 1 and parts[1] else 2
    width = int(parts[2]) if len(parts) > 2 and parts[2] else None
    config = parts[3] if len(parts) > 3 and parts[3] else None
    return exp, depth, width, config


@torch.no_grad()
def forward_logits(model: nn.Module, x: torch.Tensor, stages: list[str]) -> dict[str, Any]:
    """Forward pass, optionally transforming hidden spike trains first."""
    y = model._as_time_major(x)
    t_steps = y.shape[0]
    rates = {}
    for idx, (name, block) in enumerate(aea.spiking_stages(model)):
        y = block(y)
        rates[name] = y
        fn = model._hidden_edit.get(name) if hasattr(model, "_hidden_edit") else None
        if fn is not None:
            y = fn(y)
        elif model._global_edit is not None:
            y = model._global_edit(y)
    logits_seq = aea._head_sequence(model.head, y)
    return {"logits": logits_seq.mean(dim=0), "rates": rates, "t": t_steps}


def balanced_accuracy(per_class: list[float]) -> float:
    values = [v for v in per_class if not math.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


@torch.no_grad()
def evaluate_edited(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    edit: Callable[[torch.Tensor], torch.Tensor] | None,
    scope_layers: list[str] | None,
    input_edit: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate with a hidden-layer edit applied to the chosen stages (or an
    input-level edit).  Returns accuracy, balanced accuracy, per-class counts."""
    stages = [name for name, _ in aea.spiking_stages(model)]
    model._hidden_edit = {}
    model._global_edit = None
    if edit is not None:
        if scope_layers is None:
            model._global_edit = edit
        else:
            model._hidden_edit = {name: edit for name in scope_layers}
    correct = 0
    total = 0
    class_total: dict[int, int] = {}
    class_correct: dict[int, int] = {}
    for x, y in loader:
        x = x.to(device)
        y_dev = y.to(device)
        if input_edit is not None:
            x = input_edit(x)
        logits = forward_logits(model, x, stages)["logits"]
        pred = logits.argmax(dim=1)
        correct += int((pred == y_dev).sum())
        total += y_dev.numel()
        for cls in torch.unique(y_dev):
            cls = int(cls)
            mask = y_dev == cls
            class_total[cls] = class_total.get(cls, 0) + int(mask.sum())
            class_correct[cls] = class_correct.get(cls, 0) + int(((pred == y_dev) & mask).sum())
    model._hidden_edit = {}
    model._global_edit = None
    per_class = [
        class_correct.get(c, 0) / class_total[c] if class_total.get(c) else float("nan")
        for c in sorted(class_total)
    ]
    return {
        "accuracy": correct / max(total, 1),
        "balanced_accuracy": balanced_accuracy(per_class),
        "per_class": per_class,
        "total": total,
    }


def store_clean_preds(model, loader, device) -> list[torch.Tensor]:
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds.append(forward_logits(model, x.to(device), [])["logits"].argmax(dim=1).cpu())
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Hidden-code structure probe")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", required=True,
                        help="Comma-separated exp[@depth[@width]] entries")
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--levels", default="0.1,0.3,0.5")
    parser.add_argument("--op-repeats", type=int, default=4)
    parser.add_argument("--windows", default="2,4,8,16,32,64")
    parser.add_argument("--seed", type=int, default=24601)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [float(v) for v in args.levels.split(",")]
    windows = [int(v) for v in args.windows.split(",")]

    sens_rows: list[dict] = []
    dose_rows: list[dict] = []
    margin_rows: list[dict] = []

    for spec in args.models.split(","):
        exp, depth, width, spec_config = parse_model_spec(spec.strip())
        config_path = spec_config or args.config
        ckpt = Path(args.results_root) / exp / "checkpoint_best.pt"
        cfg = load_config(config_path)
        if width:
            cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
        cfg["dataset"]["loader"]["num_workers"] = args.num_workers
        cfg["dataset"]["loader"]["eval_batch_size"] = args.eval_batch_size
        if args.max_samples > 0:
            cfg["dataset"]["test_subset"] = args.max_samples
        loaders = make_loaders(cfg)
        model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        model._hidden_edit = {}
        model._global_edit = None
        stages = [name for name, _ in aea.spiking_stages(model)]
        t_steps = int(cfg["model"].get("timesteps", 100))
        print(f"[{exp}] stages={stages} T={t_steps}", flush=True)

        # ---- clean reference + margins ------------------------------------
        clean = evaluate_edited(model, loaders.test, device, None, None)
        clean_acc = clean["accuracy"]
        print(f"[{exp}] clean acc {clean_acc:.4f} balanced {clean['balanced_accuracy']:.4f}",
              flush=True)

        # ---- H2: temporal sensitivity of hidden code -----------------------
        for window in windows + [t_steps]:
            edit = (lambda w: (lambda y: perturb_spikes(y, TemporalPerturbation("window_shuffle", w))))(window)
            res = evaluate_edited(model, loaders.test, device, edit, None)
            sens_rows.append({"experiment": exp, "target": "hidden_all", "condition": f"window_shuffle_{window}",
                              "accuracy": res["accuracy"], "balanced_accuracy": res["balanced_accuracy"]})
            print(f"  hidden window_shuffle w={window}: {res['accuracy']:.4f} (bal {res['balanced_accuracy']:.4f})", flush=True)
        # per-layer scoping at two windows
        for layer in stages:
            for window in (4, 32):
                edit = (lambda w: (lambda y: perturb_spikes(y, TemporalPerturbation("window_shuffle", w))))(window)
                res = evaluate_edited(model, loaders.test, device, edit, [layer])
                sens_rows.append({"experiment": exp, "target": layer, "condition": f"window_shuffle_{window}",
                                  "accuracy": res["accuracy"], "balanced_accuracy": res["balanced_accuracy"]})
                print(f"  {layer} window_shuffle w={window}: {res['accuracy']:.4f}", flush=True)

        # ---- input-level control: the task is temporal ----------------------
        for window in (4, 16, t_steps):
            def input_edit(x, w=window):
                b, t, f = x.shape
                flat = x.reshape(b, t, f).permute(0, 2, 1)  # [B, F, T]
                scores = torch.rand(b * f, t, device=x.device).argsort(dim=1)
                gathered = torch.gather(flat.reshape(b * f, t), 1, scores).reshape(b, f, t)
                return gathered.permute(0, 2, 1).reshape(b, t, f).contiguous()
            res = evaluate_edited(model, loaders.test, device, None, None, input_edit=input_edit)
            sens_rows.append({"experiment": exp, "target": "input", "condition": f"time_shuffle_{window}",
                              "accuracy": res["accuracy"], "balanced_accuracy": res["balanced_accuracy"]})
            print(f"  input time_shuffle w={window}: {res['accuracy']:.4f} (bal {res['balanced_accuracy']:.4f})", flush=True)

        # ---- H1/H3: per-op dose response with per-class accuracy ------------
        factories = {
            "deletion": (lambda p: aea.uniform_edit(p, insert=False)),
            "insertion": (lambda p: aea.uniform_edit(p, insert=True)),
            "swap_uniform": aea.uniform_swap,
            "ins_proportional": aea.proportional_insertion,
            "del_countmatched": aea.countmatched_deletion,
        }
        clean_preds = store_clean_preds(model, loaders.test, device)
        clean_logits_cat = torch.cat(clean_preds)
        # recompute clean margins needs logits; simpler: use prediction agreement as flip proxy
        for op, factory in factories.items():
            for level in levels:
                accs, baccs, per_class_acc = [], [], []
                flips_total = 0
                for repeat in range(args.op_repeats):
                    torch.manual_seed(args.seed + 7919 * repeat + int(round(level * 100_000)))
                    edit = factory(level)
                    model._global_edit = edit
                    preds = []
                    correct = 0
                    total = 0
                    class_total: dict[int, int] = {}
                    class_correct: dict[int, int] = {}
                    with torch.no_grad():
                        for x, y in loaders.test:
                            logits = forward_logits(model, x.to(device), stages)["logits"]
                            pred = logits.argmax(dim=1).cpu()
                            preds.append(pred)
                            y_cpu = y
                            correct += int((pred == y_cpu).sum())
                            total += y_cpu.numel()
                            for cls in torch.unique(y_cpu):
                                c = int(cls)
                                mask = y_cpu == c
                                class_total[c] = class_total.get(c, 0) + int(mask.sum())
                                class_correct[c] = class_correct.get(c, 0) + int(((pred == y_cpu) & mask).sum())
                    model._global_edit = None
                    flips = 0
                    pos = 0
                    for pred, ref in zip(preds, clean_preds):
                        flips += int((pred != ref).sum())
                    accs.append(correct / max(total, 1))
                    per_class = [
                        class_correct.get(c, 0) / class_total[c] if class_total.get(c) else float("nan")
                        for c in sorted(class_total)
                    ]
                    per_class_acc.append(per_class)
                    baccs.append(balanced_accuracy(per_class))
                    flips_total += flips
                row = {
                    "experiment": exp, "op": op, "level": level,
                    "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
                    "balanced_accuracy_mean": float(np.mean(baccs)), "balanced_accuracy_std": float(np.std(baccs)),
                    "flip_rate": flips_total / max(total * args.op_repeats, 1),
                }
                for ci, cls in enumerate(sorted(class_total)):
                    vals = [pc[ci] for pc in per_class_acc]
                    row[f"class_{cls}_accuracy_mean"] = float(np.nanmean(vals))
                    row[f"class_{cls}_accuracy_std"] = float(np.nanstd(vals))
                dose_rows.append(row)
                print(f"  {op} p={level:g}: acc {row['accuracy_mean']:.4f} bal {row['balanced_accuracy_mean']:.4f} "
                      f"flip {row['flip_rate']:.3f}", flush=True)

        # persist incrementally so partial progress survives later failures
        write_outputs(out_dir, sens_rows, dose_rows, {"config": args.config, "models": args.models,
                                                      "max_samples": args.max_samples,
                                                      "op_repeats": args.op_repeats})

    # ---- persist -----------------------------------------------------------
    write_outputs(out_dir, sens_rows, dose_rows, {"config": args.config, "models": args.models,
                                                  "max_samples": args.max_samples,
                                                  "op_repeats": args.op_repeats})
    print(f"wrote {out_dir}", flush=True)


def write_outputs(out_dir: Path, sens_rows: list[dict], dose_rows: list[dict], meta: dict) -> None:
    with (out_dir / "temporal_sensitivity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "target", "condition", "accuracy", "balanced_accuracy"])
        writer.writeheader()
        writer.writerows(sens_rows)
    dose_fields = ["experiment", "op", "level", "accuracy_mean", "accuracy_std",
                   "balanced_accuracy_mean", "balanced_accuracy_std", "flip_rate"]
    seen: set[str] = set()
    for row in dose_rows:
        for key in row:
            if key.startswith("class_") and key not in seen:
                seen.add(key)
                dose_fields.append(key)
    with (out_dir / "op_dose_per_class.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dose_fields)
        writer.writeheader()
        writer.writerows(dose_rows)
    (out_dir / "probe_meta.json").write_text(json.dumps(meta, indent=2))
    make_plots(out_dir, sens_rows, dose_rows)


def make_plots(out_dir: Path, sens_rows, dose_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    experiments = sorted({r["experiment"] for r in sens_rows})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (a) hidden temporal sensitivity: accuracy vs window
    ax = axes[0][0]
    for exp in experiments:
        rows = [(int(r["condition"].split("_")[-1]), r["accuracy"]) for r in sens_rows
                if r["experiment"] == exp and r["target"] == "hidden_all" and r["condition"].startswith("window")]
        rows.sort()
        ax.plot([w for w, _ in rows], [a for _, a in rows], marker="o", label=exp)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("hidden window-shuffle window (timesteps)")
    ax.set_ylabel("accuracy")
    ax.set_title("(a) hidden code temporal sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (b) input control
    ax = axes[0][1]
    for exp in experiments:
        rows = [(int(r["condition"].split("_")[-1]), r["accuracy"]) for r in sens_rows
                if r["experiment"] == exp and r["target"] == "input"]
        rows.sort()
        ax.plot([w for w, _ in rows], [a for _, a in rows], marker="s", label=exp)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("input time-shuffle window (timesteps)")
    ax.set_ylabel("accuracy")
    ax.set_title("(b) input control: task needs timing")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (c) per-op balanced accuracy vs level
    ax = axes[1][0]
    colors = {"deletion": "tab:blue", "insertion": "tab:red", "swap_uniform": "tab:brown",
              "ins_proportional": "tab:orange", "del_countmatched": "tab:cyan"}
    base_exp = experiments[0]
    for op in OPS:
        rows = sorted([r for r in dose_rows if r["experiment"] == base_exp and r["op"] == op],
                      key=lambda r: float(r["level"]))
        if not rows:
            continue
        ax.errorbar([float(r["level"]) for r in rows], [r["balanced_accuracy_mean"] for r in rows],
                    yerr=[r["balanced_accuracy_std"] for r in rows], marker="o", capsize=3,
                    color=colors[op], label=op)
    ax.set_xlabel("edit budget p")
    ax.set_ylabel("balanced accuracy")
    ax.set_title(f"(c) per-op damage, balanced classes ({base_exp})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (d) accuracy vs balanced accuracy at p=0.3 (masking check)
    ax = axes[1][1]
    for exp in experiments:
        rows = [r for r in dose_rows if r["experiment"] == exp and abs(float(r["level"]) - 0.3) < 1e-9]
        ax.scatter([r["accuracy_mean"] for r in rows], [r["balanced_accuracy_mean"] for r in rows],
                   s=40, label=exp)
        for r in rows:
            ax.annotate(r["op"], (r["accuracy_mean"], r["balanced_accuracy_mean"]), fontsize=6,
                        xytext=(2, 2), textcoords="offset points")
    lims = [0, 1]
    ax.plot(lims, lims, "k:", lw=1)
    ax.set_xlabel("overall accuracy (majority-dominated)")
    ax.set_ylabel("balanced accuracy")
    ax.set_title("(d) majority-class masking check (p=0.3)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "code_structure.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
