#!/usr/bin/env python
"""Rate-proportional move (swap_proportional) on the 14 feedforward rate-coded families.

Fills the gap in the poster mechanism figure (p_mech_E), where the rate-proportional move
was only available for 3 SHD models (results/<exp>/gain_swap_mitigation/). Settings mirror
the five-op asymmetry sweep (scripts/run_asymmetry_sweep.py -> analyze_edit_asymmetry.py):
same checkpoint, same test subset / eval batch, edits at every spiking stage (scope "all"),
same per-condition seed (seed + 7919 * repeat + round(level * 1e5), seed 12345).
The op itself is `proportional_swap` from scripts/run_gain_swap_mitigation.py (delete
round(p*N) rate-proportionally, re-insert the same count rate-proportionally into
originally empty bins), so the 3 SHD numbers are the same op.

Deletion is re-run as a consistency check against the sweep's numbers.
Records overall and class-balanced accuracy (the two imbalanced families are scored
balanced in the figure) plus the last-layer centered cosine vs clean.

Outputs: results/proportional_move_sweep/per_model/<exp>.csv  (one row per op/level/repeat)
         results/proportional_move_sweep/summary.csv          (--summarize-only rebuilds)
Usage:   python scripts/run_proportional_move_sweep.py --models shd_matched_lif_mlp
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


aea = _load("aea", ROOT / "scripts" / "analyze_edit_asymmetry.py")
gsm = _load("run_gain_swap_mitigation", ROOT / "scripts" / "run_gain_swap_mitigation.py")
ras = _load("run_asymmetry_sweep", ROOT / "scripts" / "run_asymmetry_sweep.py")

from src.config import load_config  # noqa: E402
from src.data import make_loaders  # noqa: E402
from src.models import build_model  # noqa: E402

# experiment, chance, scored balanced (same list and order as make_poster_figures.HOLDS)
FAMILIES = [
    ("shd_matched_lif_mlp", 0.05, False),
    ("ssc_matched_lif_mlp", 1 / 35, False),
    ("shd_matched_brf_mlp", 0.05, False),
    ("ssc_matched_brf_mlp", 1 / 35, False),
    ("har_matched_lif_mlp", 1 / 6, False),
    ("gasdrift_matched_lif_mlp", 1 / 6, False),
    ("dvsgesture_matched_lif_mlp", 1 / 11, False),
    ("dvslip_matched_lif_mlp", 1 / 100, False),
    ("hydraulic_cooler_matched_lif_mlp", 1 / 3, False),
    ("hydraulic_leak_matched_lif_mlp", 1 / 3, False),
    ("hydraulic_stable_matched_lif_mlp", 0.5, False),
    ("hydraulic_accum_matched_lif_mlp", 0.25, False),
    ("hydraulic_valve_matched_lif_mlp_balanced", 0.25, True),
    ("mitbih_matched_lif_mlp_balanced", 0.25, True),
]
OPS = {
    "swap_proportional": gsm.proportional_swap,
    "deletion": aea.EDIT_FACTORIES["deletion"],
}
OUT = ROOT / "results" / "proportional_move_sweep"
FIELDS = ["experiment", "op", "level", "repeat", "num_samples", "accuracy", "balanced_accuracy",
          "cosine_centered", "clean_accuracy", "clean_balanced_accuracy"]


def balanced(pred: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    accs = [float((pred[labels == c] == c).float().mean()) for c in range(num_classes)
            if (labels == c).any()]
    return float(np.mean(accs))


def centered_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1).clamp_min(1e-12) * b.norm(dim=1).clamp_min(1e-12))


def run_model(exp: str, args) -> None:
    settings = ras.experiment_settings(exp)
    cfg = load_config(ROOT / "config" / f"{exp}.yaml")
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    if settings["max_samples"]:
        cfg["dataset"]["test_subset"] = settings["max_samples"]
    if settings["eval_batch"]:
        cfg["dataset"]["loader"]["eval_batch_size"] = settings["eval_batch"]
    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
    state = torch.load(ROOT / "results" / exp / "checkpoint_best.pt", map_location="cpu",
                       weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval()
    stages = [n for n, _ in aea.spiking_stages(model)]
    last = stages[-1]

    with torch.no_grad():
        clean_logits, clean_rbar, labels = [], [], []
        for x, y in loaders.test:
            out = aea.forward_collect(model, x, {}, stages)
            clean_logits.append(out["logits"].cpu())
            clean_rbar.append(out["rates_post"][last].cpu())
            labels.append(y)
    clean_logits, clean_rbar, labels = torch.cat(clean_logits), torch.cat(clean_rbar), torch.cat(labels)
    nc = clean_logits.shape[1]
    clean_pred = clean_logits.argmax(1)
    clean_acc = float((clean_pred == labels).float().mean())
    clean_bal = balanced(clean_pred, labels, nc)
    print(f"[{exp}] clean acc {clean_acc:.4f} balanced {clean_bal:.4f} on {labels.numel()} samples",
          flush=True)

    rows = []
    for op in args.ops:
        for level in args.levels:
            for repeat in range(args.repeats):
                t0 = time.time()
                torch.manual_seed(args.seed + 7919 * repeat + int(round(level * 100_000)))
                edit = OPS[op](level)
                edits = {name: edit for name in stages}
                preds, cos = [], []
                pos = 0
                with torch.no_grad():
                    for x, y in loaders.test:
                        out = aea.forward_collect(model, x, edits, stages)
                        n = y.numel()
                        preds.append(out["logits"].cpu().argmax(1))
                        cos.append(centered_cos(out["rates_post"][last].cpu(), clean_rbar[pos:pos + n]))
                        pos += n
                pred = torch.cat(preds)
                row = {"experiment": exp, "op": op, "level": level, "repeat": repeat,
                       "num_samples": labels.numel(),
                       "accuracy": float((pred == labels).float().mean()),
                       "balanced_accuracy": balanced(pred, labels, nc),
                       "cosine_centered": float(torch.cat(cos).mean()),
                       "clean_accuracy": clean_acc, "clean_balanced_accuracy": clean_bal}
                rows.append(row)
                print(f"[{exp} {op} p={level:g} rep{repeat}] acc={row['accuracy']:.4f} "
                      f"bal={row['balanced_accuracy']:.4f} cos_c={row['cosine_centered']:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    path = OUT / "per_model" / f"{exp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def summarize() -> None:
    sweep = {}
    for r in csv.DictReader(open(ROOT / "results" / "asymmetry_sweep_summary" / "all_experiments_scope_all.csv")):
        if r["scope"] == "all":
            sweep[(r["experiment"], r["op"], round(float(r["level"]), 4))] = float(r["accuracy_mean"])
    rows = []
    for exp, chance, bal in FAMILIES:
        path = OUT / "per_model" / f"{exp}.csv"
        if not path.exists():
            print(f"[missing] {exp}")
            continue
        per = list(csv.DictReader(path.open()))
        key = "balanced_accuracy" if bal else "accuracy"
        for op, level in sorted({(r["op"], float(r["level"])) for r in per}):
            sel = [r for r in per if r["op"] == op and float(r["level"]) == level]
            acc = st.mean(float(r[key]) for r in sel)
            clean = float(sel[0]["clean_balanced_accuracy" if bal else "clean_accuracy"])
            rows.append({
                "experiment": exp, "op": op, "level": level, "repeats": len(sel), "scored": key,
                "chance": chance, "clean": clean, "accuracy_mean": acc,
                "accuracy_std": float(np.std([float(r[key]) for r in sel])),
                "relative_accuracy": (acc - chance) / (clean - chance),
                "cosine_centered_mean": st.mean(float(r["cosine_centered"]) for r in sel),
                "overall_accuracy_mean": st.mean(float(r["accuracy"]) for r in sel),
                "sweep_overall_accuracy": sweep.get((exp, op, round(level, 4)), ""),
            })
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / 'summary.csv'} ({len(rows)} rows)")
    for r in rows:
        if r["level"] == 0.5:
            chk = (f" sweep={r['sweep_overall_accuracy']:.4f}" if r["sweep_overall_accuracy"] != "" else "")
            print(f"{r['experiment']:42s} {r['op']:18s} rel={r['relative_accuracy']:.3f} "
                  f"overall={r['overall_accuracy_mean']:.4f}{chk}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[f[0] for f in FAMILIES])
    p.add_argument("--ops", nargs="*", default=list(OPS))
    p.add_argument("--levels", nargs="*", type=float, default=[0.1, 0.3, 0.5])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if not args.summarize_only:
        torch.set_num_threads(args.threads)
        for exp in args.models:
            run_model(exp, args)
    summarize()


if __name__ == "__main__":
    main()
