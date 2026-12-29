#!/usr/bin/env python
"""What do the closed-form edit equations predict?

For one layer with M neurons, T steps, per-sample rates r_i and mean <r>, with
K = round(p N) edits on that layer's spike train:
  deletion   r_i' = r_i (1 - K/N) + eps,  eps hypergeometric
  insertion  r_i' = r_i + (K/E)(1 - r_i) + eps,  E = empty bins
             (K/E)(1 - r_i) = p <r> (1 - r_i) / (1 - <r>)

Per model (MLPs, uniform deletion and insertion):
  check       equation mean and variance against simulated edits of clean trains
  last        edit of the last hidden layer only: centered cosine and accuracy
              predicted from clean activity, against the simulated edit
  all         edits of every hidden layer: simulated cosine and accuracy, plus
              the clean-activity single-layer cosine c_l of every layer (for
              composing across depth) and a propagation of the equation's mean
              without noise (each bin replaced by its expected value)

Outputs -> results/edit_equation/per_model/<experiment>.json
--summarize-only -> results/edit_equation/{conditions.csv, scores.csv, REPORT.md}
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_edit_asymmetry import (  # noqa: E402
    budget_k, forward_collect, head_parameters, spiking_stages, uniform_edit,
)
from src.config import load_config  # noqa: E402
from src.data import make_loaders  # noqa: E402
from src.models import build_model  # noqa: E402

OUT_DIR = ROOT / "results" / "edit_equation"
FAMILIES = ["shd", "har", "gasdrift", "dvslip", "hydraulic_accum", "hydraulic_cooler",
            "hydraulic_leak", "hydraulic_stable"]
MODELS = [f"{f}_matched_lif_mlp{s}" for f in FAMILIES for s in ("", "_w512_d3", "_w512_d4")]
OPS = ("deletion", "insertion")
LEVELS = (0.1, 0.3, 0.5)
LAW_X0, LAW_W = 1.1130, 0.8433  # results/cosine_accuracy_law/fit_parameters.csv


def moments(y: torch.Tensor, op: str, level: float):
    """Equation mean and variance of per-sample rates for one edit of train y [T,B,M]."""
    t = y.shape[0]
    n = y.sum(0).double()                      # [B, M]
    total = n.sum(1, keepdim=True)             # N
    k = budget_k(total, level).double()
    if op == "deletion":
        pool, own = total, n                   # draw K of N spikes
        sign = -1.0
    else:
        pool, own = t * n.shape[1] - total, t - n   # draw K of E empty bins
        sign = 1.0
    pool = pool.clamp_min(1.0)
    k = torch.minimum(k, pool)
    q = own / pool
    mean = (n + sign * k * q) / t
    var = k * q * (1 - q) * ((pool - k) / (pool - 1).clamp_min(1.0)) / t**2
    return mean, var


def expected_train(op: str, level: float):
    """Each bin replaced by its expected value under the edit (no sampling noise)."""
    def fn(y: torch.Tensor) -> torch.Tensor:
        spikes = (y != 0).to(y.dtype)
        total = spikes.sum(dim=(0, 2), keepdim=True)
        k = budget_k(total, level).to(y.dtype)
        if op == "deletion":
            return y * (1 - k / total.clamp_min(1))
        empty = (spikes.shape[0] * spikes.shape[2] - total).clamp_min(1)
        return y + (1 - spikes) * torch.minimum(k / empty, torch.ones_like(k))
    return fn


def centered_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


@torch.no_grad()
def clean_trains(model, x):
    """Spike train [T,B,M] of every hidden layer in a clean pass."""
    y = model._as_time_major(x)
    trains = []
    for _, block in spiking_stages(model):
        y = block(y)
        trains.append(y)
    return trains


def analyze(exp: str, max_samples: int, repeats: int) -> None:
    meta = json.loads((ROOT / "results" / exp / "asymmetry_analysis_sweep" / "asymmetry_meta.json").read_text())
    cfg = load_config(meta["config"])
    m = re.search(r"_w(\d+)_d(\d+)$", exp)
    if m:
        cfg["model"]["hidden_layers"] = [int(m[1])] * int(m[2])
    cfg["dataset"]["loader"]["num_workers"] = 2
    cfg["dataset"]["test_subset"] = max_samples
    cfg["dataset"]["loader"]["eval_batch_size"] = 100
    loaders = make_loaders(cfg)
    model = build_model(cfg["model"], loaders.input_channels, loaders.num_classes)
    state = torch.load(meta["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval()
    stages = [n for n, _ in spiking_stages(model)]
    last = stages[-1]
    w, b = head_parameters(model)

    sums: dict = {}
    n_samples = 0

    def add(key, value):
        sums[key] = sums.get(key, 0.0) + float(value)

    gen = torch.Generator().manual_seed(0)
    for bi, (x, labels) in enumerate(loaders.test):
        trains = clean_trains(model, x)
        clean = trains[-1].mean(0)
        n_b = len(labels)
        n_samples += n_b
        add(("clean",), ((clean @ w.T + b).argmax(1) == labels).sum())
        for op in OPS:
            for level in LEVELS:
                key = (op, level)
                for li, y in enumerate(trains):
                    mean, var = moments(y, op, level)
                    r = y.mean(0).double()
                    # single-layer cosine of this layer, from the equation + one noise draw
                    noise = torch.randn(mean.shape, generator=gen, dtype=torch.float64) * var.sqrt()
                    add(key + ("c_layer", li), centered_cos(mean + noise, r).sum())
                    add(key + ("c_layer_mean_only", li), centered_cos(mean, r).sum())
                for rep in range(repeats):
                    torch.manual_seed(1000 * bi + 10 * rep + int(level * 100))
                    # check the equation on the last layer's clean train
                    edited = uniform_edit(level, insert=op == "insertion")(trains[-1]).mean(0).double()
                    mean, var = moments(trains[-1], op, level)
                    dm = mean - trains[-1].mean(0)
                    de = edited - trains[-1].mean(0)
                    for name, v in (("sxy", dm * de), ("sx", dm), ("sy", de), ("sxx", dm * dm),
                                    ("syy", de * de)):
                        add(key + (name,), v.sum() / repeats)
                    add(key + ("count",), dm.numel() / repeats)
                    add(key + ("resid2",), ((edited - mean) ** 2).sum() / repeats)
                    add(key + ("var",), var.sum() / repeats)
                    # last layer only: simulated vs equation + Gaussian noise
                    noise = torch.randn(mean.shape, generator=gen, dtype=torch.float64) * var.sqrt()
                    for tag, rates in (("last_sim", edited.float()), ("last_eq", (mean + noise).float())):
                        add(key + (tag, "cos"), centered_cos(rates, clean).sum() / repeats)
                        add(key + (tag, "acc"), ((rates @ w.T + b).argmax(1) == labels).sum() / repeats)
                    # every layer
                    sim = forward_collect(model, x, {s: uniform_edit(level, insert=op == "insertion")
                                                     for s in stages}, stages)
                    add(key + ("all_sim", "cos"), centered_cos(sim["rates_post"][last], clean).sum() / repeats)
                    add(key + ("all_sim", "acc"), (sim["logits"].argmax(1) == labels).sum() / repeats)
                mp = forward_collect(model, x, {s: expected_train(op, level) for s in stages}, stages)
                add(key + ("all_mean", "cos"), centered_cos(mp["rates_post"][last], clean).sum())
                add(key + ("all_mean", "acc"), (mp["logits"].argmax(1) == labels).sum())
        print(f"{exp}: {n_samples} samples", flush=True)

    clean_acc = sums[("clean",)] / n_samples
    chance = 1.0 / loaders.num_classes
    rows = []
    for op in OPS:
        for level in LEVELS:
            g = lambda *k: sums[(op, level) + k]
            cnt = g("count")
            cov = g("sxy") / cnt - g("sx") / cnt * g("sy") / cnt
            vx = g("sxx") / cnt - (g("sx") / cnt) ** 2
            vy = g("syy") / cnt - (g("sy") / cnt) ** 2
            row = dict(experiment=exp, op=op, level=level, depth=len(stages), samples=n_samples,
                       clean=clean_acc, chance=chance,
                       mean_slope=cov / vx, mean_r=cov / np.sqrt(vx * vy),
                       var_ratio=g("resid2") / g("var"),
                       c_layers=[g("c_layer", i) / n_samples for i in range(len(stages))],
                       c_layers_mean_only=[g("c_layer_mean_only", i) / n_samples for i in range(len(stages))])
            for tag in ("last_sim", "last_eq", "all_sim", "all_mean"):
                row[tag + "_cos"] = g(tag, "cos") / n_samples
                row[tag + "_acc"] = g(tag, "acc") / n_samples
            rows.append(row)
    out = OUT_DIR / "per_model"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{exp}.json").write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def compose(c_layers, g: float) -> float:
    """Noise-to-signal 1/c^2 - 1 adds over layers, each earlier layer weighted by g per step."""
    n = len(c_layers)
    q = sum(g ** (n - 1 - i) * (1.0 / max(c, 1e-3) ** 2 - 1.0) for i, c in enumerate(c_layers))
    return 1.0 / np.sqrt(1.0 + q)


def law(c: np.ndarray) -> np.ndarray:
    from scipy.stats import norm
    c = np.clip(c, -0.9995, 0.9995)
    return norm.cdf((c / np.sqrt(1 - c**2) - LAW_X0) / LAW_W)


def agreement(pred, true) -> dict:
    pred, true = np.asarray(pred), np.asarray(true)
    return dict(n=len(true), r=float(np.corrcoef(pred, true)[0, 1]),
                mae=float(np.mean(np.abs(pred - true))), bias=float(np.mean(pred - true)))


def summarize() -> None:
    from scipy.optimize import minimize_scalar
    rows = [r for f in sorted((OUT_DIR / "per_model").glob("*.json")) for r in json.loads(f.read_text())]
    # models within 5 points of chance carry no relative accuracy
    rows = [r for r in rows if r["clean"] - r["chance"] >= 0.05]
    rel = lambda r, a: float(np.clip((a - r["chance"]) / (r["clean"] - r["chance"]), -0.5, 1.5))

    fit = [r for r in rows if r["depth"] == 2]
    loss = lambda lg: np.mean([(compose(r["c_layers"], np.exp(lg)) - r["all_sim_cos"]) ** 2 for r in fit])
    g_fit = float(np.exp(minimize_scalar(loss, bounds=(-4, 4), method="bounded").x))

    for r in rows:
        r["cos_last_layer_only"] = r["c_layers"][-1]
        r["cos_compose"] = compose(r["c_layers"], 1.0)
        r["cos_compose_fit"] = compose(r["c_layers"], g_fit)
        r["rel_sim"] = rel(r, r["all_sim_acc"])
        r["rel_mean_prop"] = rel(r, r["all_mean_acc"])
        for k in ("cos_last_layer_only", "cos_compose", "cos_compose_fit"):
            r["rel_from_" + k] = float(law(np.array(r[k])))
        r["rel_from_cos_sim"] = float(law(np.array(r["all_sim_cos"])))

    scores = []

    def score(task, name, subset, pred, true):
        for label, sel in subset.items():
            s = [r for r in rows if sel(r)]
            scores.append(dict(task=task, predictor=name, subset=label,
                               **agreement([pred(r) for r in s], [true(r) for r in s])))

    sets = {"all": lambda r: True, "deletion": lambda r: r["op"] == "deletion",
            "insertion": lambda r: r["op"] == "insertion",
            "depth 2": lambda r: r["depth"] == 2, "depth 3-4": lambda r: r["depth"] > 2}
    score("last-layer cosine", "equation", sets, lambda r: r["last_eq_cos"], lambda r: r["last_sim_cos"])
    score("last-layer rel. accuracy", "equation", sets, lambda r: rel(r, r["last_eq_acc"]),
          lambda r: rel(r, r["last_sim_acc"]))
    for name, key in (("last layer only", "cos_last_layer_only"), ("layers added, no fit", "cos_compose"),
                      ("layers added, g fitted at depth 2", "cos_compose_fit"),
                      ("mean propagated, no noise", "all_mean_cos")):
        score("all-layer cosine", name, sets, lambda r: r[key], lambda r: r["all_sim_cos"])
    for name, key in (("last layer only + law", "rel_from_cos_last_layer_only"),
                      ("layers added + law", "rel_from_cos_compose"),
                      ("layers added (g fitted) + law", "rel_from_cos_compose_fit"),
                      ("mean propagated, no noise", "rel_mean_prop"),
                      ("simulated cosine + law (reference)", "rel_from_cos_sim")):
        score("all-layer rel. accuracy", name, sets, lambda r: r[key], lambda r: r["rel_sim"])

    fields = [k for k in rows[0] if not k.startswith("c_layers")]
    with open(OUT_DIR / "conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(OUT_DIR / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)

    lines = ["# Edit equations: what they predict", "",
             f"{len({r['experiment'] for r in rows})} models, {len(rows)} conditions "
             f"(uniform deletion and insertion). Fitted g (depth 2 only): {g_fit:.3f}.", "",
             "## Equation against simulated edits of the same train", "",
             "| op | median slope | min r | variance ratio (median, range) |", "|---|---|---|---|"]
    for op in OPS:
        s = [r for r in rows if r["op"] == op]
        v = [r["var_ratio"] for r in s]
        lines.append(f"| {op} | {np.median([r['mean_slope'] for r in s]):.4f} | "
                     f"{min(r['mean_r'] for r in s):.3f} | {np.median(v):.3f} "
                     f"({min(v):.3f}-{max(v):.3f}) |")
    for task in dict.fromkeys(s["task"] for s in scores):
        lines += ["", f"## {task}", "", "| predictor | subset | n | r | MAE | bias |", "|---|---|---|---|---|---|"]
        lines += [f"| {s['predictor']} | {s['subset']} | {s['n']} | {s['r']:.3f} | {s['mae']:.3f} | "
                  f"{s['bias']:+.3f} |" for s in scores if s["task"] == task]
    lines += ["", "## Depth at p = 0.5 (mean over families)", "",
              "| op | depth | n | cos simulated | last layer only | layers added | g fitted | "
              "mean propagated | rel. acc simulated | layers added + law |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for op in OPS:
        for d in (2, 3, 4):
            s = [r for r in rows if r["op"] == op and r["depth"] == d and r["level"] == 0.5]
            if not s:
                continue
            mu = lambda k: np.mean([r[k] for r in s])
            lines.append(f"| {op} | {d} | {len(s)} | {mu('all_sim_cos'):.3f} | "
                         f"{mu('cos_last_layer_only'):.3f} | {mu('cos_compose'):.3f} | "
                         f"{mu('cos_compose_fit'):.3f} | {mu('all_mean_cos'):.3f} | "
                         f"{mu('rel_sim'):.3f} | {mu('rel_from_cos_compose'):.3f} |")
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="index into MODELS (Slurm array)")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if not args.summarize_only:
        names = args.models if args.index is None else [MODELS[args.index]]
        for exp in names or MODELS:
            analyze(exp, args.max_samples, args.repeats)
    else:
        summarize()


if __name__ == "__main__":
    main()
