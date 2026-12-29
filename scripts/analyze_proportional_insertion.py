#!/usr/bin/env python
"""Why is rate-proportional insertion mild, but usually a bit worse than deletion?

Proportional insertion adds p*N spikes in proportion to each neuron's own count, so in
expectation it is a pure gain-up (1+p), the mirror of deletion's gain-down (1-p).
Three candidate causes of its extra cost are tested with a ladder of same-budget
insertions plus continuous pure-gain references (edits at every hidden stage):

  gain_up / gain_down   y -> (1 +/- p) * y (continuous; no spikes placed): the cost of the
                        ideal gain alone
  ins_proportional      existing op: each EMPTY bin weighted by the neuron's count, uniform
                        in time -> expected insertions ~ n_i (T - n_i): busy neurons get
                        less than their share (cause 1, capacity) and timing is flat (cause 2)
  ins_prop_capfix       empty-bin weight n_i / (T - n_i): expected insertions ~ p * n_i
  ins_prop_exact        exactly round(p * n_i) per neuron (capped by its empty bins),
                        uniform in time
  ins_anchored_d{2,8}   empty-bin weight = the neuron's spike count within +/- d bins:
                        rate- AND time-proportional, the closest mirror of deletion

Analyses (per model; p in --levels, insertion ops and gain_up also at --extra-levels):
  A  accuracy + last-layer centered cosine per op
  B  edited-stage geometry (aim.stage_geometry) + allocation slope, per-quartile allocation
     efficiency (mean change / (p * mean clean rate) in the bin; ideal +/-1), and timing
     alignment (count-weighted corr between |change| and clean spike count over time
     windows, per neuron)
  C  propagation: per stage, fit the stage's incoming (pre-edit) rates against a fully
     clean pass: r ~ g * r_clean + b; report g, b / <r_clean>, 1 - R^2, centered cosine,
     woken / silenced shares, saturation share (rate >= 0.9)
  D  (MLPs without BN) hidden0 edited alone; spike change ds split exactly into
     gain (sign * p * y0) + allocation error (per-neuron time-mean of the rest) +
     timing error (what remains, zero time-mean); each part's current W*part injected
     into hidden1 alone; 'all' must reproduce the ordinary edit (built-in check)

Outputs: <out>/per_model/<exp>/{conditions,stage_geometry,propagation,current_split,model}.csv
         <out>/REPORT.md, <out>/proportional_insertion.png   (--summarize-only rebuilds)
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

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


aim = _load("analyze_insertion_mechanism", ROOT / "scripts" / "analyze_insertion_mechanism.py")
aea = aim.aea
Acc, centered_cos, write_csv, read_csv, spearman_ci = (
    aim.Acc, aim.centered_cos, aim.write_csv, aim.read_csv, aim.spearman_ci)

QUARTILES = ("q1", "q2", "q3", "q4")


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------


def _weighted_insert(y: torch.Tensor, level: float,
                     weight_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Insert K = round(p*N) spikes per sample into empty bins with weights weight_fn(y_flat)
    ([T, B, U], >= 0; zero weight = not eligible). Gumbel top-k without replacement;
    K is capped by the number of eligible bins."""
    y_flat, out_shape = aea._flatten_bins(y)
    t_steps, batch, units = y_flat.shape
    w = weight_fn(y_flat).to(torch.float32)
    flat = y_flat.transpose(0, 1).reshape(batch, -1)
    wf = w.transpose(0, 1).reshape(batch, -1)
    occupied = flat != 0
    eligible = (~occupied) & (wf > 0)
    k = torch.minimum(aea.budget_k(occupied.sum(dim=1), level), eligible.sum(dim=1))
    k_max = int(k.max())
    if k_max == 0:
        return y.clone()
    u = torch.rand(flat.shape, device=y.device)
    gumbel = -torch.log(-torch.log(u.clamp(1e-12, 1 - 1e-12)))
    keys = (torch.log(wf.clamp_min(1e-30)) + gumbel).masked_fill(~eligible, -float("inf"))
    idx = keys.topk(k_max, dim=1).indices
    sel = torch.arange(k_max, device=y.device).unsqueeze(0) < k.unsqueeze(1)
    out = flat.clone()
    rows = torch.arange(batch, device=y.device).unsqueeze(1).expand_as(idx)
    out[rows[sel], idx[sel]] = 1.0
    return out.reshape(batch, t_steps, units).transpose(0, 1).contiguous().reshape(out_shape)


def prop_capfix(level: float):
    """Empty-bin weight n_i / (T - n_i): expected insertions per neuron ~ p * n_i."""

    def weights(y):
        t_steps = y.shape[0]
        n = (y != 0).sum(dim=0).to(torch.float32)               # [B, U]
        empty = (t_steps - n).clamp_min(1.0)
        return (n / empty).unsqueeze(0).expand_as(y)

    return lambda y: _weighted_insert(y, level, weights)


def anchored(level: float, d: int):
    """Empty-bin weight = the neuron's spike count within +/- d bins."""

    def weights(y):
        t_steps, batch, units = y.shape
        s = (y != 0).to(torch.float32).permute(1, 2, 0).reshape(batch * units, 1, t_steps)
        kern = torch.ones(1, 1, 2 * d + 1, device=y.device)
        dens = torch.nn.functional.conv1d(s, kern, padding=d)
        return dens.reshape(batch, units, t_steps).permute(2, 0, 1)

    return lambda y: _weighted_insert(y, level, weights)


def prop_exact(level: float):
    """Exactly round(p * n_i) spikes per neuron, uniform over its empty bins (capped)."""

    def fn(y: torch.Tensor) -> torch.Tensor:
        y_flat, out_shape = aea._flatten_bins(y)
        t_steps = y_flat.shape[0]
        occ = y_flat != 0
        n = occ.sum(dim=0)                                       # [B, U]
        k = torch.minimum(aea.budget_k(n, level), t_steps - n)   # per neuron
        scores = torch.rand(y_flat.shape, device=y.device).masked_fill(occ, -1.0)
        order = scores.argsort(dim=0, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(0, order, torch.arange(t_steps, device=y.device).view(-1, 1, 1).expand_as(order))
        add = (rank < k.unsqueeze(0)) & ~occ
        out = y_flat.clone()
        out[add] = 1.0
        return out.reshape(out_shape)

    return fn


def gain(level: float, up: bool):
    g = 1.0 + level if up else 1.0 - level
    return lambda y: y * g


OPS: dict[str, Callable[[float], Callable]] = {
    "deletion": lambda p: aea.uniform_edit(p, insert=False),
    "gain_down": lambda p: gain(p, up=False),
    "ins_proportional": aea.proportional_insertion,
    "ins_prop_capfix": prop_capfix,
    "ins_prop_exact": prop_exact,
    "ins_anchored_d2": lambda p: anchored(p, 2),
    "ins_anchored_d8": lambda p: anchored(p, 8),
    "gain_up": lambda p: gain(p, up=True),
}
DEL_LIKE = ("deletion", "gain_down")          # skipped at extra (insertion-only) levels
SIGN = {op: (-1.0 if op in DEL_LIKE else 1.0) for op in OPS}
SPLIT_OPS = ("deletion", "ins_proportional", "ins_prop_capfix", "ins_prop_exact", "ins_anchored_d2")
LADDER = ("ins_proportional", "ins_prop_capfix", "ins_prop_exact", "ins_anchored_d2", "ins_anchored_d8")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def allocation_metrics(acc: Acc, prefix: str, pre: torch.Tensor, post: torch.Tensor,
                       level: float, sign: float, n_windows: int = 20) -> None:
    t_steps, batch = pre.shape[:2]
    pre_f = pre.reshape(t_steps, batch, -1).double()
    post_f = post.reshape(t_steps, batch, -1).double()
    r = pre_f.mean(dim=0)
    dr = post_f.mean(dim=0) - r
    # allocation slope: OLS of dr on r per sample (ideal sign * p)
    rc = r - r.mean(dim=1, keepdim=True)
    var = (rc ** 2).sum(dim=1)
    slope = (rc * (dr - dr.mean(dim=1, keepdim=True))).sum(dim=1) / var.clamp_min(1e-30)
    acc.add(f"{prefix}alloc_slope", torch.where(var > 0, slope / (sign * level), torch.nan))
    # per-quartile allocation efficiency (ideal 1): mean dr / (sign * p * mean r) in bin
    bins = aim.rate_bins(r)
    for b, name in enumerate(QUARTILES, start=1):
        m = bins == b
        # sign folded into the numerator: Acc.mean drops pooled ratios whose denominator is <= 0
        num = sign * (dr * m).sum(dim=1)
        den = level * (r * m).sum(dim=1)
        acc.add_ratio(f"{prefix}alloc_eff_{name}", float(num.sum()), float(den.sum()))
    # timing alignment: per neuron corr(|change|, clean count) over time windows
    w = max(1, t_steps // n_windows)
    nw = t_steps // w
    if nw >= 3:
        cpre = pre_f[: nw * w].reshape(nw, w, batch, -1).sum(dim=1)            # [W, B, U]
        cch = (post_f - pre_f)[: nw * w].abs().reshape(nw, w, batch, -1).sum(dim=1)
        a = cpre - cpre.mean(dim=0)
        c = cch - cch.mean(dim=0)
        den = a.norm(dim=0) * c.norm(dim=0)
        corr = (a * c).sum(dim=0) / den.clamp_min(1e-30)
        wt = torch.where(den > 0, cpre.sum(dim=0), torch.zeros_like(den))
        acc.add_ratio(f"{prefix}timing_align", float((corr * wt).sum()), float(wt.sum()))


def propagation_metrics(acc: Acc, prefix: str, r_pre: torch.Tensor, r_clean: torch.Tensor) -> None:
    """Stage input (after upstream edits) vs fully clean pass, per sample."""
    x = r_clean.double()
    y = r_pre.double()
    xm, ym = x.mean(dim=1, keepdim=True), y.mean(dim=1, keepdim=True)
    xc, yc = x - xm, y - ym
    var = (xc ** 2).sum(dim=1)
    g = (xc * yc).sum(dim=1) / var.clamp_min(1e-30)
    b = ym.squeeze(1) - g * xm.squeeze(1)
    res = yc - g.unsqueeze(1) * xc
    syy = (yc ** 2).sum(dim=1)
    ok = (var > 0) & (syy > 0)
    acc.add(f"{prefix}prop_gain", torch.where(ok, g, torch.nan))
    acc.add(f"{prefix}prop_offset", torch.where(ok & (xm.squeeze(1) > 0), b / xm.squeeze(1).clamp_min(1e-30), torch.nan))
    acc.add(f"{prefix}prop_resid", torch.where(ok, (res ** 2).sum(dim=1) / syy.clamp_min(1e-30), torch.nan))
    acc.add(f"{prefix}prop_cos", centered_cos(r_pre, r_clean))
    silent, active = r_clean == 0, r_clean > 0
    acc.add_ratio(f"{prefix}woken", float(((r_pre > 0) & silent).sum()), float(silent.sum()))
    acc.add_ratio(f"{prefix}silenced", float(((r_pre == 0) & active).sum()), float(active.sum()))
    acc.add_ratio(f"{prefix}sat", float((r_pre >= 0.9).sum()), float(r_pre.numel()))
    acc.add_ratio(f"{prefix}sat_clean", float((r_clean >= 0.9).sum()), float(r_clean.numel()))
    acc.add_ratio(f"{prefix}density_clean", float(r_clean.sum()), float(r_clean.numel()))


SPLIT_PARTS = ("gain", "alloc", "timing", "gain_alloc", "all")


@torch.no_grad()
def current_split(model: nn.Module, x: torch.Tensor, edit: Callable, level: float,
                  sign: float) -> dict[str, Any]:
    y0 = model.layers[0](model._as_time_major(x))
    y0e = edit(y0)
    ds = (y0e - y0).float()
    g = sign * level * y0.float()
    e = ds - g
    a = e.mean(dim=0, keepdim=True).expand_as(e)
    tm = e - a
    cg, ca, ct = (aim.spikes_to_current(model, p) for p in (g, a, tm))
    out = aim.forward_with_hidden1_delta(model, y0, {
        "clean": None, "gain": cg, "alloc": ca, "timing": ct,
        "gain_alloc": cg + ca, "all": cg + ca + ct})
    out.pop("cur_clean")
    out["max_dev_all"] = float((aim.ordinary_logits_from_hidden0(model, y0e) - out["logits_all"]).abs().max())
    e2 = {k: float(v.pow(2).sum()) for k, v in (("gain", cg), ("alloc", ca), ("timing", ct))}
    tot = sum(e2.values())
    for k, v in e2.items():
        out[f"energy_{k}"] = v / tot if tot > 0 else float("nan")
    return out


# ---------------------------------------------------------------------------
# Per-model run
# ---------------------------------------------------------------------------


def run_model(spec: str, args, device) -> None:
    exp = spec.split("@")[0]
    out = Path(args.output_dir) / "per_model" / exp
    if (out / "model.csv").exists() and not args.overwrite:
        print(f"[{exp}] done already, skipped", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exp, model, loaders = aim.load_model(spec, args, device)
    batches = [(x.to(device), y.to(device)) for x, y in loaders.test]
    stages = [n for n, _ in aea.spiking_stages(model)]
    last = stages[-1]
    clean_rates, clean_logits = [], []
    for x, _ in batches:
        lg, rt = aim.forward(model, x, None)
        clean_logits.append(lg)
        clean_rates.append(rt)
    n_total = sum(len(y) for _, y in batches)
    clean_acc = sum(int((lg.argmax(1) == y).sum()) for lg, (_, y) in zip(clean_logits, batches)) / n_total
    print(f"[{exp}] clean {clean_acc:.4f} on {n_total} samples, stages {stages}", flush=True)

    plan = [(lv, op) for lv in args.levels for op in OPS]
    plan += [(lv, op) for lv in args.extra_levels for op in OPS if op not in DEL_LIKE]
    cond_rows, geo_rows, prop_rows, split_rows = [], [], [], []
    for level, op in plan:
        for rep in range(args.repeats):
            torch.manual_seed(args.seed + 1000 * rep + int(level * 100) + 7 * list(OPS).index(op))
            acc = Acc()
            correct = 0
            cur_clean: dict[str, torch.Tensor] = {}

            def on_stage(name, pre, post):
                aim.stage_geometry(acc, f"{name}|", pre, post, level)
                allocation_metrics(acc, f"{name}|", pre, post, level, SIGN[op])
                propagation_metrics(acc, f"{name}|", aea.stage_rate_vector(pre).float(), cur_clean[name])

            fn = OPS[op](level)
            for (x, y), cr in zip(batches, clean_rates):
                cur_clean.clear()
                cur_clean.update(cr)
                lg, rt = aim.forward(model, x, fn, on_stage=on_stage)
                correct += int((lg.argmax(1) == y).sum())
                acc.add("cos_last", centered_cos(rt[last], cr[last]))
            acc_e = correct / n_total
            cond_rows.append(dict(model=exp, op=op, level=level, repeat=rep, clean_accuracy=clean_acc,
                                  accuracy=acc_e, cos_last=acc.mean("cos_last")))
            for s in stages:
                row = dict(model=exp, op=op, level=level, repeat=rep, stage=s,
                           stage_index=stages.index(s), is_last=int(s == last))
                for key in list(acc.s):
                    if key.startswith(f"{s}|"):
                        row[key.split("|", 1)[1]] = acc.mean(key)
                geo_rows.append(row)
            print(f"[{exp}] p={level} {op:<18} rep{rep} acc {acc_e:.4f} cos {acc.mean('cos_last'):.3f}",
                  flush=True)

    if aim.drive_split_supported(model):
        for level in args.levels:
            for op in SPLIT_OPS:
                for rep in range(args.repeats):
                    torch.manual_seed(args.seed + 70000 + 1000 * rep + int(level * 100) + 7 * SPLIT_OPS.index(op))
                    fn = OPS[op](level)
                    acc = Acc()
                    corr = defaultdict(int)
                    max_dev = 0.0
                    for (x, y), cr in zip(batches, clean_rates):
                        o = current_split(model, x, fn, level, SIGN[op])
                        max_dev = max(max_dev, o["max_dev_all"])
                        for part in ("clean",) + SPLIT_PARTS:
                            corr[part] += int((o[f"logits_{part}"].argmax(1) == y).sum())
                            acc.add(f"cos_{part}", centered_cos(o[f"rlast_{part}"], cr[last]))
                        for k in ("gain", "alloc", "timing"):
                            acc.add(f"energy_{k}", torch.tensor([o[f"energy_{k}"]]))
                    row = dict(model=exp, op=op, level=level, repeat=rep, clean_accuracy=clean_acc,
                               all_vs_ordinary_max_logit_dev=max_dev)
                    for part in ("clean",) + SPLIT_PARTS:
                        row[f"acc_{part}"] = corr[part] / n_total
                        row[f"cos_{part}"] = acc.mean(f"cos_{part}")
                    for k in ("gain", "alloc", "timing"):
                        row[f"energy_{k}"] = acc.mean(f"energy_{k}")
                    split_rows.append(row)
                    print(f"[{exp}] D p={level} {op:<18} rep{rep} gain {row['acc_gain']:.3f} "
                          f"alloc {row['acc_alloc']:.3f} timing {row['acc_timing']:.3f} "
                          f"all {row['acc_all']:.3f} (dev {max_dev:.1e})", flush=True)

    mrow: dict[str, Any] = dict(model=exp, spec=spec, clean_accuracy=clean_acc, n_samples=n_total,
                                n_stages=len(stages), chance=1.0 / int(clean_logits[0].shape[1]),
                                current_split=int(aim.drive_split_supported(model)))
    for s in stages:
        allr = torch.cat([cr[s] for cr in clean_rates])
        mrow[f"density_{stages.index(s)}"] = float(allr.mean())
    mrow["density_mean"] = float(np.mean([mrow[f"density_{i}"] for i in range(len(stages))]))
    mrow["seconds"] = round(time.time() - t0, 1)
    write_csv(out / "conditions.csv", cond_rows)
    write_csv(out / "stage_geometry.csv", geo_rows)
    write_csv(out / "current_split.csv", split_rows)
    write_csv(out / "model.csv", [mrow])
    print(f"[{exp}] finished in {mrow['seconds']} s", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summarize(out_dir: Path, level: float = 0.5) -> None:
    per = sorted((out_dir / "per_model").glob("*/model.csv"))
    if not per:
        print("no per-model results")
        return
    tables: dict[str, list[dict]] = defaultdict(list)
    for mpath in per:
        for name in ("conditions", "stage_geometry", "current_split", "model"):
            p = mpath.parent / f"{name}.csv"
            if p.exists():
                tables[name].extend(read_csv(p))
    for name, rows in tables.items():
        write_csv(out_dir / f"{'models' if name == 'model' else name}.csv", rows)
    models = {r["model"]: r for r in tables["model"]}
    names = sorted(models)

    def group(rows, *keys):
        g = defaultdict(list)
        for r in rows:
            g[tuple(r[k] if k != "level" else _f(r[k]) for k in keys)].append(r)
        return g

    cond = group(tables["conditions"], "model", "op", "level")
    geo = group(tables["stage_geometry"], "model", "op", "level")
    spl = group(tables["current_split"], "model", "op", "level")

    def mean_of(rows, key):
        v = [_f(r.get(key)) for r in rows]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    def relacc(m, acc):
        ch, cl = _f(models[m]["chance"]), _f(models[m]["clean_accuracy"])
        return (acc - ch) / max(cl - ch, 1e-9)

    def rel(m, op, lv=level):
        rows = cond.get((m, op, lv), [])
        return relacc(m, mean_of(rows, "accuracy")) if rows else float("nan")

    def cosv(m, op, lv=level):
        return mean_of(cond.get((m, op, lv), []), "cos_last")

    def stage_val(m, op, key, which, lv=level):
        rows = geo.get((m, op, lv), [])
        if which == "first":
            rows = [r for r in rows if r["stage_index"] == "0"]
        elif which == "last":
            rows = [r for r in rows if r["is_last"] == "1"]
        elif which == "down":            # every stage after the first
            rows = [r for r in rows if r["stage_index"] != "0"]
        return mean_of(rows, key)

    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")  # noqa: E731
    L = ["# Why proportional insertion is mild, but a bit worse than deletion\n",
         f"Generated by `scripts/analyze_proportional_insertion.py`. {len(names)} models; p = {level} "
         "unless stated; relative accuracy = (acc - chance)/(clean - chance); edits at every hidden "
         "stage unless stated. `gain_up`/`gain_down` multiply the spike trains by (1 +/- p) "
         "(continuous; the ideal gain with no spike placement).\n"]

    ops = list(OPS)
    L.append("## A. Relative accuracy (last-layer centered cosine)\n")
    L.append("| model | " + " | ".join(ops) + " |")
    L.append("|---|" + "---|" * len(ops))
    for m in names:
        L.append(f"| {m} | " + " | ".join(f"{rel(m, op):.2f} ({cosv(m, op):.2f})" for op in ops) + " |")
    L.append("| **median** | " + " | ".join(f"**{med(np.array([rel(m, op) for m in names])):.2f}**"
                                           for op in ops) + " |")
    L.append("")

    # gap decomposition
    L.append("## Gap decomposition\n")
    L.append("del - prop = (gain_down - gain_up) + (placement cost of prop - placement cost of del), "
             "with placement cost = gain op - spike op (relative accuracy). `best ladder` = the "
             "best same-budget insertion variant other than `ins_proportional`.\n")
    L.append("| model | del - prop | gain_down - gain_up | placement cost del | placement cost prop | "
             "best ladder | del - best |")
    L.append("|---|---|---|---|---|---|---|")
    gaps = {}
    for m in names:
        d, p_ = rel(m, "deletion"), rel(m, "ins_proportional")
        gd, gu = rel(m, "gain_down"), rel(m, "gain_up")
        lad = {op: rel(m, op) for op in LADDER[1:]}
        best = max(lad, key=lambda k: lad[k] if np.isfinite(lad[k]) else -9)
        gaps[m] = dict(gap=d - p_, gain=gd - gu, pc_del=gd - d, pc_prop=gu - p_, best=best,
                       gap_best=d - lad[best])
        g = gaps[m]
        L.append(f"| {m} | {g['gap']:+.2f} | {g['gain']:+.2f} | {g['pc_del']:+.2f} | {g['pc_prop']:+.2f} | "
                 f"{best} | {g['gap_best']:+.2f} |")
    for k, lab in (("gap", "del - prop"), ("gain", "gain_down - gain_up"), ("pc_del", "placement cost del"),
                   ("pc_prop", "placement cost prop"), ("gap_best", "del - best")):
        L.append(f"- median {lab}: {med(np.array([gaps[m][k] for m in names])):+.3f}")
    L.append("")

    # extra level: equal |log gain|
    extra = sorted({_f(r["level"]) for r in tables["conditions"]} - {level, 0.3})
    if extra:
        lv = extra[-1]
        L.append(f"## Equal |log gain|: deletion at p = {level} (x{1 - level:g}) vs insertion at p = {lv:g} "
                 f"(x{1 + lv:g})\n")
        L.append("| model | deletion | gain_down | " + " | ".join(f"{op}@{lv:g}" for op in
                                                                   ("gain_up",) + LADDER) + " |")
        L.append("|---|---|---|" + "---|" * (1 + len(LADDER)))
        for m in names:
            L.append(f"| {m} | {rel(m, 'deletion'):.2f} | {rel(m, 'gain_down'):.2f} | "
                     + " | ".join(f"{rel(m, op, lv):.2f}" for op in ("gain_up",) + LADDER) + " |")
        L.append("")

    # B
    bkeys = ["alloc_slope"] + [f"alloc_eff_{q}" for q in QUARTILES] + ["timing_align", "code_slope", "share_code",
                                                                      "share_common", "share_resid"]
    L.append("## B. Edited-stage geometry (first hidden stage; median over models)\n")
    L.append("`alloc_slope`: OLS slope of the rate change on the clean rate, divided by +/-p (ideal 1). "
             "`alloc_eff_qk`: mean change / (+/-p * mean clean rate) within rate quartile k (ideal 1). "
             "`timing_align`: count-weighted corr between |change| and the clean spike count over time "
             "windows (where in time the edit acts).\n")
    L.append("| op | " + " | ".join(bkeys) + " |")
    L.append("|---|" + "---|" * len(bkeys))
    for op in ops:
        L.append(f"| {op} | " + " | ".join(
            f"{med(np.array([stage_val(m, op, k, 'first') for m in names])):+.2f}" for k in bkeys) + " |")
    L.append("")

    # C
    ckeys = ["prop_gain", "prop_offset", "prop_resid", "prop_cos", "woken", "silenced", "sat", "sat_clean"]
    L.append("## C. Propagation: incoming rates at the last hidden stage vs a clean pass (median over models)\n")
    L.append("Fit r_in ~ g * r_clean + b per sample. A change that passes as gain has g = 1 +/- p and "
             "b ~ 0; a floor shows as b > 0; `prop_resid` = 1 - R^2.\n")
    L.append("| op | " + " | ".join(ckeys) + " |")
    L.append("|---|" + "---|" * len(ckeys))
    for op in ops:
        L.append(f"| {op} | " + " | ".join(
            f"{med(np.array([stage_val(m, op, k, 'last') for m in names])):+.3f}" for k in ckeys) + " |")
    L.append("")

    # D
    L.append("## D. Hidden0 edited alone: gain / allocation / timing currents into hidden1\n")
    L.append("ds = sign*p*y0 (gain) + per-neuron time-mean of the rest (allocation) + the remainder "
             "(timing, zero time-mean). Relative accuracy with each part alone; `all` reproduces the "
             "ordinary edit (max logit deviation shown; a nonzero value is a float-rounding spike flip). "
             "The ideal gain puts extra spikes in occupied bins, which binary spikes cannot do, so the "
             "timing part alone can be large and cancel against the gain part (anchored insertion). "
             "Read `timing cost` = gain+alloc - all: what timing adds once gain and allocation are in.\n")
    for op in SPLIT_OPS:
        L.append(f"**{op}**\n")
        L.append("| model | gain | alloc | timing | gain+alloc | all | timing cost | energy gain/alloc/timing | dev |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for m in names:
            rows = spl.get((m, op, level), [])
            if not rows:
                continue
            v = {p: relacc(m, mean_of(rows, f"acc_{p}")) for p in SPLIT_PARTS}
            L.append(f"| {m} | {v['gain']:.2f} | {v['alloc']:.2f} | {v['timing']:.2f} | {v['gain_alloc']:.2f} | "
                     f"{v['all']:.2f} | {v['gain_alloc'] - v['all']:+.2f} | {mean_of(rows, 'energy_gain'):.2f}/{mean_of(rows, 'energy_alloc'):.2f}/"
                     f"{mean_of(rows, 'energy_timing'):.2f} | "
                     f"{max(_f(r['all_vs_ordinary_max_logit_dev']) for r in rows):.1e} |")
        L.append("")

    # E
    L.append("## E. Cross-model correlations with the del - prop gap (Spearman, 95% bootstrap CI)\n")

    def split_damage(m, op, part):
        rows = spl.get((m, op, level), [])
        return 1 - relacc(m, mean_of(rows, f"acc_{part}")) if rows else float("nan")

    gap = np.array([gaps[m]["gap"] for m in names])
    covs = {
        "gain_down - gain_up": [gaps[m]["gain"] for m in names],
        "placement cost prop - del": [gaps[m]["pc_prop"] - gaps[m]["pc_del"] for m in names],
        "alloc slope shortfall, prop (1 - slope)": [1 - stage_val(m, "ins_proportional", "alloc_slope", "first")
                                                    for m in names],
        "q4 allocation efficiency, prop": [stage_val(m, "ins_proportional", "alloc_eff_q4", "first") for m in names],
        "mean spike density (all stages)": [_f(models[m]["density_mean"]) for m in names],
        "timing align del - prop": [stage_val(m, "deletion", "timing_align", "first")
                                    - stage_val(m, "ins_proportional", "timing_align", "first") for m in names],
        "timing cost, prop (hidden0: gain+alloc - all)": [split_damage(m, "ins_proportional", "all")
                                                          - split_damage(m, "ins_proportional", "gain_alloc")
                                                          for m in names],
        "alloc-part damage, prop (hidden0)": [split_damage(m, "ins_proportional", "alloc") for m in names],
        "woken at last stage, prop": [stage_val(m, "ins_proportional", "woken", "last") for m in names],
        "offset at last stage, prop - del": [stage_val(m, "ins_proportional", "prop_offset", "last")
                                             - stage_val(m, "deletion", "prop_offset", "last") for m in names],
    }
    L.append("| covariate | vs del - prop gap |")
    L.append("|---|---|")
    for k, v in covs.items():
        r1 = spearman_ci(np.array(v, dtype=float), gap)
        L.append(f"| {k} | {r1[0]:+.2f} [{r1[1]:+.2f}, {r1[2]:+.2f}] (n={r1[3]}) |")
    L.append("")
    (out_dir / "REPORT.md").write_text("\n".join(L))
    print(f"wrote {out_dir / 'REPORT.md'}")
    try:
        make_figure(out_dir, names, rel, gaps, stage_val, spl, relacc, mean_of, level)
    except Exception as ex:  # convenience only
        print(f"figure failed: {ex}")


def make_figure(out_dir, names, rel, gaps, stage_val, spl, relacc, mean_of, level) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"deletion": "#185FA5", "gain_down": "#7FA9D6", "ins_proportional": "#BA7517",
           "ins_prop_capfix": "#D9A441", "ins_prop_exact": "#8C5A10", "ins_anchored_d2": "#0F6F6B",
           "ins_anchored_d8": "#5FA8A3", "gain_up": "#E3C58A"}
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.8))
    order = list(OPS)
    for i, op in enumerate(order):
        v = np.array([rel(m, op) for m in names])
        ax[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v,
                      color=col[op], s=16, alpha=0.75)
        ax[0].plot([i - 0.3, i + 0.3], [np.nanmedian(v)] * 2, color="black", lw=2)
    ax[0].set_xticks(range(len(order)))
    ax[0].set_xticklabels([o.replace("ins_", "").replace("prop_", "") for o in order], rotation=40, fontsize=8)
    ax[0].set_ylabel(f"relative accuracy, p={level}")
    ax[0].set_title("(a) the ladder", loc="left")
    # (b) allocation efficiency by quartile, first stage
    for op in ("deletion", "ins_proportional", "ins_prop_capfix", "ins_anchored_d2"):
        ys = [np.nanmedian([stage_val(m, op, f"alloc_eff_{q}", "first") for m in names]) for q in QUARTILES]
        ax[1].plot(range(1, 5), ys, marker="o", color=col[op], label=op)
    ax[1].axhline(1, color="0.6", lw=0.8)
    ax[1].set_xticks(range(1, 5))
    ax[1].set_xlabel("clean-rate quartile (edited stage)")
    ax[1].set_ylabel("allocation efficiency (ideal 1)")
    ax[1].set_title("(b) who gets the change", loc="left")
    ax[1].legend(fontsize=7, frameon=False)
    # (c) gap vs placement-cost difference
    x = [gaps[m]["pc_prop"] - gaps[m]["pc_del"] for m in names]
    y = [gaps[m]["gap"] for m in names]
    ax[2].scatter(x, y, color="#BA7517")
    for xi, yi, m in zip(x, y, names):
        ax[2].annotate(m.replace("_matched", "").replace("_mlp", ""), (xi, yi), fontsize=5)
    ax[2].axhline(0, color="0.7", lw=0.8)
    ax[2].axvline(0, color="0.7", lw=0.8)
    ax[2].set_xlabel("placement cost prop - del")
    ax[2].set_ylabel("del - prop (relative accuracy)")
    ax[2].set_title("(c) gap vs placement cost", loc="left")
    # (d) current split for prop insertion
    xs = np.arange(len(names))
    for j, (part, c) in enumerate((("gain", "#E3C58A"), ("alloc", "#D9A441"), ("timing", "#0F6F6B"),
                                   ("all", "#BA7517"))):
        v = [relacc(m, mean_of(spl.get((m, "ins_proportional", level), []), f"acc_{part}"))
             if spl.get((m, "ins_proportional", level)) else np.nan for m in names]
        ax[3].bar(xs + (j - 1.5) * 0.2, v, 0.2, color=c, label=part)
    ax[3].set_xticks(xs)
    ax[3].set_xticklabels([n.replace("_matched", "").replace("_mlp", "") for n in names], rotation=90, fontsize=6)
    ax[3].set_ylabel("relative accuracy")
    ax[3].set_title("(d) prop. insertion at hidden0: parts alone", loc="left")
    ax[3].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "proportional_insertion.png", dpi=130)


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="shd_matched_lif_mlp@@@config/shd_matched_lif_mlp.yaml",
                    help="comma list of exp@depth@width@config")
    ap.add_argument("--output-dir", default=str(ROOT / "results" / "proportional_insertion"))
    ap.add_argument("--levels", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--extra-levels", type=float, nargs="*", default=[1.0],
                    help="levels for insertion ops and gain_up only")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=2000)
    ap.add_argument("--eval-batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        if args.threads > 0:
            torch.set_num_threads(args.threads)
        device = torch.device(args.device)
        for spec in [s for s in args.models.split(",") if s.strip()]:
            run_model(spec, args, device)
    summarize(out_dir)


if __name__ == "__main__":
    main()
