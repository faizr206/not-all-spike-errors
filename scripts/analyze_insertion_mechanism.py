#!/usr/bin/env python
"""Why do uniform insertion and the swap rotate the rate code while deletion does not?

Tests four candidate explanations on many trained models (datasets, neuron types,
depths), each with a measurement and, where possible, a causal control:

  1. Direction of the change: deletion's mean change is -p*r (along the code);
     uniform insertion's is ~p<r>*1 (along the all-ones vector).          -> analysis B
  2. Support: deletion can never wake a silent neuron; uniform insertion lands
     mostly on silent/quiet neurons.                                       -> analyses B, C
     Causal controls (same budget K = round(p*N)):
       ins_active_uniform  K spikes uniform over empty bins of ACTIVE neurons
       ins_silent_only     K spikes uniform over empty bins of SILENT neurons
  3. Floor -> rotation one layer later: a floor m*1 at layer l drives layer l+1
     by m*W1 (row sums), unrelated to the clean drive.                     -> analysis D
  4. The swap moves activity from busy to quiet neurons (-p*r + p<r>*1).   -> analysis B

Analyses (per model, p in --levels, --repeats repeats, edits at every hidden stage
unless stated otherwise):
  A  accuracy + last-layer centered cosine for 7 ops
  B  per stage, direct change of the edit dr = post - pre in an orthogonal basis
     {1_hat, centered-code r_c_hat, rest}: energy shares, signed slope along the
     centered code, corr(dr_c, r_c), floor ratio, relative change by clean-rate bin
  C  where inserted spikes land (silent / active quartiles); neurons woken or
     silenced relative to a fully clean pass; last-layer cosine with woken
     (or silenced) neurons reset to clean
  D  (MLPs without BN) edit hidden0 only; split the spike change into the
     per-timestep neuron mean (floor) and the rest (placement noise); inject
     each part's current W*ds into hidden1 separately and run the rest of the
     network (the 'both' run reproduces the ordinary edit exactly)

Outputs (new folder, nothing existing is overwritten):
  <out>/per_model/<exp>/{conditions,stage_geometry,drive_split,model}.csv
  <out>/{conditions,stage_geometry,drive_split,models}.csv, REPORT.md,
  insertion_mechanism.png        (written by --summarize-only or after a run)

Example:
  python scripts/analyze_insertion_mechanism.py \
      --models shd_matched_lif_mlp@@@config/shd_matched_lif_mlp.yaml \
      --max-samples 256 --output-dir /tmp/insmech_smoke
"""

from __future__ import annotations

import argparse
import csv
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


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


acs = _load_module("acs", ROOT / "scripts" / "analyze_code_structure.py")
aea = acs.aea

from src.config import load_config  # noqa: E402
from src.data import make_loaders  # noqa: E402
from src.models import _head_sequence, build_model  # noqa: E402

RATE_BINS = ("silent", "q1", "q2", "q3", "q4")  # silent, then quartiles of active neurons


# ---------------------------------------------------------------------------
# Causal control ops
# ---------------------------------------------------------------------------


def restricted_insertion(level: float, which: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """Insert round(p*N) spikes uniformly into empty bins of a neuron subset.

    which = "active": neurons with >= 1 spike in this sample at this stage.
    which = "silent": neurons with 0 spikes. The count is capped by the
    available empty bins; the realized count is measured by the caller.
    """
    if which not in ("active", "silent"):
        raise ValueError(which)

    def fn(y: torch.Tensor) -> torch.Tensor:
        y_flat, out_shape = aea._flatten_bins(y)
        t_steps, batch, units = y_flat.shape
        active = y_flat.sum(dim=0) > 0  # [B, U]
        unit_ok = active if which == "active" else ~active
        flat = y_flat.transpose(0, 1).reshape(batch, -1)  # [B, T*U]
        occupied = flat != 0
        allowed = unit_ok.unsqueeze(1).expand(batch, t_steps, units).reshape(batch, -1) & ~occupied
        k = aea.budget_k(occupied.sum(dim=1), level)
        k = torch.minimum(k, allowed.sum(dim=1))
        k_max = int(k.max())
        if k_max == 0:
            return y.clone()
        scores = torch.rand(flat.shape, device=y.device).masked_fill(~allowed, -1.0)
        idx = scores.topk(k_max, dim=1).indices
        sel = torch.arange(k_max, device=y.device).unsqueeze(0) < k.unsqueeze(1)
        out = flat.clone()
        rows = torch.arange(batch, device=y.device).unsqueeze(1).expand_as(idx)
        out[rows[sel], idx[sel]] = 1.0
        return out.reshape(batch, t_steps, units).transpose(0, 1).contiguous().reshape(out_shape)

    return fn


OPS: dict[str, Callable[[float], Callable[[torch.Tensor], torch.Tensor]]] = {
    "deletion": lambda p: aea.uniform_edit(p, insert=False),
    "insertion": lambda p: aea.uniform_edit(p, insert=True),
    "swap_uniform": aea.uniform_swap,
    "ins_proportional": aea.proportional_insertion,
    "del_countmatched": aea.countmatched_deletion,
    "ins_active_uniform": lambda p: restricted_insertion(p, "active"),
    "ins_silent_only": lambda p: restricted_insertion(p, "silent"),
}
DRIVE_OPS = ("insertion", "swap_uniform", "deletion", "ins_active_uniform")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def center(t: torch.Tensor) -> torch.Tensor:
    return t - t.mean(dim=1, keepdim=True)


def centered_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac, bc = center(a), center(b)
    den = ac.norm(dim=1) * bc.norm(dim=1)
    return torch.where(den > 0, (ac * bc).sum(dim=1) / den.clamp_min(1e-12),
                       torch.full_like(den, float("nan")))


class Acc:
    """nan-aware running means keyed by metric name."""

    def __init__(self) -> None:
        self.s: dict[str, float] = defaultdict(float)
        self.n: dict[str, float] = defaultdict(float)

    def add(self, key: str, values: torch.Tensor) -> None:
        v = values.detach().double().flatten()
        ok = torch.isfinite(v)
        self.s[key] += float(v[ok].sum())
        self.n[key] += float(ok.sum())

    def add_ratio(self, key: str, num: float, den: float) -> None:
        # pooled ratio: stored as numerator / denominator sums
        self.s[key] += num
        self.n[key] += den

    def mean(self, key: str) -> float:
        return self.s[key] / self.n[key] if self.n.get(key, 0) > 0 else float("nan")


def rate_bins(r: torch.Tensor) -> torch.Tensor:
    """Per sample: 0 = silent, 1..4 = quartile among active neurons. r: [B, U]."""
    bins = torch.zeros_like(r, dtype=torch.long)
    active = r > 0
    big = torch.where(active, r, torch.full_like(r, float("nan")))
    qs = torch.nanquantile(big, torch.tensor([0.25, 0.5, 0.75], device=r.device, dtype=r.dtype), dim=1)
    q = 1 + (r > qs[0].unsqueeze(1)).long() + (r > qs[1].unsqueeze(1)).long() + (r > qs[2].unsqueeze(1)).long()
    return torch.where(active, q, bins)


def stage_geometry(acc: Acc, prefix: str, pre: torch.Tensor, post: torch.Tensor, level: float) -> None:
    """Analysis B + C(i) for one stage. pre/post spikes [T, B, ...] (same pass)."""
    t_steps, batch = pre.shape[0], pre.shape[1]
    pre_f = pre.reshape(t_steps, batch, -1)
    post_f = post.reshape(t_steps, batch, -1)
    units = pre_f.shape[2]
    r = pre_f.mean(dim=0).double()
    dr = post_f.mean(dim=0).double() - r
    energy = (dr ** 2).sum(dim=1)
    one = torch.full((units,), 1.0 / math.sqrt(units), dtype=r.dtype, device=r.device)
    cm = dr @ one                                           # projection on 1_hat
    rc = center(r)
    rc_norm = rc.norm(dim=1)
    rc_hat = rc / rc_norm.clamp_min(1e-12).unsqueeze(1)
    code = (dr * rc_hat).sum(dim=1)                         # projection on centered code
    ok = (energy > 0) & (rc_norm > 0)
    nan = torch.full_like(energy, float("nan"))
    acc.add(f"{prefix}share_common", torch.where(ok, cm ** 2 / energy.clamp_min(1e-30), nan))
    acc.add(f"{prefix}share_code", torch.where(ok, code ** 2 / energy.clamp_min(1e-30), nan))
    acc.add(f"{prefix}share_resid",
            torch.where(ok, 1.0 - (cm ** 2 + code ** 2) / energy.clamp_min(1e-30), nan))
    # signed slope of the centered change along the centered code (deletion ~ -p)
    acc.add(f"{prefix}code_slope", torch.where(ok, code / rc_norm.clamp_min(1e-30), nan))
    drc = center(dr)
    den = drc.norm(dim=1) * rc_norm
    acc.add(f"{prefix}code_corr",
            torch.where(den > 0, (drc * rc).sum(dim=1) / den.clamp_min(1e-30), nan))
    # floor ratio: mean change relative to p * mean clean rate (uniform insertion ~ +1)
    mr = r.mean(dim=1)
    acc.add(f"{prefix}floor_ratio",
            torch.where(mr > 0, dr.mean(dim=1) / (level * mr).clamp_min(1e-30), nan))
    # relative change by clean-rate bin; insertion landing shares
    bins = rate_bins(r)
    inserted = ((post_f != 0) & (pre_f == 0)).sum(dim=0).double()   # [B, U]
    deleted = ((post_f == 0) & (pre_f != 0)).sum(dim=0).double()
    n_ins = inserted.sum(dim=1)
    budget = aea.budget_k((pre_f != 0).sum(dim=(0, 2)), level).double()
    acc.add_ratio(f"{prefix}inserted_over_budget", float(n_ins.sum()), float(budget.sum()))
    acc.add_ratio(f"{prefix}deleted_over_budget", float(deleted.sum()), float(budget.sum()))
    mean_r = r.mean(dim=1, keepdim=True)
    for b, name in enumerate(RATE_BINS):
        m = bins == b
        cnt = m.sum(dim=1).double()
        acc.add_ratio(f"{prefix}ins_share_{name}", float((inserted * m).sum()), float(n_ins.sum()))
        acc.add_ratio(f"{prefix}unit_share_{name}", float(cnt.sum()), float(batch * units))
        # mean |dr| in bin relative to population mean rate (silent bin has r = 0)
        num = (dr * m).sum(dim=1)
        acc.add(f"{prefix}relchg_{name}",
                torch.where(cnt > 0, num / (cnt * mean_r.squeeze(1)).clamp_min(1e-30), nan))


# ---------------------------------------------------------------------------
# Forward passes
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward(model: nn.Module, x: torch.Tensor, edit: Callable | None,
            on_stage: Callable[[str, torch.Tensor, torch.Tensor], None] | None = None,
            only_stage: str | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Forward with an edit applied at every spiking stage (or only `only_stage`).

    Returns (logits [B, K], post-edit rate vectors per stage [B, U]).
    on_stage(name, pre, post) is called with the stage's spikes before/after its edit.
    """
    y = model._as_time_major(x)
    t_steps, batch = y.shape[0], y.shape[1]
    rates: dict[str, torch.Tensor] = {}

    def apply(name: str, y_pre: torch.Tensor) -> torch.Tensor:
        y_post = y_pre
        if edit is not None and (only_stage is None or only_stage == name):
            y_post = edit(y_pre)
        if on_stage is not None:
            on_stage(name, y_pre, y_post)
        rates[name] = aea.stage_rate_vector(y_post).float()
        return y_post

    if hasattr(model, "layers"):
        for name, block in aea.spiking_stages(model):
            y = apply(name, block(y))
    else:  # VGG
        conv_idx = 0
        for layer in model.features:
            if isinstance(layer, nn.MaxPool2d):
                pooled = layer(y.flatten(0, 1))
                y = pooled.reshape(t_steps, batch, *pooled.shape[1:])
            else:
                y = apply(f"conv{conv_idx}", layer(y))
                conv_idx += 1
        y = model.avgpool(y.flatten(0, 1)).reshape(t_steps, batch, -1)
        y = apply("classifier", model.classifier(y))
    logits = _head_sequence(model.head, y).mean(dim=0)
    return logits, rates


@torch.no_grad()
def forward_with_hidden1_delta(model: nn.Module, y0: torch.Tensor,
                               deltas: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
    """Run hidden1 onward with input current = clean current (from hidden0 spikes y0) + delta.

    deltas: part name -> extra current [T, B, U1] (None = clean). Returns, per part,
    logits_<part> [B, K], rlast_<part> [B, U_last], and cur_clean [T, B, U1].
    Mirrors SeqLinearBlock.forward (linear -> bn (Identity) -> neuron).
    """
    layers = model.layers
    lin = layers[1].linear
    t_steps, batch = y0.shape[:2]
    cur_clean = lin(y0.flatten(0, 1)).reshape(t_steps, batch, -1)
    out: dict[str, torch.Tensor] = {"cur_clean": cur_clean}
    for part, delta in deltas.items():
        cur = cur_clean if delta is None else cur_clean + delta
        y = layers[1].neuron(cur)
        for block in layers[2:]:
            y = block(y)
        out[f"logits_{part}"] = _head_sequence(model.head, y).mean(dim=0)
        out[f"rlast_{part}"] = aea.stage_rate_vector(y).float()
    return out


@torch.no_grad()
def ordinary_logits_from_hidden0(model: nn.Module, y0e: torch.Tensor) -> torch.Tensor:
    y = y0e
    for block in model.layers[1:]:
        y = block(y)
    return _head_sequence(model.head, y).mean(dim=0)


def spikes_to_current(model: nn.Module, ds: torch.Tensor) -> torch.Tensor:
    """Extra hidden1 current W*ds (no bias) for a hidden0 spike change ds [T, B, U0]."""
    W = model.layers[1].linear.weight
    t_steps, batch = ds.shape[:2]
    return (ds.flatten(0, 1) @ W.t()).reshape(t_steps, batch, -1)


@torch.no_grad()
def forward_drive_split(model: nn.Module, x: torch.Tensor, edit: Callable) -> dict[str, Any]:
    """Analysis D: edit hidden0 only; inject floor / noise / both currents into hidden1."""
    layers = model.layers
    y_in = model._as_time_major(x)
    y0 = layers[0](y_in)
    y0e = edit(y0)
    ds = (y0e - y0).float()                          # [T, B, U0]
    m = ds.mean(dim=2, keepdim=True)                 # per-timestep neuron mean (floor)
    rho = ds - m
    W = layers[1].linear.weight                      # [U1, U0]
    d_floor = m * W.sum(dim=1).view(1, 1, -1)
    d_noise = spikes_to_current(model, rho)
    out: dict[str, Any] = forward_with_hidden1_delta(
        model, y0, {"clean": None, "floor": d_floor, "noise": d_noise, "both": d_floor + d_noise})
    cur_clean = out.pop("cur_clean")
    # built-in check: 'both' must equal the ordinary forward of the same edited spikes
    out["max_dev_both"] = float((ordinary_logits_from_hidden0(model, y0e) - out["logits_both"]).abs().max())
    # drive geometry (time-mean currents, per sample)
    fl, no, cl = d_floor.mean(0), d_noise.mean(0), cur_clean.mean(0)
    e_fl, e_no = center(fl).pow(2).sum(1), center(no).pow(2).sum(1)
    out["floor_energy_share"] = e_fl / (e_fl + e_no).clamp_min(1e-30)
    out["cos_floor_vs_clean_drive"] = centered_cos(fl, cl)
    out["cos_noise_vs_clean_drive"] = centered_cos(no, cl)
    return out


def drive_split_supported(model: nn.Module) -> bool:
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) < 2:
        return False
    blk = layers[1]
    return (hasattr(blk, "linear") and isinstance(getattr(blk, "bn", nn.Identity()), nn.Identity)
            and not hasattr(blk, "recurrent"))


# ---------------------------------------------------------------------------
# Per-model run
# ---------------------------------------------------------------------------


def load_model(spec: str, args, device):
    exp, depth, width, cfg_path = acs.parse_model_spec(spec.strip())
    cfg = load_config(cfg_path or f"config/{exp}.yaml")
    if width:
        cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    if args.eval_batch_size > 0:
        cfg["dataset"]["loader"]["eval_batch_size"] = args.eval_batch_size
    if args.max_samples > 0:
        cfg["dataset"]["test_subset"] = args.max_samples
    ckpt = ROOT / "results" / exp / "checkpoint_best.pt"
    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval().to(device)
    return exp, model, loaders


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_model(spec: str, args, device) -> None:
    exp = spec.split("@")[0]
    out = Path(args.output_dir) / "per_model" / exp
    if (out / "model.csv").exists() and not args.overwrite:
        print(f"[{exp}] done already, skipped", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exp, model, loaders = load_model(spec, args, device)
    batches = [(x.to(device), y.to(device)) for x, y in loaders.test]
    stages = [n for n, _ in aea.spiking_stages(model)]
    last = stages[-1]

    # clean reference
    clean_rates, clean_logits = [], []
    for x, _ in batches:
        lg, rt = forward(model, x, None)
        clean_logits.append(lg)
        clean_rates.append({k: v for k, v in rt.items()})
    labels = [y for _, y in batches]
    n_total = sum(len(y) for y in labels)
    clean_acc = sum(int((lg.argmax(1) == y).sum()) for lg, y in zip(clean_logits, labels)) / n_total
    print(f"[{exp}] clean {clean_acc:.4f} on {n_total} samples, stages {stages}", flush=True)

    cond_rows, geo_rows, drive_rows = [], [], []
    for level in args.levels:
        for op in OPS:
            for rep in range(args.repeats):
                torch.manual_seed(args.seed + 1000 * rep + int(level * 100) + 7 * list(OPS).index(op))
                acc = Acc()
                correct = 0
                cur_clean: dict[str, torch.Tensor] = {}

                def on_stage(name, pre, post):
                    stage_geometry(acc, f"{name}|", pre, post, level)
                    cl = cur_clean[name]
                    r_pre = aea.stage_rate_vector(pre).float()
                    r_post = aea.stage_rate_vector(post).float()
                    silent, active = cl == 0, cl > 0
                    n_sil = silent.sum().clamp_min(1)
                    n_act = active.sum().clamp_min(1)
                    acc.add_ratio(f"{name}|woken_pre", float(((r_pre > 0) & silent).sum()), float(n_sil))
                    acc.add_ratio(f"{name}|woken_post", float(((r_post > 0) & silent).sum()), float(n_sil))
                    acc.add_ratio(f"{name}|silenced_pre", float(((r_pre == 0) & active).sum()), float(n_act))
                    acc.add_ratio(f"{name}|silenced_post", float(((r_post == 0) & active).sum()), float(n_act))
                    acc.add_ratio(f"{name}|clean_silent_share", float(silent.sum()), float(cl.numel()))

                fn = OPS[op](level)
                for (x, y), cr in zip(batches, clean_rates):
                    cur_clean.clear()
                    cur_clean.update(cr)
                    lg, rt = forward(model, x, fn, on_stage=on_stage)
                    correct += int((lg.argmax(1) == y).sum())
                    r_e, r_c = rt[last], cr[last]
                    acc.add("cos_last", centered_cos(r_e, r_c))
                    woken = (r_c == 0) & (r_e > 0)
                    silenced = (r_c > 0) & (r_e == 0)
                    acc.add("cos_last_reset_woken", centered_cos(torch.where(woken, r_c, r_e), r_c))
                    acc.add("cos_last_reset_silenced", centered_cos(torch.where(silenced, r_c, r_e), r_c))
                    acc.add("woken_mass_share",
                            (r_e * woken).sum(1) / r_e.sum(1).clamp_min(1e-12))
                acc_e = correct / n_total
                cond_rows.append(dict(
                    model=exp, op=op, level=level, repeat=rep, clean_accuracy=clean_acc,
                    accuracy=acc_e, cos_last=acc.mean("cos_last"),
                    cos_last_reset_woken=acc.mean("cos_last_reset_woken"),
                    cos_last_reset_silenced=acc.mean("cos_last_reset_silenced"),
                    woken_mass_share_last=acc.mean("woken_mass_share")))
                for s in stages:
                    row = dict(model=exp, op=op, level=level, repeat=rep, stage=s,
                               stage_index=stages.index(s), is_last=int(s == last))
                    for key in list(acc.s):
                        if key.startswith(f"{s}|"):
                            row[key.split("|", 1)[1]] = acc.mean(key)
                    geo_rows.append(row)
                print(f"[{exp}] p={level} {op:<18} rep{rep} acc {acc_e:.4f} "
                      f"cos {acc.mean('cos_last'):.3f}", flush=True)

        # ---- analysis D ----
        if drive_split_supported(model):
            for op in DRIVE_OPS:
                for rep in range(args.repeats):
                    torch.manual_seed(args.seed + 50000 + 1000 * rep + int(level * 100)
                                      + 7 * DRIVE_OPS.index(op))
                    fn = OPS[op](level)
                    acc = Acc()
                    corr = defaultdict(int)
                    max_dev = 0.0
                    for (x, y), cr in zip(batches, clean_rates):
                        o = forward_drive_split(model, x, fn)
                        max_dev = max(max_dev, o["max_dev_both"])
                        for part in ("clean", "floor", "noise", "both"):
                            corr[part] += int((o[f"logits_{part}"].argmax(1) == y).sum())
                            acc.add(f"cos_{part}", centered_cos(o[f"rlast_{part}"], cr[last]))
                        for k in ("floor_energy_share", "cos_floor_vs_clean_drive", "cos_noise_vs_clean_drive"):
                            acc.add(k, o[k])
                    row = dict(model=exp, op=op, level=level, repeat=rep, clean_accuracy=clean_acc,
                               both_vs_ordinary_max_logit_dev=max_dev)
                    for part in ("clean", "floor", "noise", "both"):
                        row[f"acc_{part}"] = corr[part] / n_total
                        row[f"cos_{part}"] = acc.mean(f"cos_{part}")
                    for k in ("floor_energy_share", "cos_floor_vs_clean_drive", "cos_noise_vs_clean_drive"):
                        row[k] = acc.mean(k)
                    drive_rows.append(row)
                    print(f"[{exp}] D p={level} {op:<18} rep{rep} acc floor {row['acc_floor']:.3f} "
                          f"noise {row['acc_noise']:.3f} both {row['acc_both']:.3f}", flush=True)

    # ---- per-model covariates ----
    mrow: dict[str, Any] = dict(model=exp, spec=spec, clean_accuracy=clean_acc, n_samples=n_total,
                                n_stages=len(stages), chance=1.0 / int(clean_logits[0].shape[1]),
                                drive_split=int(drive_split_supported(model)))
    if drive_split_supported(model):
        W = model.layers[1].linear.weight.detach().double()
        rs = W.sum(dim=1)
        mrow["rowsum_cv"] = float(rs.std() / rs.abs().mean().clamp_min(1e-12))
        mrow["rowsum_std_over_rownorm"] = float(rs.std() / W.norm(dim=1).mean())
        mrow["rowsum_mean_over_rownorm"] = float(rs.mean() / W.norm(dim=1).mean())
    allc = torch.cat([cr[last] for cr in clean_rates])
    mrow["last_clean_silent_share"] = float((allc == 0).double().mean())
    first = stages[0]
    allf = torch.cat([cr[first] for cr in clean_rates])
    mrow["first_clean_silent_share"] = float((allf == 0).double().mean())
    mrow["seconds"] = round(time.time() - t0, 1)
    write_csv(out / "conditions.csv", cond_rows)
    write_csv(out / "stage_geometry.csv", geo_rows)
    write_csv(out / "drive_split.csv", drive_rows)
    write_csv(out / "model.csv", [mrow])
    print(f"[{exp}] finished in {mrow['seconds']} s", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def spearman_ci(x: np.ndarray, y: np.ndarray, reps: int = 2000, seed: int = 0):
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return float("nan"), float("nan"), float("nan"), len(x)
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 2:
            bs.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, float(lo), float(hi), len(x)


def summarize(out_dir: Path, level: float = 0.5) -> None:
    per = sorted((out_dir / "per_model").glob("*/model.csv"))
    if not per:
        print("no per-model results")
        return
    tables = defaultdict(list)
    for mpath in per:
        d = mpath.parent
        for name in ("conditions", "stage_geometry", "drive_split", "model"):
            p = d / f"{name}.csv"
            if p.exists():
                tables[name].extend(read_csv(p))
    for name, rows in tables.items():
        write_csv(out_dir / f"{('models' if name == 'model' else name)}.csv", rows)

    def f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    def mean_of(rows, key):
        vals = [f(r[key]) for r in rows if key in r]
        vals = [v for v in vals if math.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    models = {r["model"]: r for r in tables["model"]}
    cond = defaultdict(list)
    for r in tables["conditions"]:
        cond[(r["model"], r["op"], f(r["level"]))].append(r)
    geo = defaultdict(list)
    for r in tables["stage_geometry"]:
        geo[(r["model"], r["op"], f(r["level"]), r["stage"])].append(r)
    drv = defaultdict(list)
    for r in tables["drive_split"]:
        drv[(r["model"], r["op"], f(r["level"]))].append(r)

    def rel(m, op, lv=level):
        rows = cond.get((m, op, lv), [])
        if not rows:
            return float("nan")
        c, ch = f(models[m]["clean_accuracy"]), f(models[m]["chance"])
        return (mean_of(rows, "accuracy") - ch) / max(c - ch, 1e-9)

    names = list(models)
    ops = list(OPS)
    L = []
    L.append("# Why insertion and moves rotate the code: mechanism tests\n")
    L.append(f"Generated by `scripts/analyze_insertion_mechanism.py`. {len(names)} models; "
             f"numbers at p = {level} unless stated; relative accuracy = (acc - chance)/(clean - chance). "
             "Edits at every hidden stage unless stated.\n")

    # A: outcome table
    L.append("## A. Relative accuracy and last-layer centered cosine\n")
    L.append("| model | clean | " + " | ".join(ops) + " |")
    L.append("|---|---|" + "---|" * len(ops))
    for m in names:
        cells = []
        for op in ops:
            rows = cond.get((m, op, level), [])
            cells.append(f"{rel(m, op):.2f} ({mean_of(rows, 'cos_last'):.2f})" if rows else "-")
        L.append(f"| {m} | {f(models[m]['clean_accuracy']):.3f} | " + " | ".join(cells) + " |")
    med = {op: np.nanmedian([rel(m, op) for m in names]) for op in ops}
    L.append("| **median** | | " + " | ".join(f"**{med[op]:.2f}**" for op in ops) + " |\n")

    # B: direction of change at the first stage and the last stage
    L.append("## B. Direction of the direct change (stage-own edit, mean over models)\n")
    L.append("Orthogonal energy shares of dr = post - pre: common mode (1-hat), centered code, rest; "
             "`slope` = signed centered change along the centered code (deletion expected ~ -p); "
             "`corr` = corr(dr_c, r_c); `floor` = mean change / (p * mean rate).\n")
    for stage_sel in ("first", "last"):
        L.append(f"**{stage_sel} hidden stage**\n")
        L.append("| op | common | code | rest | slope | corr | floor |")
        L.append("|---|---|---|---|---|---|---|")
        for op in ops:
            vals = defaultdict(list)
            for m in names:
                st = [r for k, rs in geo.items() if k[0] == m and k[1] == op and k[2] == level for r in rs]
                if not st:
                    continue
                if stage_sel == "first":
                    st = [r for r in st if r["stage_index"] == "0"]
                else:
                    st = [r for r in st if r["is_last"] == "1"]
                for key in ("share_common", "share_code", "share_resid", "code_slope", "code_corr", "floor_ratio"):
                    vals[key].append(mean_of(st, key))
            g = {k: np.nanmean(v) if v else float("nan") for k, v in vals.items()}
            L.append(f"| {op} | {g.get('share_common', float('nan')):.2f} | {g.get('share_code', float('nan')):.2f} | "
                     f"{g.get('share_resid', float('nan')):.2f} | {g.get('code_slope', float('nan')):+.2f} | "
                     f"{g.get('code_corr', float('nan')):+.2f} | {g.get('floor_ratio', float('nan')):+.2f} |")
        L.append("")

    # C: support
    L.append("## C. Support: where inserted spikes land, and woken neurons\n")
    L.append("Share of inserted spikes on clean-silent neurons at the first hidden stage, vs the share of "
             "neurons that are silent; `woken`: share of neurons silent in the clean pass that fire at the last "
             "hidden stage because of upstream edits (before that stage's own edit); last-layer cosine after "
             "resetting every neuron that is silent in the clean pass to zero (removes both upstream-woken "
             "neurons and the last stage's own insertions on silent neurons).\n")
    L.append("| model | silent units | ins. on silent (uniform) | woken, last (uniform) | woken, last (deletion) | "
             "cos uniform | cos reset woken | cos swap | swap reset woken |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in names:
        first = [r for k, rs in geo.items() if k[0] == m and k[1] == "insertion" and k[2] == level for r in rs
                 if r["stage_index"] == "0"]
        lastu = [r for k, rs in geo.items() if k[0] == m and k[1] == "insertion" and k[2] == level for r in rs
                 if r["is_last"] == "1"]
        lastd = [r for k, rs in geo.items() if k[0] == m and k[1] == "deletion" and k[2] == level for r in rs
                 if r["is_last"] == "1"]
        cu, cs = cond.get((m, "insertion", level), []), cond.get((m, "swap_uniform", level), [])
        L.append(f"| {m} | {mean_of(first, 'unit_share_silent'):.2f} | {mean_of(first, 'ins_share_silent'):.2f} | "
                 f"{mean_of(lastu, 'woken_pre'):.2f} | {mean_of(lastd, 'woken_pre'):.2f} | "
                 f"{mean_of(cu, 'cos_last'):.2f} | {mean_of(cu, 'cos_last_reset_woken'):.2f} | "
                 f"{mean_of(cs, 'cos_last'):.2f} | {mean_of(cs, 'cos_last_reset_woken'):.2f} |")
    L.append("")
    L.append("Causal control (same budget): median relative accuracy  "
             f"silent-only {med['ins_silent_only']:.2f} | uniform {med['insertion']:.2f} | "
             f"active-uniform {med['ins_active_uniform']:.2f} | proportional {med['ins_proportional']:.2f} | "
             f"deletion {med['deletion']:.2f}.")
    n_order = sum(1 for m in names if rel(m, "ins_silent_only") <= rel(m, "insertion") <= rel(m, "ins_active_uniform"))
    L.append(f"Ordering silent-only <= uniform <= active-uniform holds in {n_order}/{len(names)} models.\n")

    # D: drive split
    if drv:
        L.append("## D. Floor vs placement noise, injected as current into hidden1 (hidden0 edited alone)\n")
        L.append("Relative accuracy with only the floor part, only the noise part, or both (= ordinary edit); "
                 "`floor share` = energy share of the centered floor current; `cos(floor, clean drive)`. "
                 "For deletion the split is not meaningful: its change runs along the code, which has a mean "
                 "and a centered part, so each part alone distorts while the two together cancel back to a "
                 "near-pure gain.\n")
        for op in DRIVE_OPS:
            L.append(f"**{op}**\n")
            L.append("| model | floor only | noise only | both | floor share | cos(floor, clean drive) | rowsum CV |")
            L.append("|---|---|---|---|---|---|---|")
            for m in names:
                rows = drv.get((m, op, level), [])
                if not rows:
                    continue
                c, ch = f(models[m]["clean_accuracy"]), f(models[m]["chance"])
                rr = lambda k: (mean_of(rows, k) - ch) / max(c - ch, 1e-9)  # noqa: E731
                L.append(f"| {m} | {rr('acc_floor'):.2f} | {rr('acc_noise'):.2f} | {rr('acc_both'):.2f} | "
                         f"{mean_of(rows, 'floor_energy_share'):.2f} | {mean_of(rows, 'cos_floor_vs_clean_drive'):+.2f} | "
                         f"{f(models[m].get('rowsum_cv')):.2f} |")
            L.append("")

    # E: cross-model correlations
    L.append("## E. Cross-model correlations (Spearman, 95% bootstrap CI)\n")
    gap = np.array([rel(m, "deletion") - rel(m, "insertion") for m in names])
    cos_ins = np.array([mean_of(cond.get((m, "insertion", level), []), "cos_last") for m in names])

    def geo_val(m, op, key, which="0"):
        rows = [r for k, rs in geo.items() if k[0] == m and k[1] == op and k[2] == level for r in rs]
        rows = [r for r in rows if (r["stage_index"] == which if which != "last" else r["is_last"] == "1")]
        return mean_of(rows, key)

    covs = {
        "silent units, first stage": np.array([geo_val(m, "insertion", "unit_share_silent") for m in names]),
        "ins. landing on silent, first stage": np.array([geo_val(m, "insertion", "ins_share_silent") for m in names]),
        "upstream-woken share, last stage (uniform ins.)": np.array([geo_val(m, "insertion", "woken_pre", "last") for m in names]),
        "cos recovered by resetting woken (uniform ins.)": np.array(
            [mean_of(cond.get((m, "insertion", level), []), "cos_last_reset_woken")
             - mean_of(cond.get((m, "insertion", level), []), "cos_last") for m in names]),
        "swap corr(dr_c, r_c), first stage": np.array([geo_val(m, "swap_uniform", "code_corr") for m in names]),
        "floor-only damage (1 - rel. acc), uniform ins.": np.array(
            [1 - ((mean_of(drv.get((m, "insertion", level), []), "acc_floor") - f(models[m]["chance"]))
                  / max(f(models[m]["clean_accuracy"]) - f(models[m]["chance"]), 1e-9))
             if drv.get((m, "insertion", level)) else float("nan") for m in names]),
        "rowsum CV (hidden1)": np.array([f(models[m].get("rowsum_cv")) for m in names]),
    }
    L.append("| covariate | vs del-ins gap | vs insertion cosine |")
    L.append("|---|---|---|")
    for name, v in covs.items():
        r1 = spearman_ci(v, gap)
        r2 = spearman_ci(v, cos_ins)
        L.append(f"| {name} | {r1[0]:+.2f} [{r1[1]:+.2f}, {r1[2]:+.2f}] (n={r1[3]}) | "
                 f"{r2[0]:+.2f} [{r2[1]:+.2f}, {r2[2]:+.2f}] (n={r2[3]}) |")
    L.append("")

    # F. The move as deletion (a free gain) plus uniform insertion at the effective rate p/(1-p).
    cacc = defaultdict(list)
    for r in tables["conditions"]:
        cacc[(r["model"], r["op"], f(r["level"]))].append(f(r["cos_last"]))
    cm = {k: float(np.mean(v)) for k, v in cacc.items()}
    lv = sorted({k[2] for k in cm})
    if len(lv) >= 2 and lv[0] / (1 - lv[0]) <= lv[-1]:
        p0, p1 = lv[0], lv[-1]
        t = p0 / (1 - p0)
        w = (t - p0) / (p1 - p0)
        L.append(f"## F. The move as deletion plus uniform insertion at p/(1-p)\n")
        L.append(f"A move of p*N spikes = delete p*N (a pure gain, (1-p)r) then insert p*N uniformly, "
                 f"i.e. uniform insertion at rate p/(1-p) relative to the shrunken code. Test: last-layer "
                 f"cosine of swap at p={p0} vs uniform insertion at p={t:.2f} (linear interpolation "
                 f"between p={p0} and p={p1}).\n")
        L.append(f"| model | swap p={p0} | insertion p={t:.2f} | insertion p={p0} |")
        L.append("|---|---|---|---|")
        a, b, c0 = [], [], []
        for m in sorted({k[0] for k in cm}):
            try:
                s = cm[(m, "swap_uniform", p0)]
                i0, i1 = cm[(m, "insertion", p0)], cm[(m, "insertion", p1)]
            except KeyError:
                continue
            it = i0 * (1 - w) + i1 * w
            a.append(s); b.append(it); c0.append(i0)
            L.append(f"| {m} | {s:.2f} | {it:.2f} | {i0:.2f} |")
        a, b, c0 = map(np.array, (a, b, c0))
        L.append("")
        L.append(f"Median |swap - insertion@{t:.2f}| = {np.median(np.abs(a - b)):.3f} "
                 f"(vs {np.median(np.abs(a - c0)):.3f} against insertion at the same p); "
                 f"Spearman {spearman_ci(a, b)[0]:.2f}.\n")
    (out_dir / "REPORT.md").write_text("\n".join(L))
    print(f"wrote {out_dir / 'REPORT.md'}")
    try:
        make_figure(out_dir, names, rel, cond, geo, drv, models, level, mean_of, f)
    except Exception as ex:  # figure is a convenience; the CSVs and report are the record
        print(f"figure failed: {ex}")


def make_figure(out_dir, names, rel, cond, geo, drv, models, level, mean_of, f) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"deletion": "#185FA5", "insertion": "#A32D2D", "swap_uniform": "#7F77DD",
           "ins_proportional": "#BA7517", "del_countmatched": "#888780",
           "ins_active_uniform": "#0F6F6B", "ins_silent_only": "#3B1F1F"}
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.8))
    # (a) direction of change: code slope vs common share, first stage
    for op in ("deletion", "insertion", "swap_uniform", "ins_proportional", "ins_active_uniform"):
        xs, ys = [], []
        for m in names:
            rows = [r for k, rs in geo.items() if k[0] == m and k[1] == op and k[2] == level for r in rs
                    if r["stage_index"] == "0"]
            xs.append(mean_of(rows, "code_corr"))
            ys.append(mean_of(rows, "share_common"))
        ax[0].scatter(xs, ys, color=col[op], label=op, s=30, alpha=0.8)
    ax[0].axvline(0, color="0.7", lw=0.8)
    ax[0].set_xlabel("corr(change, clean code), first stage")
    ax[0].set_ylabel("common-mode share of change")
    ax[0].set_title("(a) direction of the change", loc="left")
    ax[0].legend(fontsize=7, frameon=False)
    # (b) causal control: relative accuracy by op
    order = ["deletion", "ins_proportional", "ins_active_uniform", "insertion", "ins_silent_only", "swap_uniform"]
    for i, op in enumerate(order):
        v = [rel(m, op) for m in names]
        ax[1].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v,
                      color=col[op], s=18, alpha=0.7)
        ax[1].plot([i - 0.3, i + 0.3], [np.nanmedian(v)] * 2, color="black", lw=2)
    ax[1].set_xticks(range(len(order)))
    ax[1].set_xticklabels(["del", "prop", "active", "uniform", "silent", "swap"])
    ax[1].set_ylabel(f"relative accuracy, p={level}")
    ax[1].set_title("(b) same budget, different target neurons", loc="left")
    # (c) woken reset
    for op in ("insertion", "swap_uniform"):
        a = [mean_of(cond.get((m, op, level), []), "cos_last") for m in names]
        b = [mean_of(cond.get((m, op, level), []), "cos_last_reset_woken") for m in names]
        ax[2].scatter(a, b, color=col[op], label=op, s=30)
    ax[2].plot([0, 1], [0, 1], color="0.6", lw=0.8)
    ax[2].set_xlabel("last-layer cosine")
    ax[2].set_ylabel("cosine with woken neurons reset")
    ax[2].set_title("(c) how much rotation woken neurons cause", loc="left")
    ax[2].legend(fontsize=8, frameon=False)
    # (d) drive split
    xs = np.arange(len(names))
    for j, (part, c) in enumerate((("floor", "#BA7517"), ("noise", "#888780"), ("both", "#A32D2D"))):
        v = []
        for m in names:
            rows = drv.get((m, "insertion", level), [])
            ch, cl = f(models[m]["chance"]), f(models[m]["clean_accuracy"])
            v.append((mean_of(rows, f"acc_{part}") - ch) / max(cl - ch, 1e-9) if rows else np.nan)
        ax[3].bar(xs + (j - 1) * 0.27, v, 0.27, color=c, label=f"{part} only" if part != "both" else "both")
    ax[3].set_xticks(xs)
    ax[3].set_xticklabels([n.replace("_matched", "").replace("_mlp", "") for n in names], rotation=90, fontsize=6)
    ax[3].set_ylabel("relative accuracy")
    ax[3].set_title("(d) uniform ins. at hidden0: floor vs noise current", loc="left")
    ax[3].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "insertion_mechanism.png", dpi=130)
    plt.close(fig)
    print(f"wrote {out_dir / 'insertion_mechanism.png'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", default="", help="comma list of exp[@depth[@width[@config]]]")
    p.add_argument("--output-dir", default=str(ROOT / "results" / "insertion_mechanism"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--levels", type=float, nargs="+", default=[0.3, 0.5])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--eval-batch-size", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=31337)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        device = torch.device(args.device)
        for spec in [s for s in args.models.split(",") if s.strip()]:
            try:
                run_model(spec, args, device)
            except Exception as ex:  # keep going; the failure is logged
                import traceback
                traceback.print_exc()
                print(f"[{spec}] FAILED: {ex}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summarize(out_dir, level=max(args.levels))


if __name__ == "__main__":
    main()
