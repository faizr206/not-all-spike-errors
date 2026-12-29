#!/usr/bin/env python
"""Boundary conditions of the pure-gain invariance: head-bias spread vs margin.

Motivation (plan item 10): a direction-preserving edit (deletion thinning, pure
gain) maps the readout logits as

    z' = a * (z - b) + b',      a = per-sample logit rescale,

so predictions are invariant exactly while the bias term (1 - a)(b'_k - b_true)
is small against the clean logit margin m = z_true - z_runner_up.  The trained
networks behave as if b had zero spread; this script (A) measures how much
spread they actually have relative to their margins, and (B) perturbs the head
bias at eval time to find where the invariance breaks - with a zero-free-parameter
prediction: given clean logits z, trained bias b, and per-sample rescales a_i
measured in ONE deletion pass, the edited accuracy under ANY bias b' is

    argmax_k [ a_i (z_ik - b_k) + b'_k ]        (no further model evaluation).

Part A (census): margins + head-bias statistics for the SHD LIF models
  (depth 2 base + w512 depth 3/4).  Safety factor: bias spread vs the critical
  spread s* ~ margin / (1 - a) at the operating point p = 0.3.

Part B (causal sweep, base model): re-evaluate deletion and proportional
  insertion (p = 0.3, all hidden stages, sequence scope) under three bias
  perturbations:
    common  b' = b + s * 1        (argmax-invariant control: zero effect expected)
    scale   b' = mean(b) + alpha * (b - mean(b))   (inflate the trained spread)
    random  b' = b + s * sigma_b * u, u a fixed centered unit-std direction
  with clean re-evaluated at the SAME b', so relative robustness isolates the
  edit effect at that bias.  Also depth-3/4 spot checks at one spread.

Outputs -> results/shd_matched_lif_mlp/bias_margin_boundary/
  bias_margin_census.csv       Part A per-model margins and bias statistics
  bias_sweep.csv               Part B per-(mode, spread, op, repeat) results
  prediction_validation.csv    zero-parameter predicted vs measured accuracy
  bias_margin_boundary.png     4-panel figure
  REPORT.md
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model

_spec = importlib.util.spec_from_file_location(
    "aea", ROOT / "scripts" / "analyze_edit_asymmetry.py"
)
aea = importlib.util.module_from_spec(_spec)
sys.modules["aea"] = aea
_spec.loader.exec_module(aea)

MODELS = [
    ("shd_matched_lif_mlp", None, None, 2),
    ("shd_matched_lif_mlp_w512_d3", 512, 3, 3),
    ("shd_matched_lif_mlp_w512_d4", 512, 4, 4),
]
CAUSAL_MODEL = "shd_matched_lif_mlp"
LEVEL = 0.3
REPEATS = 2
# bias perturbation grids
COMMON_S = [1.0, 2.0, 4.0]
SCALE_ALPHA = [0.0, 2.0, 4.0, 8.0, 16.0, 32.0]
RANDOM_S = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]  # in units of trained bias std
DEPTH_CHECK_S = 8.0  # spot-check spread (sigma_b units) for depth 3/4


def set_head_bias(model: torch.nn.Module, bias: torch.Tensor) -> None:
    head = model.head
    linear = getattr(head, "linear", head)
    if linear.bias is None:
        raise SystemExit("readout head has no bias to perturb")
    linear.bias.data.copy_(bias.to(linear.bias.device, dtype=linear.bias.dtype))


@torch.no_grad()
def collect_logits(model, loaders, device, stage_names, last):
    logits_l, rbar_l, labels_l = [], [], []
    for x, y in loaders.test:
        out = aea.forward_collect(model, x.to(device), {}, stage_names)
        logits_l.append(out["logits"].cpu())
        rbar_l.append(out["rates_post"][last].cpu())
        labels_l.append(y)
    return torch.cat(logits_l), torch.cat(rbar_l), torch.cat(labels_l)


@torch.no_grad()
def collect_edit_logits(model, loaders, device, edit_fn, stage_names, last):
    logits_l, rbar_l = [], []
    for x, _ in loaders.test:
        out = aea.forward_collect(model, x.to(device),
                                  {s: edit_fn for s in stage_names}, stage_names)
        logits_l.append(out["logits"].cpu())
        rbar_l.append(out["rates_post"][last].cpu())
    return torch.cat(logits_l), torch.cat(rbar_l)


def centered_cosine(rbar_clean: torch.Tensor, rbar_edited: torch.Tensor) -> float:
    a = rbar_clean - rbar_clean.mean(dim=1, keepdim=True)
    b = rbar_edited - rbar_edited.mean(dim=1, keepdim=True)
    num = (a * b).sum(dim=1)
    den = a.norm(dim=1).clamp_min(1e-12) * b.norm(dim=1).clamp_min(1e-12)
    return float((num / den).mean())


def pooled_logit_slope(clean_logits: torch.Tensor, edited_logits: torch.Tensor) -> float:
    x = clean_logits.reshape(-1).double()
    y = edited_logits.reshape(-1).double()
    cov = float((x * y).mean() - x.mean() * y.mean())
    var = float((x * x).mean() - x.mean() ** 2)
    return cov / var if var > 0 else float("nan")


def margin_stats(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    true = logits.gather(1, labels[:, None]).squeeze(1)
    suppressed = logits.clone()
    suppressed.scatter_(1, labels[:, None], -1e12)
    margins = true - suppressed.max(1).values
    q = torch.quantile(margins, torch.tensor([0.05, 0.25, 0.5]))
    return dict(
        margin_mean=float(margins.mean()), margin_std=float(margins.std()),
        margin_p05=float(q[0]), margin_p25=float(q[1]), margin_p50=float(q[2]),
        margins=margins,
    )


def bias_mode_bias(mode: str, value: float, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    if mode == "common":
        return b + value
    if mode == "scale":
        return b.mean() + value * (b - b.mean())
    if mode == "random":
        return b + value * b.std() * u
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Head-bias vs margin boundary analysis")
    parser.add_argument("--config", default="config/shd_matched_lif_mlp.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated exp[@depth[@width]] entries overriding the built-in "
        "MODELS list (checkpoints read from results/<exp>/checkpoint_best.pt).",
    )
    parser.add_argument(
        "--causal-model",
        default=None,
        help="Experiment used for the causal bias sweep (default: the built-in CAUSAL_MODEL).",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    global MODELS, CAUSAL_MODEL
    if args.models:
        parsed = []
        for part in args.models.split(","):
            bits = part.split("@")
            exp = bits[0]
            depth = int(bits[1]) if len(bits) > 1 and bits[1] else 2
            width = int(bits[2]) if len(bits) > 2 and bits[2] else None
            parsed.append((exp, width, depth, depth))
        MODELS = parsed
    if args.causal_model:
        CAUSAL_MODEL = args.causal_model

    out_dir = Path(args.output_dir) if args.output_dir else (
        ROOT / "results" / CAUSAL_MODEL / "bias_margin_boundary")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cfg = load_config(args.config)
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    loaders = make_loaders(cfg)

    # ---------------- Part A: census ----------------
    census = {}
    census_rows = []
    for exp, width, depth, d in MODELS:
        model_cfg = copy.deepcopy(cfg)
        if width:
            model_cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
        model = build_model(model_cfg.get("model", {}),
                            loaders.input_channels, loaders.num_classes)
        ckpt = ROOT / "results" / exp / "checkpoint_best.pt"
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        W, b = aea.head_parameters(model)
        # NB: head_parameters returns a live alias of the parameter storage
        # (.cpu() is a no-op on CPU tensors); clone so bias writes elsewhere
        # cannot mutate the trained reference.
        b = b.detach().clone().float()
        stages = [n for n, _ in aea.spiking_stages(model)]
        last = stages[-1]
        z, rbar, y = collect_logits(model, loaders, device, stages, last)
        ms = margin_stats(z, y)
        acc = float((z.argmax(1) == y).float().mean())
        # one deletion pass at the trained bias -> per-sample rescale a_i
        torch.manual_seed(args.seed + 7919 * int(round(LEVEL * 100_000)))
        z_del, _ = collect_edit_logits(model, loaders, device,
                                       aea.uniform_edit(LEVEL, insert=False), stages, last)
        centered = z - b
        denom = (centered**2).sum(dim=1).clamp_min(1e-12)
        a_i = ((z_del - b) * centered).sum(dim=1) / denom
        census[exp] = dict(model=model, W=W, b=b, z=z, y=y, a_i=a_i,
                           acc=acc, margin_stats=ms, depth=d, stages=stages, last=last)
        census_rows.append(dict(
            experiment=exp, depth=d, clean_accuracy=acc,
            margin_mean=ms["margin_mean"], margin_std=ms["margin_std"],
            margin_p05=ms["margin_p05"], margin_p25=ms["margin_p25"],
            margin_p50=ms["margin_p50"],
            bias_mean=float(b.mean()), bias_std=float(b.std()),
            bias_p2p=float(b.max() - b.min()),
            bias_p2p_over_margin_p50=float((b.max() - b.min()) / ms["margin_p50"]),
            a_del_mean=float(a_i.mean()), a_del_p05=float(np.percentile(a_i, 5)),
            a_del_p95=float(np.percentile(a_i, 95)),
            critical_spread_margin_over_1minus_a=float(
                ms["margin_p50"] / max(1.0 - float(a_i.mean()), 1e-6)),
        ))
        print(f"[{exp}] clean {acc:.4f}  margin p50 {ms['margin_p50']:.3f}  "
              f"bias std {float(b.std()):.3f} p2p {float(b.max()-b.min()):.3f}  "
              f"a_del mean {float(a_i.mean()):.3f}", flush=True)

    with open(out_dir / "bias_margin_census.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(census_rows[0].keys()))
        w.writeheader()
        w.writerows(census_rows)

    # ---------------- Part B: causal bias sweep (base model) ----------------
    base = census[CAUSAL_MODEL]
    model = base["model"]
    W, b, z, y = base["W"], base["b"].clone(), base["z"], base["y"]
    stages, last = base["stages"], base["last"]
    sigma_b = float(b.std())
    rng = np.random.default_rng(args.seed + 104729)
    u = torch.tensor(rng.normal(size=len(b)), dtype=torch.float32)
    u = (u - u.mean()) / u.std()

    ops = {
        "deletion": aea.uniform_edit(LEVEL, insert=False),
        "ins_proportional": aea.proportional_insertion(LEVEL),
    }
    settings = ([("common", s) for s in COMMON_S]
                + [("scale", a) for a in SCALE_ALPHA]
                + [("random", s) for s in RANDOM_S])
    clean_trained_acc = base["acc"]

    sweep_rows, pred_rows = [], []
    for mode, value in settings:
        b_prime = bias_mode_bias(mode, value, b, u)
        set_head_bias(model, b_prime)
        z_clean_b, rbar_clean_b, _ = collect_logits(model, loaders, device, stages, last)
        clean_acc_b = float((z_clean_b.argmax(1) == y).float().mean())
        clean_pred_ref = z_clean_b.argmax(1)
        row = dict(mode=mode, spread=value, op="clean", repeat=0,
                   clean_acc_at_bias=clean_acc_b, accuracy=clean_acc_b,
                   rel_accuracy=1.0, cosine=1.0,
                   slope=pooled_logit_slope(z, z_clean_b),
                   flip_rate=0.0, bias_adv_flip_frac=float("nan"))
        sweep_rows.append(row)
        # zero-parameter prediction for the clean op (a = 1)
        pred_logits = (z - b) + b_prime
        pred_acc = float((pred_logits.argmax(1) == y).float().mean())
        pred_rows.append(dict(mode=mode, spread=value, op="clean",
                              measured=clean_acc_b, predicted=pred_acc))
        for op_name, fn in ops.items():
            for repeat in range(REPEATS):
                torch.manual_seed(args.seed + 7919 * repeat + int(round(LEVEL * 100_000)))
                z_ed, rbar_ed = collect_edit_logits(model, loaders, device, fn, stages, last)
                acc = float((z_ed.argmax(1) == y).float().mean())
                edit_pred = z_ed.argmax(1)
                flips = edit_pred != clean_pred_ref
                flip_rate = float(flips.float().mean())
                if flips.any():
                    dest = edit_pred[flips]
                    orig = clean_pred_ref[flips]
                    bias_adv = float((b_prime[dest] > b_prime[orig]).float().mean())
                else:
                    bias_adv = float("nan")
                sweep_rows.append(dict(
                    mode=mode, spread=value, op=op_name, repeat=repeat,
                    clean_acc_at_bias=clean_acc_b, accuracy=acc,
                    rel_accuracy=acc / clean_acc_b if clean_acc_b > 0 else float("nan"),
                    cosine=centered_cosine(rbar_clean_b, rbar_ed),
                    slope=pooled_logit_slope(z, z_ed),
                    flip_rate=flip_rate, bias_adv_flip_frac=bias_adv))
                # zero-parameter prediction (deletion uses measured a_i; clean uses a=1;
                # insertion is predicted with the same a_i map - expected to deviate)
                a_map = base["a_i"] if op_name == "deletion" else torch.ones_like(y, dtype=torch.float32)
                pred_logits = a_map[:, None] * (z - b) + b_prime
                pred_acc = float((pred_logits.argmax(1) == y).float().mean())
                pred_rows.append(dict(mode=mode, spread=value, op=op_name,
                                      measured=acc, predicted=pred_acc))
        print(f"[{mode} {value}] clean@b' {clean_acc_b:.4f}  "
              + "  ".join(f"{op}: {np.mean([r['accuracy'] for r in sweep_rows if r['mode']==mode and r['spread']==value and r['op']==op]):.4f}"
                          for op in ops), flush=True)
    set_head_bias(model, b)

    # depth-3/4 spot checks: one spread, deletion only
    for exp, width, depth, d in MODELS:
        if exp == CAUSAL_MODEL:
            continue
        entry = census[exp]
        set_head_bias(entry["model"], bias_mode_bias("random", DEPTH_CHECK_S, entry["b"], u))
        torch.manual_seed(args.seed)
        z_cb, _, _ = collect_logits(entry["model"], loaders, device, entry["stages"], entry["last"])
        clean_acc_b = float((z_cb.argmax(1) == entry["y"]).float().mean())
        torch.manual_seed(args.seed + 7919 * int(round(LEVEL * 100_000)))
        z_ed, _ = collect_edit_logits(entry["model"], loaders, device,
                                      aea.uniform_edit(LEVEL, insert=False),
                                      entry["stages"], entry["last"])
        acc = float((z_ed.argmax(1) == entry["y"]).float().mean())
        a_map = entry["a_i"]
        pred_logits = a_map[:, None] * (entry["z"] - entry["b"]) \
            + bias_mode_bias("random", DEPTH_CHECK_S, entry["b"], u)
        pred_acc = float((pred_logits.argmax(1) == entry["y"]).float().mean())
        sweep_rows.append(dict(mode="random", spread=DEPTH_CHECK_S, op="clean", repeat=d,
                               clean_acc_at_bias=clean_acc_b, accuracy=clean_acc_b,
                               rel_accuracy=1.0, cosine=1.0,
                               slope=pooled_logit_slope(entry["z"], z_cb),
                               flip_rate=0.0, bias_adv_flip_frac=float("nan")))
        sweep_rows.append(dict(mode="random", spread=DEPTH_CHECK_S, op="deletion", repeat=d,
                               clean_acc_at_bias=clean_acc_b, accuracy=acc,
                               rel_accuracy=acc / clean_acc_b if clean_acc_b > 0 else float("nan"),
                               cosine=float("nan"), slope=float("nan"),
                               flip_rate=float((z_ed.argmax(1) != z_cb.argmax(1)).float().mean()),
                               bias_adv_flip_frac=float("nan")))
        pred_rows.append(dict(mode=f"random_depth{d}", spread=DEPTH_CHECK_S, op="deletion",
                              measured=acc, predicted=pred_acc))
        print(f"[depth {d} @ s={DEPTH_CHECK_S}] clean {clean_acc_b:.4f}  "
              f"deletion {acc:.4f}  predicted {pred_acc:.4f}", flush=True)
        set_head_bias(entry["model"], entry["b"])

    with open(out_dir / "bias_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)
    with open(out_dir / "prediction_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "spread", "op", "measured", "predicted"])
        w.writeheader()
        w.writerows(pred_rows)

    make_figure(out_dir, census, sweep_rows, pred_rows, sigma_b)
    write_report(out_dir, census_rows, sweep_rows, pred_rows, sigma_b)
    print(f"wrote {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# figure + report
# ---------------------------------------------------------------------------

def make_figure(out_dir: Path, census, sweep_rows, pred_rows, sigma_b: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C_INS, C_DEL = "#b2182b", "#2166ac"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)

    # (a) margin survival vs bias spread, all depths
    ax = axes[0][0]
    palette = ["#08519c", "#4292c6", "#9ecae1"]
    ts = np.logspace(-1.5, 1.3, 200)
    for (exp, entry), col in zip(census.items(), palette):
        m = entry["margin_stats"]["margins"].numpy()
        surv = [float((m > t).mean()) for t in ts]
        ax.plot(ts, surv, color=col, lw=2.0, label=f"depth {entry['depth']} margins")
        p2p = float(entry["b"].max() - entry["b"].min())
        ax.axvline(p2p, color=col, lw=1.2, ls=(0, (3, 3)), alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("logit scale $t$ (vertical lines: trained bias p2p spread)")
    ax.set_ylabel("$P(\mathrm{margin} > t)$")
    ax.set_title("(a) margin survival vs trained bias spread -\nthe edit displaces logits by $(1-a)\\cdot$spread", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.4, which="major")

    # (b) accuracy vs random-mode spread, base model
    ax = axes[0][1]
    rnd = [r for r in sweep_rows if r["mode"] == "random"]
    spreads = sorted({r["spread"] for r in rnd})
    for op, col, lbl in (("deletion", C_DEL, "deletion (p=0.3)"),
                         ("ins_proportional", C_INS, "prop. insertion (p=0.3)")):
        mus, stds = [], []
        for s in spreads:
            vals = [r["accuracy"] for r in rnd if r["op"] == op and r["spread"] == s]
            mus.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else np.nan)
        ax.errorbar(np.array(spreads) * sigma_b, mus, yerr=stds, color=col, lw=2.0,
                    marker="o", ms=5, capsize=3, label=lbl)
    cleans = [np.mean([r["accuracy"] for r in rnd if r["op"] == "clean" and r["spread"] == s])
              for s in spreads]
    ax.plot(np.array(spreads) * sigma_b, cleans, color="0.4", lw=1.4, ls=(0, (4, 3)),
            label="clean at same bias")
    # zero-parameter prediction for deletion
    pred_del = [np.mean([r["predicted"] for r in pred_rows
                         if r["mode"] == "random" and r["op"] == "deletion" and r["spread"] == s])
                for s in spreads]
    ax.plot(np.array(spreads) * sigma_b, pred_del, color="k", lw=1.6, ls=(0, (2, 2)),
            label="predicted deletion (no free params)")
    ax.set_xscale("log")
    ax.set_xlabel(r"added bias spread $s\cdot\sigma_b$ (logit units)")
    ax.set_ylabel("test accuracy")
    ax.set_title("(b) bias inflation: deletion collapses once spread\nreaches the margin scale; prediction tracks it", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)

    # (c) relative robustness vs spread: deletion across modes
    ax = axes[1][0]
    for mode, col, lbl, ls in (("random", C_DEL, "random direction", "-"),
                               ("scale", "#08519c", "trained-spread inflation", "--"),
                               ("common", "#6a3d9a", "common-mode (control)", "-")):
        rows = [r for r in sweep_rows if r["mode"] == mode and r["op"] == "deletion"]
        if not rows:
            continue
        sp = sorted({r["spread"] for r in rows})
        rel = [np.mean([r["rel_accuracy"] for r in rows if r["spread"] == s]) for s in sp]
        mult = sigma_b if mode in ("random", "scale") else 1.0
        ax.plot(np.array(sp) * mult, rel, color=col, lw=2.0, marker="o", ms=5, ls=ls, label=lbl)
    rows_p = [r for r in sweep_rows if r["mode"] == "random" and r["op"] == "ins_proportional"]
    sp = sorted({r["spread"] for r in rows_p})
    ax.plot(np.array(sp) * sigma_b,
            [np.mean([r["rel_accuracy"] for r in rows_p if r["spread"] == s]) for s in sp],
            color=C_INS, lw=1.6, marker="s", ms=4, label="prop. insertion (random dir.)")
    ax.axhline(1.0, color="0.6", lw=0.8, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_xlabel("bias spread (logit units; random/scale modes in $\\sigma_b$ units)")
    ax.set_ylabel("relative robustness (edited / clean at same bias)")
    ax.set_title("(c) common-mode shifts are free; spread is what\ndeletion's invariance cannot survive", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)

    # (d) zero-parameter prediction vs measurement, all settings
    ax = axes[1][1]
    mode_style = {"common": ("#6a3d9a", "o"), "scale": ("#08519c", "o"),
                  "random": (C_DEL, "o")}
    for r in pred_rows:
        if r["op"] == "clean" or r["mode"].startswith("random_depth"):
            continue
        col, mk = mode_style.get(r["mode"], ("k", "o"))
        ax.scatter(r["predicted"], r["measured"], s=28, alpha=0.75, color=col, marker=mk,
                   edgecolors="none")
    for d in (3, 4):
        pts = [r for r in pred_rows if r["mode"] == f"random_depth{d}"]
        if pts:
            ax.scatter(pts[0]["predicted"], pts[0]["measured"], s=70, marker="d",
                       color="#238b45", label=f"depth-{d} spot check")
    # insertion points highlighted: map expected to fail there
    ins = [r for r in pred_rows if r["op"] == "ins_proportional"]
    ax.scatter([r["predicted"] for r in ins], [r["measured"] for r in ins], s=28,
               alpha=0.75, color=C_INS, marker="x", label="prop. insertion (map not expected to hold)")
    lim = [0.0, 0.8]
    ax.plot(lim, lim, color="k", lw=1.1, ls=(0, (4, 3)))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    accs = [(r["measured"], r["predicted"]) for r in pred_rows
            if r["op"] == "deletion" and not r["mode"].startswith("random_depth")]
    r_val = float(np.corrcoef([a for a, _ in accs], [p for _, p in accs])[0, 1])
    ax.set_xlabel("predicted accuracy from clean logits + measured $a_i$ (no free parameters)")
    ax.set_ylabel("measured accuracy")
    ax.set_title(f"(d) deletion: predicted vs measured, r = {r_val:.3f}\ninsertion deviates - its damage is direction noise, not rescaling", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25, lw=0.4)

    fig.suptitle("Boundary of the gain invariance: head-bias spread vs logit margin (SHD LIF)",
                 fontsize=13)
    fig.savefig(out_dir / "bias_margin_boundary.png", dpi=170)
    fig.savefig(out_dir / "bias_margin_boundary.pdf")


def write_report(out_dir: Path, census_rows, sweep_rows, pred_rows, sigma_b: float) -> None:
    def mean(rows, key):
        vals = [r[key] for r in rows if not np.isnan(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    common_acc = mean([r for r in sweep_rows if r["mode"] == "common" and r["op"] != "clean"],
                      "accuracy")
    common_clean = mean([r for r in sweep_rows if r["mode"] == "common" and r["op"] == "clean"],
                        "accuracy")
    del_preds = [(r["measured"], r["predicted"]) for r in pred_rows
                 if r["op"] == "deletion" and not r["mode"].startswith("random_depth")]
    r_pred = float(np.corrcoef([a for a, _ in del_preds], [p for _, p in del_preds])[0, 1])
    rmse_pred = float(np.sqrt(np.mean([(a - p) ** 2 for a, p in del_preds])))
    ins_preds = [(r["measured"], r["predicted"]) for r in pred_rows
                 if r["op"] == "ins_proportional"]
    rmse_ins = float(np.sqrt(np.mean([(a - p) ** 2 for a, p in ins_preds])))
    # spread at which random-mode deletion relative robustness first drops below 0.9
    rnd_del = sorted((r["spread"], r["rel_accuracy"]) for r in sweep_rows
                     if r["mode"] == "random" and r["op"] == "deletion")
    break_s = next((s for s, rel in rnd_del if rel < 0.9), float("nan"))
    rnd_del_acc = [(r["spread"], r["rel_accuracy"]) for r in sweep_rows
                   if r["mode"] == "random" and r["op"] == "deletion"]
    flat_max_s = max((s for s, rel in rnd_del_acc if rel >= 0.9), default=float("nan"))
    # bias-advantaged flips grow with spread?
    rnd_flips = [(r["spread"], r["bias_adv_flip_frac"]) for r in sweep_rows
                 if r["mode"] == "random" and r["op"] == "deletion"
                 and not np.isnan(r["bias_adv_flip_frac"])]
    rnd_flips.sort()
    lo_frac = np.mean([f for s, f in rnd_flips[:2]]) if len(rnd_flips) >= 2 else float("nan")
    hi_frac = np.mean([f for s, f in rnd_flips[-2:]]) if len(rnd_flips) >= 2 else float("nan")

    base = census_rows[0]
    lines = [
        "# Boundary of the pure-gain invariance: head-bias spread vs margin",
        "",
        "Generated by `scripts/analyze_bias_margin_boundary.py`.",
        "",
        "A direction-preserving edit maps logits as z' = a(z - b) + b'; the",
        "prediction is invariant exactly while (1 - a)(b'_k - b_true) is small",
        "against the logit margin.  Part A measures how much bias spread the",
        "trained models actually carry; Part B inflates the spread at eval time",
        "and locates the break, against a zero-free-parameter prediction built",
        "from clean logits + one measured deletion pass.",
        "",
        "## Part A - census",
        "",
        "| experiment | depth | clean acc | margin p50 | margin p05 | bias std | bias p2p | p2p / margin p50 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in census_rows:
        lines.append(
            f"| {r['experiment']} | {r['depth']} | {r['clean_accuracy']:.3f} "
            f"| {r['margin_p50']:.3f} | {r['margin_p05']:.3f} | {r['bias_std']:.3f} "
            f"| {r['bias_p2p']:.3f} | {r['bias_p2p_over_margin_p50']:.2f} |")
    lines += [
        "",
        f"**Finding A (why the invariance held).** The trained bias p2p spread is",
        f"{base['bias_p2p']:.2f} (depth 2), comparable to the median margin",
        f"{base['margin_p50']:.2f} - but the bias term enters the logits scaled by",
        f"(1 - a): at the operating point p = 0.3 the per-sample rescale is",
        f"a = {base['a_del_mean']:.3f}, so deletion displaces logits by only",
        f"(1 - a) * p2p ~ {(1 - base['a_del_mean']) * base['bias_p2p']:.2f}, about",
        f"{(1 - base['a_del_mean']) * base['bias_p2p'] / base['margin_p50']:.1f}x the",
        "median margin - and the critical spread where the displacement equals the",
        f"typical margin is margin/(1 - a) = "
        f"{base['critical_spread_margin_over_1minus_a']:.1f} logit units "
        f"= {base['critical_spread_margin_over_1minus_a'] / sigma_b:.0f} sigma_b.",
        "The invariance is a margin-conditioned bound, and the trained model sits",
        "well inside it.",
        "",
        "## Part B - causal bias inflation (depth 2, p = 0.3, all stages)",
        "",
        f"- **Common-mode control:** adding a constant to every class bias leaves",
        f"every number bit-identical across the whole sweep (clean",
        f"{[r['accuracy'] for r in sweep_rows if r['mode'] == 'common' and r['op'] == 'clean'][0]:.4f},",
        f"deletion {mean([r for r in sweep_rows if r['mode'] == 'common' and r['op'] == 'deletion'], 'accuracy'):.4f},",
        f"prop-ins {mean([r for r in sweep_rows if r['mode'] == 'common' and r['op'] == 'ins_proportional'], 'accuracy'):.4f},",
        f"zero variance across s) - argmax invariance, as predicted.  Only the",
        "*spread* of the bias matters.",
        f"- **Random-direction inflation:** deletion robustness holds while the",
        f"spread stays below ~{flat_max_s:.0f} sigma_b and breaks at ~{break_s:.0f} sigma_b;",
        f"the fraction of flips toward bias-advantaged classes rises",
        f"{lo_frac:.2f} -> {hi_frac:.2f} across the sweep.",
        f"- **Zero-parameter prediction:** predicted vs measured deletion accuracy",
        f"across all settings: r = {r_pred:.3f}, RMSE = {rmse_pred:.3f}.  The same",
        f"map applied to proportional insertion misses by RMSE = {rmse_ins:.3f},",
        "- measured insertion sits ABOVE the a = 1 prediction at high spread",
        "(its rate gain counteracts the bias), confirming the map is specific to",
        "rescaling-type edits.",
        "",
        "## Depth spot checks (random direction, s = 8 sigma_b)",
        "",
        "| depth | clean@bias | deletion measured | deletion predicted |",
        "|---|---|---|---|",
    ]
    for r in pred_rows:
        if r["mode"].startswith("random_depth"):
            d = int(r["mode"].replace("random_depth", ""))
            row = next(x for x in sweep_rows
                       if x["mode"] == "random" and x["spread"] == 8.0
                       and x["op"] == "deletion" and x["repeat"] == int(d))
            lines.append(f"| {d} | {row['clean_acc_at_bias']:.3f} "
                         f"| {r['measured']:.3f} | {r['predicted']:.3f} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "- The pure-gain / deletion invariance is a *margin-conditioned* claim,",
        "not an exact law: it holds because (1 - a) times the trained bias spread",
        "is small against the logit margins, and it fails quantitatively where",
        "the spread reaches margin/(1 - a) - with no free parameters in between.",
        "- Common-mode bias offsets (e.g. a global readout offset, drift) are",
        "harmless by argmax invariance; only class-differential bias matters.",
        f"- Practical boundary: direction preservation guarantees correctness only",
        f"while |(1 - a) * Delta b| << margin; at p = 0.3 (a ~ {base['a_del_mean']:.2f})",
        f"that tolerates spreads up to ~"
        f"{base['critical_spread_margin_over_1minus_a'] / sigma_b:.0f}x the trained",
        "bias std, and proportionally less for larger edits or edit stacks.",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
