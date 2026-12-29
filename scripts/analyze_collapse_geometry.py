#!/usr/bin/env python
"""Collapse-geometry probe: why does gas drift collapse at a vision-like x0?

The fitted cosine->accuracy law uses the per-sample centered cosine of the
time-averaged LAST-HIDDEN rate vector (readout input) as the signal
coordinate:  x = c / sqrt(1 - c^2)  (SNR of signal vs orthogonal rate noise),
rel_acc = Phi((x - x0)/w).  x0 differs per dataset (SHD 1.20, gasdrift 0.61,
dvsgesture 0.74).  This probe measures, per dataset, whether x0 is predicted
by pure readout geometry:

    logits = W @ rbar + b   (head is Linear; applied per timestep, averaged)
    => margin change under edit  dm = (w_pred - w_2nd) . drbar
    For an orthogonal rate perturbation drbar_perp of norm ||rbar_c||/x,
    a random direction gives |dm| ~ ||w_pred - w_2nd|| * ||rbar_c|| / (x*sqrt(d))
    => predicted collapse SNR  x0_pred = m * sqrt(d) / (||u|| * ||rbar_c||)
       with m = clean margin, u = w_pred - w_2nd, d = hidden width.

Outputs -> <output-dir>/
  geometry.csv          per-experiment clean readout geometry + x0_pred
  collapse_curves.csv   flip-among-correct vs measured x (pooled + per op)
  collapse_vs_z.csv     flip vs z = x / x0_pred  (universality check)
  geometry_REPORT.md    auto summary
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


acs = _load_module("acs", ROOT / "scripts" / "analyze_code_structure.py")
aea = acs.aea

from src.config import load_config
from src.data import make_loaders
from src.models import build_model

X_BINS = [0.0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 1e9]
Z_BINS = [0.0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 1e9]


@torch.no_grad()
def collect(model, loader, device, edit=None):
    """Return (rbar [N,U] last-hidden time-mean, logits [N,C], labels [N])."""
    stages = [name for name, _ in aea.spiking_stages(model)]
    last = stages[-1]
    rbars, logits_all, ys = [], [], []
    model._hidden_edit = {}
    model._global_edit = edit
    for x, y in loader:
        out = acs.forward_logits(model, x.to(device), stages)
        rbars.append(out["rates"][last].float().mean(dim=0).cpu())
        logits_all.append(out["logits"].float().cpu())
        ys.append(y)
    model._global_edit = None
    model._hidden_edit = {}
    return torch.cat(rbars), torch.cat(logits_all), torch.cat(ys)


def centered(v: torch.Tensor) -> torch.Tensor:
    return v - v.mean(dim=1, keepdim=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Readout collapse-geometry probe")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--levels", default="0.1,0.3,0.5")
    parser.add_argument("--op-repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=24601)
    args = parser.parse_args()

    acs.set_seed(args.seed)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [float(v) for v in args.levels.split(",")]

    geo_rows, curve_rows, z_rows, cond_rows = [], [], [], []
    report: list[str] = ["# Collapse-geometry probe", ""]

    for spec in args.models.split(","):
        exp, depth, width, spec_config = acs.parse_model_spec(spec.strip())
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
        W = model.head.weight.detach().float().cpu()  # [C, U]
        d = W.shape[1]

        rbar_c_clean, logits, ys = collect(model, loaders.test, device)
        pred = logits.argmax(dim=1)
        second = logits.topk(2, dim=1).indices[:, 1]
        correct = pred == ys
        margin = logits.gather(1, pred[:, None]).squeeze(1) - logits.gather(1, second[:, None]).squeeze(1)
        u = W[pred] - W[second]                      # [N, U]
        u_norm = u.norm(dim=1)
        rc_norm = centered(rbar_c_clean).norm(dim=1).clamp_min(1e-12)
        nu = margin * float(np.sqrt(d)) / (u_norm * rc_norm)  # x0_pred per sample

        mc = correct
        med = lambda t: float(torch.quantile(t.float().float(), 0.5)) if t.numel() else float("nan")
        geo_rows.append({
            "experiment": exp, "width_d": d, "clean_accuracy": float(correct.float().mean()),
            "margin_median_correct": med(margin[mc]) if mc.any() else float("nan"),
            "u_norm_median_correct": med(u_norm[mc]) if mc.any() else float("nan"),
            "rc_norm_median_correct": med(rc_norm[mc]) if mc.any() else float("nan"),
            "x0_pred_median_correct": med(nu[mc]) if mc.any() else float("nan"),
            "x0_pred_q25_correct": float(torch.quantile(nu[mc].float(), 0.25)) if mc.any() else float("nan"),
            "x0_pred_q75_correct": float(torch.quantile(nu[mc].float(), 0.75)) if mc.any() else float("nan"),
            "margin_over_unorm_median": med((margin / u_norm.clamp_min(1e-12))[mc]) if mc.any() else float("nan"),
        })
        print(f"[{exp}] clean {float(correct.float().mean()):.4f}  "
              f"med margin {geo_rows[-1]['margin_median_correct']:.3f}  "
              f"med||u|| {geo_rows[-1]['u_norm_median_correct']:.4f}  "
              f"med||rbar_c|| {geo_rows[-1]['rc_norm_median_correct']:.4f}  "
              f"x0_pred {geo_rows[-1]['x0_pred_median_correct']:.3f}", flush=True)

        factories = {
            "deletion": (lambda p: aea.uniform_edit(p, insert=False)),
            "insertion": (lambda p: aea.uniform_edit(p, insert=True)),
            "swap_uniform": aea.uniform_swap,
            "ins_proportional": aea.proportional_insertion,
            "del_countmatched": aea.countmatched_deletion,
        }
        # pooled accumulators over all conditions (correct samples only)
        xbin_n = np.zeros(len(X_BINS) - 1, dtype=np.int64)
        xbin_f = np.zeros(len(X_BINS) - 1, dtype=np.int64)
        zbin_n = np.zeros(len(Z_BINS) - 1, dtype=np.int64)
        zbin_f = np.zeros(len(Z_BINS) - 1, dtype=np.int64)
        for op, factory in factories.items():
            for level in levels:
                flip_sum = 0
                n_corr = 0
                x_sum = 0.0
                dm_over_m = []
                for repeat in range(args.op_repeats):
                    torch.manual_seed(args.seed + 7919 * repeat + int(round(level * 100_000)))
                    edit = factory(level)
                    rbar_ed, logits_ed, ys_ed = collect(model, loaders.test, device, edit=edit)
                    assert torch.equal(ys_ed, ys)
                    pred_ed = logits_ed.argmax(dim=1)
                    flip = pred_ed != pred
                    r_c = centered(rbar_ed)
                    l_c = centered(rbar_c_clean)
                    cos = (r_c * l_c).sum(dim=1) / (r_c.norm(dim=1).clamp_min(1e-12) * l_c.norm(dim=1).clamp_min(1e-12))
                    cos = cos.clamp(0.0, 0.999999)
                    x = cos / torch.sqrt(1 - cos ** 2)
                    z = x / nu.clamp_min(1e-12)
                    dm = (logits_ed - logits).gather(1, pred[:, None]).squeeze(1) \
                        - (logits_ed - logits).gather(1, second[:, None]).squeeze(1)
                    m_corr = mc
                    flip_sum += int(flip[m_corr].sum())
                    n_corr += int(m_corr.sum())
                    x_sum += float(x[m_corr].sum())
                    dm_over_m.append((dm[m_corr].abs() / margin[m_corr].clamp_min(1e-12)))
                    xi = x[m_corr].numpy()
                    fi = flip[m_corr].numpy()
                    b = np.digitize(xi, X_BINS) - 1
                    for k in range(len(X_BINS) - 1):
                        sel = b == k
                        xbin_n[k] += int(sel.sum())
                        xbin_f[k] += int(fi[sel].sum())
                    zi = z[m_corr].numpy()
                    b = np.digitize(zi, Z_BINS) - 1
                    for k in range(len(Z_BINS) - 1):
                        sel = b == k
                        zbin_n[k] += int(sel.sum())
                        zbin_f[k] += int(fi[sel].sum())
                cond_rows.append({
                    "experiment": exp, "op": op, "level": level,
                    "mean_x_correct": x_sum / max(n_corr, 1),
                    "flip_rate_correct": flip_sum / max(n_corr, 1),
                    "mean_absdm_over_margin": float(torch.cat(dm_over_m).mean()),
                })
                print(f"  {op} p={level:g}: mean x {cond_rows[-1]['mean_x_correct']:.3f} "
                      f"flip(correct) {cond_rows[-1]['flip_rate_correct']:.3f} "
                      f"|dm|/m {cond_rows[-1]['mean_absdm_over_margin']:.2f}", flush=True)
        for k in range(len(X_BINS) - 1):
            if xbin_n[k] >= 20:
                curve_rows.append({"experiment": exp,
                                   "x_lo": X_BINS[k], "x_hi": X_BINS[k + 1],
                                   "n": int(xbin_n[k]),
                                   "flip_rate": float(xbin_f[k] / xbin_n[k])})
        for k in range(len(Z_BINS) - 1):
            if zbin_n[k] >= 20:
                z_rows.append({"experiment": exp,
                               "z_lo": Z_BINS[k], "z_hi": Z_BINS[k + 1],
                               "n": int(zbin_n[k]),
                               "flip_rate": float(zbin_f[k] / zbin_n[k])})
        write_outputs(out_dir, geo_rows, curve_rows, z_rows, cond_rows, report)

    write_outputs(out_dir, geo_rows, curve_rows, z_rows, cond_rows, report)
    print(f"wrote {out_dir}", flush=True)


def write_outputs(out_dir, geo_rows, curve_rows, z_rows, cond_rows, report):
    def dump(name, rows):
        if not rows:
            return
        with (out_dir / name).open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    dump("geometry.csv", geo_rows)
    dump("collapse_curves.csv", curve_rows)
    dump("collapse_vs_z.csv", z_rows)
    dump("collapse_conditions.csv", cond_rows)
    lines = ["# Collapse-geometry probe", "",
             "| experiment | clean acc | med margin | med \\|\\|u\\|\\| | med \\|\\|rbar_c\\|\\| | d | x0_pred |",
             "|---|---|---|---|---|---|---|"]
    for r in geo_rows:
        lines.append(f"| {r['experiment']} | {r['clean_accuracy']:.3f} | "
                     f"{r['margin_median_correct']:.2f} | {r['u_norm_median_correct']:.4f} | "
                     f"{r['rc_norm_median_correct']:.2f} | {r['width_d']} | "
                     f"{r['x0_pred_median_correct']:.2f} |")
    lines += ["", "## flip-among-correct vs measured x (pooled over ops/levels/repeats)", "",
              "| experiment | x bin | n | flip |", "|---|---|---|---|"]
    for r in curve_rows:
        lines.append(f"| {r['experiment']} | ({r['x_lo']:g},{r['x_hi']:g}] | {r['n']} | {r['flip_rate']:.3f} |")
    lines += ["", "## flip vs z = x / x0_pred (universality check)", "",
              "| experiment | z bin | n | flip |", "|---|---|---|---|"]
    for r in z_rows:
        lines.append(f"| {r['experiment']} | ({r['z_lo']:g},{r['z_hi']:g}] | {r['n']} | {r['flip_rate']:.3f} |")
    (out_dir / "geometry_REPORT.md").write_text("\n".join(lines) + "\n")
    (out_dir / "geometry_probe_meta.json").write_text(json.dumps(
        {"generated_by": "scripts/analyze_collapse_geometry.py"}, indent=2))


if __name__ == "__main__":
    main()
