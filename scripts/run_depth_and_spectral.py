"""Depth-by-gain and BRF spectral follow-up experiments.

Step 4 (depth x gain law): SHD LIF MLP at depth 2/3/4 (width 512). Run
proportional insertion + deletion, measure the edited-vs-clean logit slope,
per-layer rate amplification cascade, and ceiling proximity. Compare the
slope to the (1+p)^depth compounding prediction.

Step 5 (BRF spectral test): the trained BRF neurons oscillate with period
~98.5 steps (~the whole 100-step window). Insert a fixed budget of spikes
whose temporal distribution is sinusoidally modulated with period T (scan T)
or clustered into bursts of length L. Prediction: BRF damage peaks near its
resonant period while LIF is roughly flat; bursts (high-frequency content)
are filtered by BRF but not by LIF.

Outputs:
  results/shd_matched_lif_mlp/depth_gain_law/
  results/shd_matched_brf_mlp/spectral_insertion/
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "aea", ROOT / "scripts" / "analyze_edit_asymmetry.py"
)
aea = importlib.util.module_from_spec(spec)
sys.modules["aea"] = aea
spec.loader.exec_module(aea)

from src.config import load_config
from src.data import make_loaders
from src.models import build_model


# ---------------------------------------------------------------------------
# step 5 edit ops
# ---------------------------------------------------------------------------


def sinusoidal_insertion(level: float, period: float):
    """Insert round(p*N) spikes; empty-bin weight = clamp(1+sin(2*pi*t/T))."""

    def fn(y: torch.Tensor) -> torch.Tensor:
        y_flat, out_shape = aea._flatten_bins(y)
        t, b, u = y_flat.shape
        flat = y_flat.transpose(0, 1).reshape(b, -1)
        occupied = flat != 0
        k = aea.budget_k(occupied.sum(dim=1), level)
        if int(k.max()) == 0:
            return y.clone()
        t_idx = torch.arange(t, device=y.device, dtype=torch.float32).view(1, t, 1)
        w_t = (1.0 + torch.sin(2 * math.pi * t_idx / period)).clamp_min(1e-6)
        weights = w_t.expand(b, t, u).reshape(b, -1)
        u01 = torch.rand(flat.shape, device=y.device)
        gumbel = -torch.log(-torch.log(u01.clamp(1e-12, 1 - 1e-12)))
        keys = torch.log(weights) + gumbel
        keys = keys.masked_fill(occupied, -float("inf"))
        k_max = int(k.max())
        idx = keys.topk(k_max, dim=1).indices
        sel = torch.arange(k_max, device=y.device).unsqueeze(0) < k.unsqueeze(1)
        out = flat.clone()
        rows = torch.arange(b, device=y.device).unsqueeze(1).expand_as(idx)
        out[rows[sel], idx[sel]] = 1.0
        return out.reshape(b, t, u).transpose(0, 1).contiguous().reshape(out_shape)

    return fn


def burst_insertion(level: float, length: int):
    """Insert round(p*N) spikes grouped into bursts of `length` consecutive
    steps within a single unit. Bursts are aligned to non-overlapping time
    blocks so the inserted count is exact; a uniform remainder covers k mod L.
    Total spike count is preserved as original + round(p*N)."""

    def fn(y: torch.Tensor) -> torch.Tensor:
        y_flat, out_shape = aea._flatten_bins(y)
        t, b, u = y_flat.shape
        occ = (y_flat != 0).to(torch.float32)
        counts_per_unit = occ.sum(dim=0)  # [B, U]
        k_total = aea.budget_k(counts_per_unit.sum(dim=1), level)  # [B]
        n_blocks = math.ceil(t / length)
        occ_padded = nn.functional.pad(occ, (0, 0, 0, 0, 0, n_blocks * length - t))
        # [T_pad,B,U] -> [n_blocks, length, B, U]: block m covers steps m*L..m*L+L-1
        block_occ = occ_padded.reshape(n_blocks, length, b, u).sum(dim=1)
        eligible = (block_occ == 0).permute(1, 0, 2).reshape(b, -1)  # [B, n_blocks*U]
        n_bursts = torch.div(k_total, length, rounding_mode="floor")
        n_bursts = torch.minimum(n_bursts, eligible.sum(dim=1).to(torch.long))
        nb_max = int(n_bursts.max())
        inserted = torch.zeros(b, dtype=torch.long, device=y.device)
        if nb_max > 0 and int(eligible.sum()) > 0:
            scores = torch.rand(b, n_blocks * u, device=y.device)
            scores = scores.masked_fill(~eligible, -1.0)
            idx = scores.topk(nb_max, dim=1).indices  # [B, nb_max]
            sel = (
                torch.arange(nb_max, device=y.device).unsqueeze(0) < n_bursts.unsqueeze(1)
            )
            block = torch.div(idx, u, rounding_mode="floor")
            unit = idx % u
            b_idx = (
                torch.arange(b, device=y.device).unsqueeze(1).expand_as(block)
            )
            for off in range(length):
                step = block * length + off
                valid = sel & (step < t)
                y_flat[step[valid], b_idx[valid], unit[valid]] = 1.0
            inserted = sel.sum(dim=1).to(torch.long) * length
        # uniform remainder into bins still empty (flat layout: no T limit)
        rem = (k_total - inserted).clamp_min(0)
        if int(rem.max()) > 0:
            flat = y_flat.transpose(0, 1).reshape(b, -1)
            empty = flat == 0
            rem = torch.minimum(rem, empty.sum(dim=1).to(torch.long))
            r_max = int(rem.max())
            scores = torch.rand(flat.shape, device=y.device)
            scores = scores.masked_fill(~empty, -1.0)
            idx = scores.topk(r_max, dim=1).indices  # [B, r]
            sel = torch.arange(r_max, device=y.device).unsqueeze(0) < rem.unsqueeze(1)
            out = flat.clone()
            rows_i = torch.arange(b, device=y.device).unsqueeze(1).expand_as(idx)
            out[rows_i[sel], idx[sel]] = 1.0
            return out.reshape(b, t, u).transpose(0, 1).contiguous().reshape(out_shape)
        return y_flat.reshape(out_shape)

    return fn


# ---------------------------------------------------------------------------
# step 4
# ---------------------------------------------------------------------------


def parse_model_spec(spec: str) -> tuple[str, int, int | None]:
    """``exp[@depth[@width]]`` -> (experiment, depth, width)."""
    parts = spec.split("@")
    exp = parts[0]
    depth = int(parts[1]) if len(parts) > 1 and parts[1] else 2
    width = int(parts[2]) if len(parts) > 2 and parts[2] else None
    return exp, depth, width


def run_step4(args, out_dir: Path) -> None:
    levels = [float(v) for v in args.levels.split(",")]
    device = torch.device(args.device)
    models = [
        (exp, width, depth, depth)
        for spec in args.models.split(",")
        for exp, depth, width in [parse_model_spec(spec.strip())]
    ]
    rows = []
    for exp, width, depth, d in models:
        cfg = load_config(args.config)
        if width:
            cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
        cfg["dataset"]["loader"]["num_workers"] = args.num_workers
        loaders = make_loaders(cfg)
        model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
        ckpt = Path(args.results_root) / exp / "checkpoint_best.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        stage_names = [n for n, _ in aea.spiking_stages(model)]
        last = stage_names[-1]

        # clean reference
        clean_logits_l, clean_rbar_l, labels_l = [], [], []
        clean_layer_rates = {s: [] for s in stage_names}
        with torch.no_grad():
            for x, y in loaders.test:
                out = aea.forward_collect(model, x.to(device), {}, stage_names)
                clean_logits_l.append(out["logits"].cpu())
                clean_rbar_l.append(out["rates_post"][last].cpu())
                labels_l.append(y)
                for s in stage_names:
                    clean_layer_rates[s].append(
                        out["rates_post"][s].mean(dim=1).mean().item()
                    )
        clean_logits = torch.cat(clean_logits_l)
        clean_rbar = torch.cat(clean_rbar_l)
        labels = torch.cat(labels_l)
        clean_layer_mean = {s: float(np.mean(v)) for s, v in clean_layer_rates.items()}
        n_total = labels.numel()
        clean_acc = float((clean_logits.argmax(1) == labels).float().mean())
        print(f"[{exp}] clean acc {clean_acc:.4f}", flush=True)

        ops = {
            "deletion": lambda p: aea.uniform_edit(p, insert=False),
            "ins_proportional": aea.proportional_insertion,
        }
        for op, factory in ops.items():
            for level in levels:
                for repeat in range(args.repeats):
                    torch.manual_seed(
                        args.seed + 31 * repeat + int(round(level * 100_000))
                    )
                    edit_fn = factory(level)
                    reg = dict(n=0, sx=0.0, sy=0.0, sxx=0.0, syy=0.0, sxy=0.0)
                    cos_sum = 0.0
                    correct = 0
                    layer_mean = {s: [] for s in stage_names}
                    pos = 0
                    with torch.no_grad():
                        for x, y in loaders.test:
                            out = aea.forward_collect(
                                model, x.to(device), {s: edit_fn for s in stage_names}, stage_names
                            )
                            n = y.numel()
                            logits = out["logits"].cpu()
                            rbar = out["rates_post"][last].cpu()
                            rbar_clean = clean_rbar[pos : pos + n]
                            lc = clean_logits[pos : pos + n]
                            correct += int((logits.argmax(1) == y).sum())
                            xe = lc.reshape(-1).double()
                            ye = logits.reshape(-1).double()
                            reg["n"] += xe.numel()
                            reg["sx"] += float(xe.sum())
                            reg["sy"] += float(ye.sum())
                            reg["sxx"] += float((xe * xe).sum())
                            reg["syy"] += float((ye * ye).sum())
                            reg["sxy"] += float((xe * ye).sum())
                            r_c = rbar - rbar.mean(dim=1, keepdim=True)
                            l_c = rbar_clean - rbar_clean.mean(dim=1, keepdim=True)
                            cos_sum += float(
                                (
                                    (r_c * l_c).sum(dim=1)
                                    / (
                                        r_c.norm(dim=1).clamp_min(1e-12)
                                        * l_c.norm(dim=1).clamp_min(1e-12)
                                    )
                                ).sum()
                            )
                            for s in stage_names:
                                layer_mean[s].append(
                                    out["rates_post"][s].mean(dim=1).mean().item()
                                )
                            pos += n
                    slope_cov = reg["sxy"] / reg["n"] - (reg["sx"] / reg["n"]) * (
                        reg["sy"] / reg["n"]
                    )
                    var_x = reg["sxx"] / reg["n"] - (reg["sx"] / reg["n"]) ** 2
                    slope = slope_cov / var_x if var_x > 0 else float("nan")
                    row = {
                        "experiment": exp,
                        "depth": d,
                        "op": op,
                        "level": level,
                        "repeat": repeat,
                        "clean_acc": clean_acc,
                        "accuracy": correct / n_total,
                        "logit_slope": slope,
                        "cosine_centered": cos_sum / n_total,
                        "slope_theory_(1+p)^depth": (1 + level) ** d
                        if op == "ins_proportional"
                        else "",
                    }
                    for s in stage_names:
                        row[f"rate_{s}"] = float(np.mean(layer_mean[s]))
                        row[f"rate_clean_{s}"] = clean_layer_mean[s]
                        row[f"amp_{s}"] = (
                            row[f"rate_{s}"] / clean_layer_mean[s]
                            if clean_layer_mean[s] > 0
                            else float("nan")
                        )
                    rows.append(row)
        print(f"[{exp}] done", flush=True)

    fields: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with (out_dir / "depth_gain_law.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # aggregate over repeats for figures
    agg: dict[tuple, dict[str, list]] = {}
    for r in rows:
        key = (r["experiment"], r["op"], float(r["level"]))
        agg.setdefault(key, {"slope": [], "acc": [], "cos": []})
        agg[key]["slope"].append(float(r["logit_slope"]))
        agg[key]["acc"].append(float(r["accuracy"]))
        agg[key]["cos"].append(float(r["cosine_centered"]))

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    depth_palette = ["tab:blue", "tab:orange", "tab:red", "tab:green", "tab:purple"]
    depths_present = sorted({d for _, _, _, d in models})
    colors = {d: depth_palette[i % len(depth_palette)] for i, d in enumerate(depths_present)}
    for exp, _, _, d in models:
        # A: slope vs level + theory
        pts = sorted(
            [
                (lv, np.mean(agg[(exp, "ins_proportional", lv)]["slope"]))
                for lv in levels
            ]
        )
        axes[0].plot(
            [p[0] for p in pts], [p[1] for p in pts], marker="o", color=colors[d],
            label=f"measured d={d}",
        )
        theory = [(lv, (1 + lv) ** d) for lv in sorted(levels)]
        axes[0].plot(
            [p[0] for p in theory], [p[1] for p in theory], "--", color=colors[d],
            alpha=0.6, label=f"(1+p)^{d}",
        )
        # B: accuracy vs level
        pts = sorted(
            [(lv, np.mean(agg[(exp, "ins_proportional", lv)]["acc"])) for lv in levels]
        )
        axes[1].plot(
            [p[0] for p in pts], [p[1] for p in pts], marker="o", color=colors[d],
            label=f"d={d}",
        )
        # C: cosine vs level
        pts = sorted(
            [(lv, np.mean(agg[(exp, "ins_proportional", lv)]["cos"])) for lv in levels]
        )
        axes[2].plot(
            [p[0] for p in pts], [p[1] for p in pts], marker="o", color=colors[d],
            label=f"d={d}",
        )
    axes[0].set_xlabel("p")
    axes[0].set_ylabel("logit slope (prop. insertion / clean)")
    axes[0].set_title("Gain compounding vs (1+p)^depth")
    axes[1].set_xlabel("p")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Proportional insertion accuracy")
    axes[2].set_xlabel("p")
    axes[2].set_ylabel("centered cosine")
    axes[2].set_title("Direction preservation")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "depth_gain_law.png", dpi=170)
    plt.close(fig)
    print("step 4 wrote", out_dir, flush=True)


# ---------------------------------------------------------------------------
# step 5
# ---------------------------------------------------------------------------


def run_step5(args, out_dir: Path) -> None:
    levels = [float(v) for v in args.spectral_levels.split(",")]
    periods = [float(v) for v in args.periods.split(",")]
    burst_lengths = [int(v) for v in args.burst_lengths.split(",")]
    models = [
        ("brf", "config/shd_matched_brf_mlp.yaml", "results/shd_matched_brf_mlp/checkpoint_best.pt"),
        ("lif", "config/shd_matched_lif_mlp.yaml", "results/shd_matched_lif_mlp/checkpoint_best.pt"),
    ]
    rows = []
    for neuron, cfg_path, ckpt_path in models:
        cfg = load_config(cfg_path)
        cfg["dataset"]["loader"]["num_workers"] = args.num_workers
        loaders = make_loaders(cfg)
        model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval()
        stage_names = [n for n, _ in aea.spiking_stages(model)]
        last = stage_names[-1]

        clean_logits_l, clean_rbar_l, labels_l = [], [], []
        with torch.no_grad():
            for x, y in loaders.test:
                out = aea.forward_collect(model, x, {}, stage_names)
                clean_logits_l.append(out["logits"].cpu())
                clean_rbar_l.append(out["rates_post"][last].cpu())
                labels_l.append(y)
        clean_logits = torch.cat(clean_logits_l)
        clean_rbar = torch.cat(clean_rbar_l)
        labels = torch.cat(labels_l)
        clean_acc = float((clean_logits.argmax(1) == labels).float().mean())

        conditions: list[tuple[str, dict]] = [("uniform", {})]
        for period in periods:
            conditions.append((f"sin_T{period:g}", {"period": period}))
        for length in burst_lengths:
            conditions.append((f"burst_L{length}", {"length": length}))

        for level in levels:
            for op_name, params in conditions:
                if params.get("period"):
                    factory = lambda p, T=params["period"]: sinusoidal_insertion(p, T)
                elif params.get("length"):
                    factory = lambda p, L=params["length"]: burst_insertion(p, L)
                else:
                    factory = lambda p: aea.uniform_edit(p, insert=True)
                for repeat in range(args.repeats):
                    torch.manual_seed(
                        args.seed + 47 * repeat + int(round(level * 100_000))
                    )
                    edit_fn = factory(level)
                    correct = 0
                    n_total = 0
                    cos_sum = 0.0
                    pos = 0
                    with torch.no_grad():
                        for x, y in loaders.test:
                            out = aea.forward_collect(
                                model, x, {s: edit_fn for s in stage_names}, stage_names
                            )
                            n = y.numel()
                            logits = out["logits"].cpu()
                            rbar = out["rates_post"][last].cpu()
                            rbar_clean = clean_rbar[pos : pos + n]
                            correct += int((logits.argmax(1) == y).sum())
                            n_total += n
                            r_c = rbar - rbar.mean(dim=1, keepdim=True)
                            l_c = rbar_clean - rbar_clean.mean(dim=1, keepdim=True)
                            cos_sum += float(
                                (
                                    (r_c * l_c).sum(dim=1)
                                    / (
                                        r_c.norm(dim=1).clamp_min(1e-12)
                                        * l_c.norm(dim=1).clamp_min(1e-12)
                                    )
                                ).sum()
                            )
                            pos += n
                    rows.append(
                        {
                            "neuron": neuron,
                            "level": level,
                            "condition": op_name,
                            "period": params.get("period", ""),
                            "burst_length": params.get("length", ""),
                            "repeat": repeat,
                            "clean_acc": clean_acc,
                            "accuracy": correct / n_total,
                            "damage": clean_acc - correct / n_total,
                            "cosine_centered": cos_sum / n_total,
                        }
                    )
        print(f"[{neuron}] done", flush=True)

    fields = list(rows[0].keys())
    with (out_dir / "spectral_insertion.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # aggregate
    def mean_rows(neuron, level, cond):
        vals = [
            r for r in rows
            if r["neuron"] == neuron and abs(float(r["level"]) - level) < 1e-9
            and r["condition"] == cond
        ]
        return (
            float(np.mean([r["damage"] for r in vals])),
            float(np.mean([r["cosine_centered"] for r in vals])),
        )

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    colors = {"brf": "tab:purple", "lif": "tab:blue"}
    for neuron in ("brf", "lif"):
        ts = sorted(periods)
        dmg = [mean_rows(neuron, levels[0], f"sin_T{t:g}")[0] for t in ts]
        axes[0].plot(ts, dmg, marker="o", color=colors[neuron], label=f"{neuron} (sin insertion)")
        uni = mean_rows(neuron, levels[0], "uniform")[0]
        axes[0].axhline(uni, color=colors[neuron], ls=":", lw=1.2,
                        label=f"{neuron} uniform insertion")
    axes[0].set_xlabel("sinusoidal insertion period T (timesteps)")
    axes[0].set_ylabel("accuracy damage")
    axes[0].set_title(f"Temporal noise spectrum at p={levels[0]:g} (BRF resonance ~ 98 steps)")
    if "brf" in [m[0] for m in models]:
        axes[0].axvspan(90, 105, color="tab:purple", alpha=0.12)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    for neuron in ("brf", "lif"):
        ls = sorted(burst_lengths)
        dmg = [mean_rows(neuron, levels[0], f"burst_L{l}")[0] for l in ls]
        axes[1].plot(ls, dmg, marker="s", color=colors[neuron], label=f"{neuron} (bursts)")
        uni = mean_rows(neuron, levels[0], "uniform")[0]
        axes[1].axhline(uni, color=colors[neuron], ls=":", lw=1.2)
    axes[1].set_xlabel("burst length L (consecutive steps)")
    axes[1].set_ylabel("accuracy damage")
    axes[1].set_title(f"Burst insertion at p={levels[0]:g} (dotted = uniform)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "spectral_insertion.png", dpi=170)
    plt.close(fig)
    print("step 5 wrote", out_dir, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", default="both", choices=("4", "5", "both"))
    parser.add_argument(
        "--config",
        default="config/shd_matched_lif_mlp.yaml",
        help="Base config for step 4; hidden width/depth come from --models.",
    )
    parser.add_argument(
        "--models",
        default=(
            "shd_matched_lif_mlp@2,"
            "shd_matched_lif_mlp_w512_d3@3,"
            "shd_matched_lif_mlp_w512_d4@4"
        ),
        help="Comma-separated exp[@depth[@width]] entries; "
        "checkpoints are read from results/<exp>/checkpoint_best.pt.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Step-4 output directory (default results/<base-exp>/depth_gain_law).",
    )
    parser.add_argument(
        "--results-root",
        default=str(ROOT / "results"),
        help="Directory containing <exp>/checkpoint_best.pt (default: repo results/).",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--levels", default="0.05,0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--spectral-levels", default="0.3,0.5")
    parser.add_argument("--periods", default="4,8,16,32,64,100")
    parser.add_argument("--burst-lengths", default="2,5,10,25")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13579)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base_exp = parse_model_spec(args.models.split(",")[0].strip())[0]
    if args.step in ("4", "both"):
        out4 = Path(args.output) if args.output else ROOT / "results" / base_exp / "depth_gain_law"
        out4.mkdir(parents=True, exist_ok=True)
        run_step4(args, out4)
    if args.step in ("5", "both"):
        out5 = ROOT / "results/shd_matched_brf_mlp/spectral_insertion"
        out5.mkdir(parents=True, exist_ok=True)
        run_step5(args, out5)


if __name__ == "__main__":
    main()
