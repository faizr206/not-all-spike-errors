"""Cross-family layer-response figure (extends summary_report.tex Section depththeory).

Joins the depth_gain_law.csv artifacts of the SHD LIF deep dive, the six additional LIF
families (results/depth_response_multifamily/<fam>/), and the matched SHD BRF network into
one layer-response account:

  (a) measured per-layer response factor rho (edit factor stripped) vs the cumulative input
      factor the layer saw, log-log, with the identity line; median elasticities annotated
      for the LIF pool and for BRF;
  (b) cumulative readout-facing amplification G (last hidden stage) vs depth at p = 0.3,
      against the naive (1 +/- p)^depth compounding curves;
  (c) direction preservation (centered cosine) vs budget at depth 4: LIF family mean band vs
      BRF.

Outputs:
  results/depth_response_multifamily/elasticities.csv
  report/image/sum_depth_response_multifamily.png
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_IMG = ROOT / "report/image/sum_depth_response_multifamily.png"
OUT_CSV = ROOT / "results/depth_response_multifamily/elasticities.csv"

SOURCES = {  # label -> (csv path, neuron, color)
    "SHD": ("results/shd_matched_lif_mlp/depth_gain_law/depth_gain_law.csv", "LIF"),
    "HAR": ("results/depth_response_multifamily/har/depth_gain_law.csv", "LIF"),
    "gas drift": ("results/depth_response_multifamily/gasdrift/depth_gain_law.csv", "LIF"),
    "hyd. leak": ("results/depth_response_multifamily/hydraulic_leak/depth_gain_law.csv", "LIF"),
    "hyd. stable": ("results/depth_response_multifamily/hydraulic_stable/depth_gain_law.csv", "LIF"),
    "hyd. accumulator": ("results/depth_response_multifamily/hydraulic_accum/depth_gain_law.csv", "LIF"),
    "hyd. cooler": ("results/depth_response_multifamily/hydraulic_cooler/depth_gain_law.csv", "LIF"),
    "SHD BRF": ("results/shd_matched_brf_mlp/depth_gain_law/depth_gain_law.csv", "BRF"),
}
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]
DEPTHS = [2, 3, 4]
P_CASCADE = 0.3
C_INS, C_DEL, C_BRF = "#b2182b", "#2166ac", "black"


def load(path: Path):
    agg = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        key = (r["op"], float(r["level"]), int(r["depth"]))
        for fld in ("accuracy", "cosine_centered", "logit_slope"):
            agg[key][fld].append(float(r[fld]))
        for L in range(4):
            if r.get(f"amp_hidden{L}", "") != "":
                agg[key][f"amp{L}"].append(float(r[f"amp_hidden{L}"]))
    return {k: {f: float(np.mean(v)) for f, v in fld.items()} for k, fld in agg.items()}


def response_points(mean):
    """(input factor, response factor) pairs and elasticities, mirrors make_depth_asymmetry_figure."""
    pts = {"deletion": [], "ins_proportional": []}
    elas = {"deletion": [], "ins_proportional": []}
    for depth in DEPTHS:
        for lv in LEVELS:
            for op in pts:
                key = (op, lv, depth)
                if key not in mean:
                    continue
                c = 1 + lv if op == "ins_proportional" else 1 - lv
                amps = [mean[key][f"amp{L}"] for L in range(depth) if f"amp{L}" in mean[key]]
                for L in range(1, depth):
                    if L >= len(amps):
                        break
                    inp, rho = amps[L - 1], amps[L] / c
                    pts[op].append((inp, rho))
                    if inp > 0 and rho > 0:
                        elas[op].append(math.log(rho) / math.log(inp))
    return pts, elas


def main():
    data = {}
    for label, (path, neuron) in SOURCES.items():
        p = ROOT / path
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        data[label] = (load(p), neuron)

    elas_rows, pts_all = [], {}
    for label, (mean, neuron) in data.items():
        pts, elas = response_points(mean)
        pts_all[label] = (pts, neuron)
        for op in ("deletion", "ins_proportional"):
            if elas[op]:
                elas_rows.append(
                    dict(family=label, neuron=neuron, op=op,
                         median_elasticity=float(np.median(elas[op])),
                         n_points=len(elas[op]))
                )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["family", "neuron", "op", "median_elasticity", "n_points"])
        w.writeheader()
        w.writerows(elas_rows)

    lif = {lb: v for lb, v in pts_all.items() if v[1] == "LIF"}
    brf_label = next(lb for lb, v in pts_all.items() if v[1] == "BRF")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    colors = plt.cm.tab10.colors

    # (a) layer response function: all families, identity line, pooled medians
    ax = axes[0]
    lims = [0.2, 4.0]
    ax.plot(lims, lims, color="0.4", lw=1.2, ls=(0, (4, 3)), zorder=1)
    for i, (label, (pts, _)) in enumerate(lif.items()):
        is_shd = label == "SHD"
        for op, mk in (("deletion", "o"), ("ins_proportional", "^")):
            if pts[op]:
                xs, ys = zip(*pts[op])
                ax.scatter(xs, ys, s=34 if is_shd else 16, marker=mk,
                           color=colors[i % 10], alpha=0.9 if is_shd else 0.5,
                           edgecolor="black" if is_shd else "none",
                           lw=0.7 if is_shd else 0.0, zorder=4 if is_shd else 3)
    bpts, _ = pts_all[brf_label]
    for op, mk in (("deletion", "o"), ("ins_proportional", "^")):
        if bpts[op]:
            xs, ys = zip(*bpts[op])
            ax.scatter(xs, ys, s=52, marker=mk, facecolor="none", edgecolor=C_BRF,
                       lw=1.6, zorder=5)
    med = {(n, op): float(np.median([e for lb, (pt, nn) in pts_all.items() if nn == n
                                     for e in response_elas(pt, op)]))
           for n in ("LIF", "BRF") for op in ("deletion", "ins_proportional")}
    ax.text(0.03, 0.97, "pooled median elasticity", transform=ax.transAxes,
            fontsize=8.5, va="top", style="italic")
    ax.text(0.03, 0.90, f"LIF deletion: $e_\\downarrow\\approx{med[('LIF','deletion')]:.2f}$",
            transform=ax.transAxes, fontsize=9, color=C_DEL, va="top")
    ax.text(0.03, 0.83, f"LIF insertion: $e_\\uparrow\\approx{med[('LIF','ins_proportional')]:.2f}$"
            " (SHD alone: 1.14)", transform=ax.transAxes, fontsize=9, color=C_INS, va="top")
    ax.text(0.03, 0.76, f"BRF deletion: $e_\\downarrow\\approx{med[('BRF','deletion')]:.2f}$",
            transform=ax.transAxes, fontsize=9, color=C_DEL, va="top", fontweight="bold")
    ax.text(0.03, 0.69, f"BRF insertion: $e_\\uparrow\\approx{med[('BRF','ins_proportional')]:.2f}$",
            transform=ax.transAxes, fontsize=9, color=C_INS, va="top", fontweight="bold")
    ax.plot([], [], "o", color="0.3", ms=5, label="deletion (LIF families)")
    ax.plot([], [], "^", color="0.3", ms=5, label="prop. insertion (LIF families)")
    ax.plot([], [], "o", mfc="none", mec=C_BRF, ms=8, mew=1.6, label="deletion (BRF)")
    ax.plot([], [], "^", mfc="none", mec=C_BRF, ms=8, mew=1.6, label="prop. insertion (BRF)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lims); ax.set_ylim(lims)
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3]); ax.set_xticklabels(["0.3", "0.5", "0.7", "1", "1.5", "2", "3"])
    ax.set_yticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3]); ax.set_yticklabels(["0.3", "0.5", "0.7", "1", "1.5", "2", "3"])
    ax.set_xlabel("input factor seen by a layer (cumulative)")
    ax.set_ylabel(r"layer response factor  ($\rho = $ amp$/c$)")
    ax.set_title("(a) loss is absorbed everywhere;\ngain amplification is SHD-specific", fontsize=10)
    ax.grid(alpha=0.25, which="major", lw=0.4)
    ax.legend(fontsize=7.5, loc="lower right")

    # (b) cumulative readout-facing amplification vs depth at p = 0.3
    ax = axes[1]
    xs = np.arange(1, 5)
    for sign, c in ((1, C_INS), (-1, C_DEL)):
        naive = [(1 + sign * P_CASCADE) ** d for d in xs]
        ax.plot(xs, naive, "--", color=c, lw=1.2, alpha=0.7,
                label=f"naive $(1{'+' if sign > 0 else '-'}{P_CASCADE:g})^d$")
    for i, (label, (mean, neuron)) in enumerate(data.items()):
        col = C_BRF if neuron == "BRF" else colors[i % 10]
        for op, mk, ls in (("deletion", "o", "-"), ("ins_proportional", "^", "--")):
            g = []
            for d in DEPTHS:
                key = (op, P_CASCADE, d)
                amps = [mean[key][f"amp{L}"] for L in range(d) if f"amp{L}" in mean[key]]
                g.append(amps[-1] if amps else np.nan)
            emph = neuron == "BRF" or label == "SHD"
            lw = 2.8 if neuron == "BRF" else (2.4 if label == "SHD" else 1.5)
            ax.plot(DEPTHS, g, mk + ls, color=col, lw=lw, ms=7 if emph else 4.5,
                    alpha=1.0 if emph else 0.7,
                    markeredgecolor="black" if label == "SHD" and neuron == "LIF" else col)
    ax.plot([], [], "^--", color="0.35", lw=1.5, label="prop. insertion (LIF families)")
    ax.plot([], [], "o-", color="0.35", lw=1.5, label="deletion (LIF families)")
    ax.plot([], [], "^--", color=C_BRF, lw=2.8, label="prop. insertion (BRF)")
    ax.plot([], [], "o-", color=C_BRF, lw=2.8, label="deletion (BRF)")
    ax.set_xlabel("depth")
    ax.set_ylabel(r"cumulative rate amplification $G$ (last stage, $p=0.3$)")
    ax.set_title("(b) only SHD tracks naive compounding;\nBRF's cascade is flat", fontsize=10)
    ax.set_yscale("log")
    ax.set_yticks([0.4, 0.6, 1.0, 1.5, 2.0, 3.0])
    ax.set_yticklabels(["0.4", "0.6", "1.0", "1.5", "2.0", "3.0"])
    ax.set_xticks(DEPTHS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # (c) direction preservation vs budget at depth 4: LIF band vs BRF
    ax = axes[2]
    for op, c, mk in (("deletion", C_DEL, "o"), ("ins_proportional", C_INS, "^")):
        curves = np.array([[mean[(op, lv, 4)]["cosine_centered"] for lv in LEVELS]
                           for label, (mean, neuron) in data.items() if neuron == "LIF"])
        ax.fill_between(LEVELS, curves.min(0), curves.max(0), color=c, alpha=0.15)
        first = op == "deletion"
        ax.plot(LEVELS, curves.mean(0), mk + "-", color=c, lw=2.2,
                label="LIF mean (band = family range)" if first else None)
        ax.plot(LEVELS, [data[brf_label][0][(op, lv, 4)]["cosine_centered"] for lv in LEVELS],
                mk + "--", color=C_BRF, lw=2.2,
                label="BRF depth 4" if first else None)
    ax.set_xlabel(r"budget $p$")
    ax.set_ylabel("centered cosine at depth 4")
    ax.set_title("(c) direction at depth 4: gain absorption keeps\nBRF insertion off the ceiling", fontsize=10)
    ax.set_ylim(0.35, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Layer-response account across seven LIF families and BRF", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_IMG, dpi=200, bbox_inches="tight")
    print("wrote", OUT_IMG)
    for r in elas_rows:
        print(f"{r['family']:>18s} {r['neuron']} {r['op']:>18s} e={r['median_elasticity']:+.3f} (n={r['n_points']})")


def response_elas(pts, op):
    return [math.log(y) / math.log(x) for x, y in pts[op] if x > 0 and y > 0 and x != 1.0]


if __name__ == "__main__":
    main()
