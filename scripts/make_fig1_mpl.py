"""Figure 1 in plain matplotlib style: default rcParams, full axes boxes, subfigures with
suptitles, ax.set_title, bar_label, standard legend.

Usage: python3 scripts/make_fig1_mpl.py   -> paper and poster versions (paper palette)
       add --with-accuracy for panel (c), the median-accuracy bars
       python3 scripts/make_fig1_mpl.py palette tab10   -> the original colour schemes
Simulation (synthetic, illustrative) comes from make_fig1_v3.py.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig1_v3 as sim  # noqa: E402

mpl.rcdefaults()
ROOT = Path(__file__).resolve().parents[1]
OUT = {
    "paper": ROOT / "report/image/paper",
    "poster": ROOT / "report/image/poster",
}
LABEL = {"delete": "Deletion", "insert": "Insertion", "move": "Swap"}
ACC = {"delete": 0.93, "insert": 0.54, "move": 0.16}  # median relative accuracy, 13 families, p=0.5
KINDS = ["delete", "insert", "move"]
COLORS = {
    # same palette as the other paper figures (make_poster_figures.OP_COLOR)
    "paper": {"delete": "#185FA5", "insert": "#A32D2D", "move": "#444441", "ink": "#262b32"},
    "palette": {"delete": "#2f6fb0", "insert": "#d87644", "move": "#9b3f1c", "ink": "#262b32"},
    "tab10": {"delete": "tab:blue", "insert": "tab:orange", "move": "tab:red", "ink": "black"},
}
PANEL_C = "--with-accuracy" in sys.argv  # panel (c), the accuracy bars, is off by default
SIZE = {  # figsize (in), base font, title font, legend columns in (b)
    "paper": dict(figsize=(6.5, 3.1), fs=8, title=8, ncol=3, ratios=[1.12, 2.0],
                  titles=("(a) Leaky integrate-and-fire neuron",
                          "(b) One neuron when 50% of its input spikes are edited")),
    "poster": dict(figsize=(12, 4.8), fs=10, title=11, ncol=5, ratios=[1.1, 2.0],
                   titles=("(a) Leaky integrate-and-fire neuron",
                           "(b) One neuron when 50% of its input spikes are edited")),
}
if PANEL_C:
    SIZE["paper"].update(fs=7.5, title=8, ncol=3, ratios=[1.0, 2.0, 0.8],
                         titles=("(a) LIF neuron", "(b) One neuron, 50% of input spikes edited",
                                 "(c) Accuracy"))
    SIZE["poster"].update(ratios=[1.0, 2.0, 0.62],
                          titles=SIZE["poster"]["titles"] + (r"(c) Accuracy, $p = 0.5$",))
GHOST = "0.72"
T = sim.T
OUT_LO, OUT_HI = 1.32, 1.72  # output raster band, kept well clear of the threshold line
FALSE_Y = OUT_HI + 0.65  # marker above false output spikes in (b), with a gap above the tick


def trace(kind):
    """Membrane trace for plotting: the sample where V crosses threshold is drawn at V_th, so the
    reset drop ends at the threshold line instead of running up into the output spike."""
    t, v, _ = sim.SIM[kind]
    return t, np.minimum(v, sim.VTH)


def spikes_flat(kind):
    sp = sim.spikes(kind)
    get = lambda i: sorted(s for n in range(3) for s in sp[n][i])  # noqa: E731
    return get(0), get(1), get(2)  # kept, removed, added


def figure(scheme, target):
    col = COLORS[scheme]
    ink = col["ink"]
    sz = SIZE[target]
    fs, tfs = sz["fs"], sz["title"]
    mpl.rcParams.update({"pdf.fonttype": 42, "font.size": fs, "font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=sz["figsize"], layout="constrained")
    subs = fig.subfigures(1, len(sz["ratios"]), width_ratios=sz["ratios"], wspace=0.02)
    sfa, sfb = subs[0], subs[1]
    ta, tb = sz["titles"][:2]
    lw = 1.5 if target == "poster" else 1.0

    # ---------------- (a) ----------------
    sfa.suptitle(ta, fontweight="bold", fontsize=tfs)
    ax = sfa.subplots()
    TA = 46
    t, v = trace("primer")
    out = sim.SIM["primer"][2]
    m = t <= TA
    ax.plot(t[m], v[m], color=ink, lw=lw)
    ax.axhline(1.0, color="0.4", ls="--", lw=0.8)
    ax.vlines(out, OUT_LO, OUT_HI, color=ink, lw=1.6)
    ax.vlines(sim.PRIMER, -0.75, -0.4, color=ink, lw=1.0)
    arrow = dict(arrowstyle="->", color="0.3", lw=0.7, shrinkA=1, shrinkB=1)
    mid = (OUT_LO + OUT_HI) / 2
    ax.annotate("fire", xy=(10.6, mid), xytext=(14, mid), arrowprops=arrow, va="center")
    ax.annotate("reset", xy=(10.4, 0.3), xytext=(13, 0.3), arrowprops=arrow, va="center")
    ax.annotate("integrate", xy=(27.25, 0.55), xytext=(30, 0.9), arrowprops=arrow, va="center")
    ax.annotate("leak", xy=(35, 0.34), xytext=(38, 0.6), arrowprops=arrow, va="center")
    ax.set_xlim(0, TA)
    ax.set_ylim(-0.85, 1.85)
    ax.set_yticks([-0.575, 0, 1, (OUT_LO + OUT_HI) / 2], ["input", "0", r"$V_{\mathrm{th}}$", "output"])
    ax.set_xlabel("time step")
    ax.set_ylabel(r"membrane potential $V$")
    ax.text(0.5, -0.3, r"$V[t] = 0.9\,V[t-1] + \Sigma_i\, w_i\, s_i[t]$", transform=ax.transAxes,
            ha="center", va="top", fontsize=fs)

    # ---------------- (b) ----------------
    sfb.suptitle(tb, fontweight="bold", fontsize=tfs)
    axs = sfb.subplots(3, 1, sharex=True)
    t0, v0 = trace("clean")
    for ax, kd in zip(axs, KINDS):
        c = col[kd]
        ax.plot(t0, v0, color=GHOST, lw=lw * 0.8, label="clean response")
        t1, v1 = trace(kd)
        ax.plot(t1, v1, color=c, lw=lw * 0.9)
        ax.axhline(1.0, color="0.4", ls="--", lw=0.8)
        matched, false, missed = sim.classify(kd)
        ax.vlines(missed, OUT_LO, OUT_HI, color=GHOST, lw=1.6)
        ax.vlines(matched + false, OUT_LO, OUT_HI, color=c, lw=1.6)
        ax.plot(false, [FALSE_Y] * len(false), "v", color=c, ms=4.5 if target == "paper" else 7)
        kept, rm, ad = spikes_flat(kd)
        ax.vlines(rm, -0.75, -0.42, color=GHOST, lw=1.0)
        ax.vlines(kept, -0.75, -0.42, color=ink, lw=1.0)
        ax.vlines(ad, -0.75, -0.42, color=c, lw=1.2)
        ax.set_ylim(-0.85, FALSE_Y + 0.55)
        ax.set_xlim(0, T)
        ax.set_yticks([0, 1], ["0", r"$V_{\mathrm{th}}$"])
        ax.set_title(LABEL[kd], loc="left", color=c, fontweight="bold", fontsize=fs, pad=2)
    axs[-1].set_xlabel("time step")
    ms = 7 if target == "paper" else 10
    handles = [Line2D([], [], color=ink, marker="|", ls="none", ms=ms, mew=1.2, label="kept spike"),
               Line2D([], [], color=GHOST, marker="|", ls="none", ms=ms, mew=1.2, label="removed spike"),
               Line2D([], [], color=col["insert"], marker="|", ls="none", ms=ms, mew=1.4,
                      label="added spike"),
               Line2D([], [], color=GHOST, lw=1.2, label="clean response"),
               Line2D([], [], color=col["insert"], marker="v", ls="none", ms=ms * 0.6,
                      label="false output spike")]
    sfb.legend(handles=handles, loc="outside lower center", ncol=sz["ncol"], fontsize=fs * 0.9,
               handletextpad=0.3, columnspacing=1.0)

    # ---------------- (c) ----------------
    if PANEL_C:
        panel_c(subs[2], sz["titles"][2], col, ink, fs, tfs)

    name = "fig1_teaser" if scheme == "paper" else f"fig1_mpl_{scheme}"
    out = OUT[target]
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("saved", out / f"{name}.pdf")


def panel_c(sfc, tc, col, ink, fs, tfs):
    sfc.suptitle(tc, fontweight="bold", fontsize=tfs)
    ax = sfc.subplots()
    bars = ax.bar([LABEL[k] for k in KINDS], [ACC[k] for k in KINDS], color=[col[k] for k in KINDS],
                  edgecolor=ink, width=0.65, lw=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.axhline(1.0, color="0.4", ls="--", lw=0.8)
    ax.text(2.4, 1.02, "clean", ha="right", va="bottom", fontsize=fs * 0.9, color="0.3")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(r"median relative accuracy at $p = 0.5$" + "\n(13 feedforward families)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")


if __name__ == "__main__":
    schemes = [a for a in sys.argv[1:] if not a.startswith("--")] or ["paper"]
    for s in schemes:
        for target in ("paper", "poster"):
            figure(s, target)
