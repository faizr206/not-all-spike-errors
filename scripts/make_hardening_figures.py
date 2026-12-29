"""Figures for the paper-hardening batch (scripts/submit_hardening.sh).

  hardening_depth_seeds.png  deletion / proportional / uniform insertion at
                             p=0.5 vs depth, mean +- std over seeds 42/43/44
  hardening_recurrent.png    five-op dose response of the recurrent SHD LIF
                             and BRF models, plus the cosine-law check

Also prints how the recurrent conditions sit against the fitted cosine law
(x0 = 1.113, w = 0.843 after DVS-Lip; summary report Section sec:cosinelaw).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, pearsonr

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "hardening_summary"
OUT_DIR = ROOT / "report" / "image"
X0, W = 1.1130, 0.8433  # results/cosine_accuracy_law/fit_parameters.csv
CHANCE = 0.05  # SHD, 20 classes

OPS = [
    ("deletion", "deletion (uniform)", "tab:blue", "o-"),
    ("ins_proportional", "insertion (rate-prop.)", "tab:orange", "^-"),
    ("insertion", "insertion (uniform)", "tab:red", "s-"),
    ("del_countmatched", "deletion (count-matched)", "tab:purple", "d--"),
    ("swap_uniform", "swap (count-preserving)", "tab:gray", "x--"),
]
FAMILY_LABEL = {"shd": "SHD", "har": "UCI HAR", "hydraulic_leak": "Hydraulic leakage"}


def depth_seed_figure() -> None:
    rows = list(csv.DictReader((SUMMARY / "depth_seeds_agg.csv").open()))
    fams = ["shd", "har", "hydraulic_leak"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, fam in zip(axes, fams):
        sub = sorted((r for r in rows if r["family"] == fam), key=lambda r: int(r["depth"]))
        depths = [int(r["depth"]) for r in sub]
        clean = np.array([float(r["clean_mean"]) for r in sub])
        for key, label, color, style in OPS[:3]:
            mean = np.array([float(r[f"{key}_acc_mean"]) for r in sub])
            std = np.array([float(r[f"{key}_acc_std"]) for r in sub])
            ax.errorbar(depths, 100 * mean / clean, yerr=100 * std / clean, fmt=style,
                        color=color, capsize=3, lw=1.8, ms=6, label=label)
        ax.axhline(100, color="gray", ls=":", lw=1)
        ax.set_title(FAMILY_LABEL[fam])
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("hidden depth")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"accuracy / clean at $p=0.5$ (%)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Depth effect across three seeds (42/43/44; error bars = std over seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hardening_depth_seeds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_battery(exp: str) -> tuple[float, list[dict]]:
    folder = ROOT / "results" / exp / "asymmetry_analysis"
    clean = float(json.loads((folder / "asymmetry_meta.json").read_text())["clean_accuracy"])
    rows = [r for r in csv.DictReader((folder / "asymmetry_summary.csv").open())
            if r.get("scope", "all") == "all"]
    return clean, rows


def recurrent_figure() -> None:
    models = [("shd_matched_lif", "Recurrent LIF (SHD)"), ("shd_matched_brf", "Recurrent BRF (SHD)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    law_pts = {}
    for ax, (exp, title) in zip(axes[:2], models):
        clean, rows = read_battery(exp)
        for key, label, color, style in OPS:
            sub = sorted((r for r in rows if r["op"] == key), key=lambda r: float(r["level"]))
            lv = [0.0] + [float(r["level"]) for r in sub]
            acc = [clean] + [float(r["accuracy_mean"]) for r in sub]
            ax.plot(lv, 100 * np.array(acc), style, color=color, label=label, lw=1.6, ms=5)
            for r in sub:
                c = float(r["cosine_centered_mean"])
                rel = (float(r["accuracy_mean"]) - CHANCE) / (clean - CHANCE)
                law_pts.setdefault(exp, []).append((c, rel, key))
        ax.axhline(100 * CHANCE, color="gray", ls=":", lw=1)
        ax.set_title(f"{title}, clean {100 * clean:.1f}%")
        ax.set_xlabel(r"edit budget $p$")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("accuracy (%)")
    axes[1].legend(fontsize=7.5, loc="lower left")

    ax = axes[2]
    cs = np.linspace(0.3, 0.995, 200)
    ax.plot(cs, norm.cdf((cs / np.sqrt(1 - cs**2) - X0) / W), "k-", lw=2,
            label="fitted law (feedforward pool)")
    for (exp, title), marker in zip(models, ("o", "s")):
        pts = law_pts[exp]
        for key, _, color, _ in OPS:
            sel = [(c, r) for c, r, k in pts if k == key]
            ax.scatter([c for c, _ in sel], [r for _, r in sel], marker=marker,
                       color=color, s=26, alpha=0.85, edgecolor="none")
        ax.scatter([], [], marker=marker, color="k", label=title.split(" (")[0])
    ax.set_xlabel(r"centered cosine $c$")
    ax.set_ylabel("relative accuracy")
    ax.set_title("Recurrent models vs. the cosine law")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hardening_recurrent.png", dpi=200, bbox_inches="tight")
    (OUT_DIR / "paper").mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / "paper" / "fig_recurrent_3panel.pdf", bbox_inches="tight")
    plt.close(fig)

    for exp, _ in models:
        c = np.array([p[0] for p in law_pts[exp]])
        rel = np.array([p[1] for p in law_pts[exp]])
        pred = norm.cdf((c / np.sqrt(1 - c**2) - X0) / W)
        r, _ = pearsonr(pred, rel)
        rmse = float(np.sqrt(np.mean((pred - rel) ** 2)))
        bias = float(np.mean(rel - pred))
        print(f"{exp}: n={len(c)} law r={r:.2f} RMSE={rmse:.3f} mean(measured-pred)={bias:+.3f}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    depth_seed_figure()
    recurrent_figure()
    print("wrote", OUT_DIR / "hardening_depth_seeds.png", OUT_DIR / "hardening_recurrent.png")
