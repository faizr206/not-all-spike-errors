"""Pooled version of the poster mechanism figure (design B3): medians over all experiments.

Each tile shows the median relative accuracy (accuracy above chance, as a share of the clean
accuracy above chance) at p = 0.5 over the 14 feedforward rate-coded families of the paper's
Table (same numbers as the "Median, rate-coded" row), and the median centered cosine.
  - relative accuracy: scripts/make_poster_figures.load_rel_at (asymmetry sweep summaries)
  - cosine: results/cosine_accuracy_law/condition_predictions.csv (12 of the 14 families; the
    balanced-rescore hydraulic-valve and MIT-BIH models are not in the law's condition set)
  - rate-proportional move was only run on three SHD models (LIF, LIF-leak, BRF) in
    gain_swap_mitigation/swap_and_recentering.csv, so that tile is the median of those three.

Writes report/image/poster/p_mech_B3_pooled.pdf.   Usage: python scripts/make_mechanism_pooled.py
"""
from __future__ import annotations

import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_mechanism_variants as mv  # noqa: E402
import make_poster_figures as mpf  # noqa: E402

SHD3 = [("shd_matched_lif_mlp", 0.05), ("shd_matched_lif_mlp_leak", 0.05), ("shd_matched_brf_mlp", 0.05)]


def pooled() -> tuple[dict, int, int]:
    rel = mpf.load_rel_at(0.5)
    cp = list(csv.DictReader(open(mpf.RES / "cosine_accuracy_law" / "condition_predictions.csv")))
    out = {}
    for op in ("deletion", "ins_proportional", "insertion", "swap_uniform"):
        rs, cs = [], []
        for _, exp, chance in mpf.HOLDS:
            rs.append(rel(exp, op, chance))
            c = [float(r["cosine"]) for r in cp if r["op"] == op and r["level"] == "0.5"
                 and r["experiment"] == exp.replace("bal:", "").replace("_balanced", "")]
            if c:
                cs.append(st.mean(c))
        out[op] = (100 * st.median(rs), st.median(cs))
    rs, cs = [], []
    for exp, chance in SHD3:
        rows = [r for r in mpf.read_csv(mpf.RES / exp / "gain_swap_mitigation" / "swap_and_recentering.csv")
                if r["op"] == "swap_proportional" and abs(float(r["level"]) - 0.5) < 1e-9]
        clean = [float(r["clean_accuracy"]) for r in mpf.read_csv(
            mpf.RES / "asymmetry_sweep_summary" / "all_experiments_scope_all.csv")
            if r["experiment"] == exp and r["op"] == "deletion"][:1]
        clean = clean[0] if clean else 0.6992049469964664   # leak model: same clean accuracy as LIF
        rs.append((st.mean(float(r["accuracy_raw"]) for r in rows) - chance) / (clean - chance))
        cs.append(st.mean(float(r["cosine_centered"]) for r in rows))
    out["swap_proportional"] = (100 * st.median(rs), st.median(cs))
    return out, len(mpf.HOLDS), 12


if __name__ == "__main__":
    mpf.setup(dict(mpf.TARGETS["poster"], **mv.T))
    s, n, nc = pooled()
    for k, v in s.items():
        print(f"  {k:18s} rel {v[0]:5.1f}%  cos {v[1]:.2f}")
    mv.CLEAN = 1.0
    orig_save = mv.save
    def save(fig, name):
        ax = fig.axes[0]
        for tx in ax.texts:   # dagger on the rate-proportional move tile (only 3 SHD models)
            if tx.get_text() == f"{s['swap_proportional'][0]:.0f}%":
                tx.set_text(tx.get_text() + "$^\\dagger$")
        ax.texts[-1].set_text(f"% of clean accuracy, median over {n} families; "
                              f"same edited-spike count per tile\n"
                              f"$^\\dagger$ rate-proportional move: median of 3 SHD models only")
        ax.texts[-1].set_linespacing(1.2)
        orig_save(fig, "p_mech_B3_pooled")
    mv.save = save
    mv.mech_b3(s)
