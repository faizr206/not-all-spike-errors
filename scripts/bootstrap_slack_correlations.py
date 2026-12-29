"""Statistical uncertainty for the 30-pair cross-experiment correlation analysis.

Companion to scripts/make_slack_asymmetry_figure.py: rebuilds the exact same
join of the per-experiment threshold-slack census
(results/*/threshold_slack/slack_stats.csv) with
results/asymmetry_sweep_summary/derived_per_experiment.csv (n = 30
experiment x depth pairs), then quantifies uncertainty for the correlations
shown in that figure:

  * nonparametric bootstrap 95% CIs (10,000 resamples of the pairs, i.i.d.
    with replacement, fixed seed 12345) for every Pearson r and Spearman rho,
  * leave-one-family-out (LOFO) refits: drop ALL pairs of one family and
    recompute each correlation; report the min/max across left-out families
    (a large shift flags a leverage family).

Statistics computed (subsets: "all" = all 30 pairs, "non_imbalanced" = the 24
pairs excluding the unweighted MIT-BIH / hydraulic-valve models whose gaps are
masked by the majority-class artifact):

  (a) gap@p0.5 vs slack_median          - all + non_imbalanced
  (b) gap@p0.3 vs slack_median          - all + non_imbalanced
  (c) gap@p0.3 vs cos_insertion_p0.3    - all + non_imbalanced
  (d) gap@p0.5 vs cos_insertion_p0.5    - all + non_imbalanced
  (e) gap@p0.5 vs marginal_frac         - all

NOTE on sign convention: the derived CSV column ``gap_ins_minus_del_pXX``
actually contains acc(deletion) - acc(insertion), i.e. positive = insertion
worse.  This mirrors the figure script, which labels it "del - ins acc".

Writes results/slack_correlation_bootstrap/bootstrap_summary.csv with columns
statistic, subset, value, ci_lo, ci_hi, lofo_min, lofo_max, n and prints the
same table (plus a per-family LOFO detail block) to stdout.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
OUT_DIR = f"{ROOT}/results/slack_correlation_bootstrap"
OUT_CSV = f"{OUT_DIR}/bootstrap_summary.csv"

N_BOOT = 10_000
SEED = 12345

MASKED = {  # unweighted degenerate models: gap masked by majority-class artifact
    "mitbih_matched_lif_mlp",
    "mitbih_matched_lif_mlp_w512_d3",
    "mitbih_matched_lif_mlp_w512_d4",
    "hydraulic_valve_matched_lif_mlp",
    "hydraulic_valve_matched_lif_mlp_w512_d3",
    "hydraulic_valve_matched_lif_mlp_w512_d4",
}

FAMILIES = [  # prefix -> label; identical to make_slack_asymmetry_figure.py
    ("shd_matched_lif_mlp", "SHD (LIF)"),
    ("shd_matched_brf_mlp", "SHD (BRF)"),
    ("har_matched_lif_mlp", "HAR"),
    ("gasdrift_matched_lif_mlp", "gas drift"),
    ("hydraulic_leak_matched_lif_mlp", "hydr. leak"),
    ("hydraulic_accum_matched_lif_mlp", "hydr. accum."),
    ("hydraulic_cooler_matched_lif_mlp", "hydr. cooler"),
    ("hydraulic_stable_matched_lif_mlp", "hydr. stable"),
    ("mitbih_matched_lif_mlp", "MIT-BIH (unw., masked)"),
    ("hydraulic_valve_matched_lif_mlp", "valve (unw., masked)"),
]

# (name, y column, x column, subsets) -- gap columns are acc(del)-acc(ins)
ANALYSES = [
    ("gap_p0.5~slack_median", "gap_ins_minus_del_p0.5", "slack_median",
     ["all", "non_imbalanced"]),
    ("gap_p0.3~slack_median", "gap_ins_minus_del_p0.3", "slack_median",
     ["all", "non_imbalanced"]),
    ("gap_p0.3~cos_insertion_p0.3", "gap_ins_minus_del_p0.3", "cos_insertion_p0.3",
     ["all", "non_imbalanced"]),
    ("gap_p0.5~cos_insertion_p0.5", "gap_ins_minus_del_p0.5", "cos_insertion_p0.5",
     ["all", "non_imbalanced"]),
    ("gap_p0.5~marginal_frac", "gap_ins_minus_del_p0.5", "marginal_frac",
     ["all"]),
]


def family_of(experiment):
    for prefix, label in FAMILIES:
        if experiment.startswith(prefix):
            return label
    return None


def build_join():
    """Rebuild the 30-pair join exactly as make_slack_asymmetry_figure.py does."""
    slack = pd.concat(
        [pd.read_csv(f) for f in glob.glob(f"{ROOT}/results/*/threshold_slack/slack_stats.csv")],
        ignore_index=True,
    )
    agg = (
        slack.groupby("experiment")
        .agg(slack_median=("fire_median", "median"), marginal_frac=("marginal_frac", "mean"))
        .reset_index()
    )
    derived = pd.read_csv(f"{ROOT}/results/asymmetry_sweep_summary/derived_per_experiment.csv")
    derived["depth"] = derived["depth"].fillna(2).astype(int)
    m = derived.merge(agg, on="experiment", how="inner").dropna(
        subset=["gap_ins_minus_del_p0.5", "slack_median"]
    )
    m["family"] = m["experiment"].map(family_of)
    m = m.dropna(subset=["family"])
    m["masked"] = m["experiment"].isin(MASKED)
    return m


def _pearson_mat(x, y):
    """Row-wise Pearson correlation for 2-D x, y (one pair-set per row).

    Rows with zero variance in either variable yield NaN (degenerate
    bootstrap resample); these are dropped by nanpercentile.
    """
    xm = x - x.mean(axis=1, keepdims=True)
    ym = y - y.mean(axis=1, keepdims=True)
    den = np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xm * ym).sum(axis=1) / den


def bootstrap_ci(x, y, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap 95% CI for Pearson r and Spearman rho.

    Pairs are resampled i.i.d. with replacement. A fresh RNG seeded with
    ``seed`` is used per call so each CI is independently reproducible.
    Spearman is computed as Pearson on average ranks (identical to
    scipy.stats.spearmanr for these data).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb, yb = x[idx], y[idx]
    r_boot = _pearson_mat(xb, yb)
    rho_boot = _pearson_mat(stats.rankdata(xb, axis=1), stats.rankdata(yb, axis=1))
    r_lo, r_hi = np.nanpercentile(r_boot, [2.5, 97.5])
    rho_lo, rho_hi = np.nanpercentile(rho_boot, [2.5, 97.5])
    return (r_lo, r_hi), (rho_lo, rho_hi)


def point_estimates(x, y):
    """Full-sample Pearson r and Spearman rho via scipy (as in the figure script)."""
    pr, _ = stats.pearsonr(x, y)
    sr, _ = stats.spearmanr(x, y)
    return pr, sr


def main():
    m = build_join()
    print(f"joined experiment-depth pairs: n = {len(m)}")

    rows = []
    lofo_detail = []  # (analysis, subset, left-out family, pearson, spearman, n)

    for name, ycol, xcol, subsets in ANALYSES:
        for subset in subsets:
            sub = m if subset == "all" else m[~m["masked"]]
            s = sub.dropna(subset=[xcol, ycol])
            if len(s) < 3:
                continue
            x = s[xcol].to_numpy(float)
            y = s[ycol].to_numpy(float)

            pr, sr = point_estimates(x, y)
            (r_lo, r_hi), (rho_lo, rho_hi) = bootstrap_ci(x, y)

            # leave-one-family-out refits over families present in this subset
            lofo = {}
            for fam in sorted(s["family"].unique()):
                keep = s[s["family"] != fam]
                if len(keep) < 3:
                    continue
                kpr, ksr = point_estimates(
                    keep[xcol].to_numpy(float), keep[ycol].to_numpy(float)
                )
                lofo[fam] = (kpr, ksr, len(keep))
                lofo_detail.append((name, subset, fam, kpr, ksr, len(keep)))

            pr_vals = [v[0] for v in lofo.values()]
            sr_vals = [v[1] for v in lofo.values()]
            rows.append(
                dict(statistic=f"pearson_r:{name}", subset=subset, value=pr,
                     ci_lo=r_lo, ci_hi=r_hi,
                     lofo_min=min(pr_vals), lofo_max=max(pr_vals), n=len(s))
            )
            rows.append(
                dict(statistic=f"spearman_rho:{name}", subset=subset, value=sr,
                     ci_lo=rho_lo, ci_hi=rho_hi,
                     lofo_min=min(sr_vals), lofo_max=max(sr_vals), n=len(s))
            )

    out = pd.DataFrame(
        rows, columns=["statistic", "subset", "value", "ci_lo", "ci_hi",
                       "lofo_min", "lofo_max", "n"]
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, float_format="%.6f")

    # formatted stdout table
    print(f"\nbootstrap: {N_BOOT} resamples, seed {SEED}; LOFO = leave-one-family-out")
    hdr = (f"{'statistic':38s} {'subset':14s} {'value':>7s} {'ci_lo':>7s} "
           f"{'ci_hi':>7s} {'lofo_min':>8s} {'lofo_max':>8s} {'n':>3s}")
    print(hdr)
    print("-" * len(hdr))
    for _, r in out.iterrows():
        print(
            f"{r['statistic']:38s} {r['subset']:14s} {r['value']:+7.3f} "
            f"{r['ci_lo']:+7.3f} {r['ci_hi']:+7.3f} {r['lofo_min']:+8.3f} "
            f"{r['lofo_max']:+8.3f} {int(r['n']):3d}"
        )
    print(f"\nwrote {OUT_CSV}")

    # per-family LOFO detail (which family moves each correlation)
    print("\nleave-one-family-out detail (correlation when family is dropped):")
    print(f"{'statistic':38s} {'subset':14s} {'left-out family':26s} {'r':>7s} {'rho':>7s} {'n':>3s}")
    print("-" * 100)
    for name, subset, fam, kpr, ksr, kn in lofo_detail:
        print(f"{name:38s} {subset:14s} {fam:26s} {kpr:+7.3f} {ksr:+7.3f} {kn:3d}")


if __name__ == "__main__":
    main()
