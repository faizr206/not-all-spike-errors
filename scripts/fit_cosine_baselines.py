#!/usr/bin/env python
"""Is the centered cosine the specific quantity?  Refit the probit law with
simpler predictors on the same condition pool as fit_cosine_accuracy_law.py.

Every predictor gets the same two-parameter probit, rel = Phi((z - z0) / w),
with z standardized and oriented so that larger z means less damage.

Two comparisons, because not every quantity was saved per sample:
  per-sample  edit budget p, uncentered cosine, centered cosine (and x(c))
  profile     computed from the test-set mean rate vector of the last hidden
              layer: total-rate change, relative L2 distance, uncentered and
              centered cosine.  All four share one aggregation level.

Scores: global fit; fit at p in {0.1, 0.3} and predict p = 0.5; one threshold
per dataset (shared w is not imposed); leave-one-dataset-out.  Confidence
intervals for the RMSE difference to the centered cosine resample whole models.

Outputs -> results/cosine_law_baselines/{scores.csv, conditions.csv, REPORT.md}
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fit_cosine_accuracy_law import fit_probit, load_conditions, snr_coordinate  # noqa: E402

OUT_DIR = ROOT / "results" / "cosine_law_baselines"
N_BOOT = 2000


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def add_predictors(conds: list[dict]) -> None:
    raw = {}
    for r in csv.DictReader(open(ROOT / "results/asymmetry_sweep_summary/all_experiments_scope_all.csv")):
        raw[(r["experiment"], r["op"], r["level"])] = float(r["cosine_raw_mean"])
    cache = {}
    for k in conds:
        exp = k["experiment"]
        if exp not in cache:
            cache[exp] = np.load(ROOT / "results" / exp / "asymmetry_analysis_sweep" / "arrays.npz")
        z = cache[exp]
        clean = z["clean_profile"].astype(float)
        edit = z[f"profile__{k['op']}__all__{k['level']}"].astype(float)
        ratio = max(edit.mean(), 1e-12) / max(clean.mean(), 1e-12)
        k["budget"] = float(k["level"])
        k["cos_raw"] = raw[(exp, k["op"], k["level"])]
        k["cos_c"] = k["cosine"]
        k["x_c"] = float(snr_coordinate(np.array(k["cosine"])))
        k["prof_rate_change"] = abs(float(np.log(ratio)))
        k["prof_l2"] = float(np.linalg.norm(edit - clean) / max(np.linalg.norm(clean), 1e-12))
        k["prof_cos_raw"] = cos(edit, clean)
        k["prof_cos_c"] = cos(edit - edit.mean(), clean - clean.mean())


# name -> (level, sign: +1 if larger means less damage, label)
PREDICTORS = {
    "budget": ("per-sample", -1, "edit budget p"),
    "cos_raw": ("per-sample", 1, "uncentered cosine"),
    "cos_c": ("per-sample", 1, "centered cosine c"),
    "x_c": ("per-sample", 1, "x = c/sqrt(1-c^2) (the law)"),
    "prof_rate_change": ("profile", -1, "total-rate change |log ratio|"),
    "prof_l2": ("profile", -1, "relative L2 distance"),
    "prof_cos_raw": ("profile", 1, "uncentered cosine"),
    "prof_cos_c": ("profile", 1, "centered cosine"),
}


def predict(z, rel, train, test):
    mu, sd = z[train].mean(), z[train].std()
    if sd < 1e-12:
        return np.full(int(test.sum()), rel[train].mean())
    s = (z - mu) / sd
    z0, w, _ = fit_probit(s[train], rel[train])
    return norm.cdf((s[test] - z0) / w)


def score(rel, pred):
    r = float(np.corrcoef(rel, pred)[0, 1]) if pred.std() > 1e-12 else float("nan")
    return r, float(np.sqrt(np.mean((rel - pred) ** 2)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conds = load_conditions()
    add_predictors(conds)
    rel = np.array([k["rel"] for k in conds])
    level = np.array([k["level"] for k in conds])
    ds = np.array([k["dataset"] for k in conds])
    exp = np.array([k["experiment"] for k in conds])
    everything = np.ones(len(conds), bool)

    preds = {}
    for name, (_, sign, _) in PREDICTORS.items():
        z = sign * np.array([k[name] for k in conds])
        p = {"global": predict(z, rel, everything, everything)}
        held = np.full(len(conds), np.nan)
        held[level == "0.5"] = predict(z, rel, level != "0.5", level == "0.5")
        p["heldout_p05"] = held
        per_ds, lodo = np.empty(len(conds)), np.empty(len(conds))
        for d in np.unique(ds):
            per_ds[ds == d] = predict(z, rel, ds == d, ds == d)
            lodo[ds == d] = predict(z, rel, ds != d, ds == d)
        p["per_dataset"], p["leave_dataset_out"] = per_ds, lodo
        preds[name] = p

    # model-level bootstrap of RMSE(predictor) - RMSE(centered cosine, same level)
    rng = np.random.default_rng(0)
    models = np.unique(exp)
    members = [np.flatnonzero(exp == m) for m in models]
    draws = [np.concatenate([members[i] for i in rng.integers(0, len(models), len(models))])
             for _ in range(N_BOOT)]

    rows = []
    for name, (agg, _, label) in PREDICTORS.items():
        ref = "x_c" if agg == "per-sample" else "prof_cos_c"
        for setting, p in preds[name].items():
            ok = ~np.isnan(p)
            r, rmse = score(rel[ok], p[ok])
            se, se_ref = (rel - p) ** 2, (rel - preds[ref][setting]) ** 2
            diff = [np.sqrt(se[i][ok[i]].mean()) - np.sqrt(se_ref[i][ok[i]].mean()) for i in draws]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append(dict(aggregation=agg, predictor=name, label=label, setting=setting,
                             n=int(ok.sum()), pearson_r=r, rmse=rmse, reference=ref,
                             rmse_minus_ref=rmse - score(rel[ok], preds[ref][setting][ok])[1],
                             diff_lo=float(lo), diff_hi=float(hi)))

    with open(OUT_DIR / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fields = ["experiment", "dataset", "op", "level", "rel", *PREDICTORS]
    with open(OUT_DIR / "conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(conds)

    lines = ["# Baseline predictors for the cosine law", "",
             f"{len(conds)} conditions, {len(models)} models. Generated by "
             "`scripts/fit_cosine_baselines.py`. dRMSE is against x(c) (per-sample) or the "
             "profile centered cosine (profile); 95% CI from resampling models.", ""]
    for setting in ("global", "heldout_p05", "per_dataset", "leave_dataset_out"):
        lines += [f"## {setting}", "", "| level | predictor | r | RMSE | dRMSE [95% CI] |",
                  "|---|---|---|---|---|"]
        for row in rows:
            if row["setting"] == setting:
                lines.append(f"| {row['aggregation']} | {row['label']} | {row['pearson_r']:.3f} | "
                             f"{row['rmse']:.3f} | {row['rmse_minus_ref']:+.3f} "
                             f"[{row['diff_lo']:+.3f}, {row['diff_hi']:+.3f}] |")
        lines.append("")
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
