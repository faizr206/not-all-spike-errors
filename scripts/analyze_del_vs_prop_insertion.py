"""Deletion vs rate-proportional insertion: where the gap comes from.

Uses only existing results:
  - results/asymmetry_sweep_summary/all_experiments_scope_all.csv  (five-op battery)
  - results/depth_response_multifamily/*/depth_gain_law.csv         (per-layer rates, logit slope)
  - results/cosine_accuracy_law/condition_predictions.csv            (law residuals)

Writes results/del_vs_prop_insertion/{gap_by_model.csv, gap_by_depth.csv,
saturation_bins.csv, law_residuals.csv, REPORT.md}.
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "del_vs_prop_insertion"
OUT.mkdir(exist_ok=True)

# Imbalanced (masked by accuracy) and ceiling-saturated families are excluded.
EXCLUDE = "mitbih|valve|cooler|dvsgesture"


def depth_of(name):
    m = re.search(r"_d(\d)", name)
    return int(m.group(1)) if m else 2


# 1. Gap per model from the five-op battery -----------------------------------
d = pd.read_csv(RES / "asymmetry_sweep_summary/all_experiments_scope_all.csv")
d = d[d.neuron.isin(["lif", "brf"]) & d.experiment.str.contains("mlp")]
# *_w512_d2 duplicates the base depth-2 run of the same family; drop it.
d = d[~d.experiment.str.contains("geometric|seed|ratebp|w256|w1024|sqrtbal|w512_d2")]
d = d.drop_duplicates(["experiment", "op", "level"])
d["D"] = d.experiment.map(depth_of)
rows = []
for (exp, neuron, D, clean), g in d.groupby(["experiment", "neuron", "D", "clean_accuracy"]):
    g = g.set_index(["op", "level"])
    for p in (0.3, 0.5):
        try:
            rows.append(dict(
                experiment=exp, neuron=neuron, depth=D, p=p, clean=clean,
                acc_del=g.loc[("deletion", p), "accuracy_mean"],
                acc_ip=g.loc[("ins_proportional", p), "accuracy_mean"],
                cos_del=g.loc[("deletion", p), "cosine_centered_mean"],
                cos_ip=g.loc[("ins_proportional", p), "cosine_centered_mean"],
            ))
        except KeyError:
            pass
gap = pd.DataFrame(rows)
gap["gap"] = gap.acc_del - gap.acc_ip
gap["dcos"] = gap.cos_del - gap.cos_ip
gap.to_csv(OUT / "gap_by_model.csv", index=False)
gk = gap[~gap.experiment.str.contains(EXCLUDE)]
by_depth = gk.groupby(["neuron", "p", "depth"]).agg(
    gap=("gap", "mean"), dcos=("dcos", "mean"), n=("gap", "size")).reset_index()
by_depth.to_csv(OUT / "gap_by_depth.csv", index=False)
lif = gk[gk.neuron == "lif"]
r_gap = pearsonr(lif.gap / lif.clean, lif.dcos)[0]
rho_gap = spearmanr(lif.gap / lif.clean, lif.dcos)[0]

# 2. Gain down vs gain up: last-layer rate and logit gain ---------------------
gl = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / "depth_response_multifamily/*/depth_gain_law.csv"))])
gl = gl[~gl.experiment.str.contains("cooler")]
gl = gl.groupby(["experiment", "depth", "op", "level"]).mean(numeric_only=True).reset_index()


def last(r, col):
    for i in (3, 2, 1):
        v = r.get(f"{col}_hidden{i}")
        if pd.notna(v):
            return v
    return np.nan


gl["rate_last"] = gl.apply(lambda r: last(r, "rate"), axis=1)
gl["amp_last"] = gl.apply(lambda r: last(r, "amp"), axis=1)
gl["rel_clean"] = gl.accuracy / gl.clean_acc
gl["logit_over_amp"] = gl.logit_slope / gl.amp_last
ip = gl[gl.op == "ins_proportional"].copy()
ip["rate_bin"] = pd.cut(ip.rate_last, [0, 0.3, 0.45, 0.6, 0.7, 1.0])
bins = ip.groupby("rate_bin", observed=True).agg(
    rel_clean=("rel_clean", "mean"), cosine=("cosine_centered", "mean"),
    logit_over_amp=("logit_over_amp", "mean"), n=("rel_clean", "size")).reset_index()
bins.to_csv(OUT / "saturation_bins.csv", index=False)
rho_ip_cos = spearmanr(ip.rel_clean, ip.cosine_centered)[0]
rho_ip_rate = spearmanr(ip.rel_clean, ip.rate_last)[0]

# 3. Law residuals at matched cosine ------------------------------------------
c = pd.read_csv(RES / "cosine_accuracy_law/condition_predictions.csv")
c = c[c.experiment.str.contains("mlp") & ~c.experiment.str.contains("mitbih|valve|cooler|geometric|ratebp|sqrtbal")]
c["D"] = c.experiment.map(depth_of)
c["resid"] = c.rel - c.rel_pred_global
c = c[c.level >= 0.3]
resid = c.pivot_table(index=["neuron", "D"], columns="op", values="resid", aggfunc="mean")
resid.to_csv(OUT / "law_residuals.csv")

with open(OUT / "REPORT.md", "w") as f:
    f.write("# Deletion vs rate-proportional insertion\n\n")
    f.write(f"Excluded families: {EXCLUDE}\n\n## Gap (del - prop ins) by depth\n\n")
    f.write(by_depth.round(3).to_markdown(index=False))
    f.write(f"\n\nLIF: relative gap vs (cos_del - cos_ip): r = {r_gap:.2f}, rho = {rho_gap:.2f}, n = {len(lif)}\n\n")
    f.write("## Prop. insertion vs last-layer rate (depth-gain-law runs, cooler excluded)\n\n")
    f.write(bins.round(3).to_markdown(index=False))
    f.write(f"\n\nrel_clean ~ cosine rho = {rho_ip_cos:.2f}; rel_clean ~ last-layer rate rho = {rho_ip_rate:.2f}; n = {len(ip)}\n\n")
    f.write("## Cosine-law residuals (rel - rel_pred_global), p >= 0.3\n\n")
    f.write(resid.round(3).to_markdown())
    f.write("\n")
print((OUT / "REPORT.md").read_text())
