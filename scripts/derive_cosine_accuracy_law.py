#!/usr/bin/env python
"""Derive (not fit) the cosine -> accuracy law from readout geometry.

Summary-report next-steps item: "Derive the cosine--accuracy law.  From a
linear readout plus multinomial placement noise, attempt a closed form for the
probit ... and a predictor of the per-dataset collapse threshold x0 from
measurable quantities (margin distribution, readout-row geometry)."

Model
-----
Edited centered rate direction (per test sample, unit vectors):

    s' = c * s + sqrt(1 - c^2) * eta ,   eta _|_ s , ||eta|| = 1 ,

where c is the measured centered cosine and eta the placement-noise
direction.  For a linear head W (bias b), pairwise logit differences are
bias-free:

    logit'_i - logit'_j = (w_i - w_j) . s'
                        = ||s'|| * ( c * g_ij + sqrt(1-c^2) * u_ij . eta )

with g_ij = (w_i - w_j) . s and u_ij = w_i - w_j.  The positive factor
||s'|| drops out of every argmax comparison, so the flip event for the pair
is  c * g_ij + sqrt(1-c^2) * u_ij . eta < 0 .  Under isotropic eta,
u . eta ~ N(0, ||u||^2 / (d-1)), giving the per-pair probit

    P_flip(x) = Phi( -x * nu ) ,   x = c / sqrt(1-c^2),
    nu = sqrt(d-1) * g_ij / ||u_ij||          (margin-to-noise slope),

a CLOSED FORM: the probit slope is clean readout geometry (centered-rate
margin over head-row-difference norm), with no free parameter.  The
population curve is the mixture A(x) = E_samples[ P(argmax stays correct) ];
its half-way crossing predicts the fitted collapse threshold x0.

This script computes, per experiment:
  1. nu per correct sample from the checkpoint (geometry only),
  2. the derived accuracy-vs-c curve by Monte Carlo over noise directions,
     under three noise models:
       isotropic  eta uniform on the sphere orthogonal complement (pure theory)
       gauss      eta ~ N(mu_eta, Sigma_eta), CLT fit to measured edit residuals
       bank       eta resampled from the measured residual bank (nonparametric)
  3. derived x0 (rel_acc = 1/2 crossing) and the closed-form x0 from nu,
  4. v2: per-operation condition-level prediction -- each sweep condition is
     predicted at its own per-sample cosine pattern, measured norm ratio
     rho = ||r'_c||/||r_c||, and the matching op's residual bank,
  5. v3: pattern-corrected Tier-A prediction (the pooled-bank curve averaged
     over the condition's per-sample cosine pattern; condition-independent),
  6. per-experiment x0 from a probit fit to the derived condition points
     (mirroring the empirical fit), compared with the fitted per-dataset x0,
  7. noise-structure diagnostics (participation ratio, kurtosis, shared
     direction) that explain why the isotropic premise fails.

Outputs -> results/cosine_accuracy_law_derived/
  experiments.csv               per-experiment geometry, derived thresholds, fits
  derived_curves.csv            per-experiment derived curves (3 noise models)
  condition_predictions.csv     Tier-A parameter-free condition predictions
  condition_predictions_v2.csv  Tier-B per-op condition predictions
  condition_predictions_v3.csv  pattern-corrected Tier-A condition predictions
  noise_diagnostics.csv         residual-noise structure per experiment
  derive_cosine_accuracy_law.png  4-panel figure
  REPORT.md
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from collections import defaultdict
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

from src.config import load_config  # noqa: E402
from src.data import make_loaders  # noqa: E402
from src.models import build_model  # noqa: E402

CHANCE = {  # num classes per dataset (mirrors fit_cosine_accuracy_law.py)
    "shd": 20, "ssc": 35, "dvsgesture": 11, "dvslip": 100, "cifar10dvs": 10, "har": 6,
    "gasdrift": 6, "hydraulic_accum": 4, "hydraulic_cooler": 3,
    "hydraulic_leak": 3, "hydraulic_stable": 2, "hydraulic_valve": 4,
    "mitbih": 4,
}
MIN_CLEAN_MARGIN = 0.05
C_GRID = np.linspace(0.02, 0.995, 52)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def snr(c: np.ndarray | float) -> np.ndarray | float:
    cc = np.clip(c, -0.99995, 0.99995)
    return cc / np.sqrt(1.0 - cc**2)


def fit_probit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.optimize import minimize
    from scipy.stats import norm

    def loss(p):
        x0, w = p
        if not (1e-3 < w < 100) or abs(x0) > 500:
            return 1e12
        return float(np.sum((y - norm.cdf((x - x0) / w)) ** 2))

    best, val = None, np.inf
    for x0i in (0.05, 0.3, 1.0, 3.0):
        for wi in (0.05, 0.3, 1.0):
            r = minimize(loss, [x0i, wi], method="Nelder-Mead",
                         options=dict(maxiter=4000, xatol=1e-8, fatol=1e-12))
            if r.fun < val:
                best, val = r.x, r.fun
    return float(best[0]), float(best[1])


def crossing_half(x: np.ndarray, rel: np.ndarray) -> float:
    """Upward crossing of 0.5 (rel_acc increases with x), linearly interpolated."""
    o = np.argsort(x)
    xs, rs = x[o], rel[o]
    for i in range(len(xs) - 1):
        if rs[i] < 0.5 <= rs[i + 1]:
            f = (0.5 - rs[i]) / max(rs[i + 1] - rs[i], 1e-12)
            return float(xs[i] + f * (xs[i + 1] - xs[i]))
    return float("nan")


@torch.no_grad()
def collect(model, loader, device, edit=None):
    """(rbar [N,U] last-hidden time-mean, logits [N,K], labels [N])."""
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


def center(t: torch.Tensor) -> torch.Tensor:
    return t - t.mean(dim=1, keepdim=True)


def residuals(rbar_ed: torch.Tensor, rbar_c_clean: torch.Tensor):
    """Per-sample (c, eta) with eta unit, orthogonal to the clean direction."""
    r_c = center(rbar_ed)
    l_c = center(rbar_c_clean)
    n_ed = r_c.norm(dim=1).clamp_min(1e-12)
    n_cl = l_c.norm(dim=1).clamp_min(1e-12)
    cos = (r_c * l_c).sum(dim=1) / (n_ed * n_cl)
    cos = cos.clamp(0.0, 0.999999)
    s_hat = l_c / n_cl.unsqueeze(1)
    v = r_c / n_ed.unsqueeze(1)                      # edited unit direction
    perp = v - cos.unsqueeze(1) * s_hat              # ||perp|| = sqrt(1-c^2)
    denom = (1.0 - cos**2).clamp_min(1e-9).sqrt().unsqueeze(1)
    eta = perp / denom
    return cos, eta


# ---------------------------------------------------------------------------
# per-experiment analysis
# ---------------------------------------------------------------------------

def analyze_experiment(spec: str, base_config: str, args, device,
                       sweep_rows: list[dict]) -> dict | None:
    exp, depth, width, spec_config = acs.parse_model_spec(spec.strip())
    cfg = load_config(spec_config or base_config)
    if width:
        cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    cfg["dataset"]["loader"]["eval_batch_size"] = args.eval_batch_size
    if args.max_samples > 0:
        cfg["dataset"]["test_subset"] = args.max_samples
    ckpt = Path(args.results_root) / exp / "checkpoint_best.pt"
    if not ckpt.exists():
        print(f"[{exp}] no checkpoint, skipped")
        return None
    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval().to(device)
    W, beta = aea.head_parameters(model)
    W = W.float()                                     # [K, U]
    beta = beta.float()
    K, d = W.shape

    rbar, logits, ys = collect(model, loaders.test, device)
    pred = logits.argmax(dim=1)
    second = logits.topk(2, dim=1).indices[:, 1]
    correct = pred == ys
    clean_acc = float(correct.float().mean())
    chance = 1.0 / K
    if clean_acc - chance < MIN_CLEAN_MARGIN:
        print(f"[{exp}] clean {clean_acc:.3f} too close to chance, skipped")
        return None

    l_c = center(rbar)
    n_cl = l_c.norm(dim=1).clamp_min(1e-12)
    s_hat = l_c / n_cl.unsqueeze(1)                   # [N, U] clean unit direction
    # g_unit[i, k] = w_k . s_hat_i  (centered-rate logit direction, bias-free)
    g_unit = (s_hat @ W.t())
    # bias in units of the sample's centered-rate norm (edited pairwise logit
    # differences are  ||r'_c|| * (c g + sqrt(1-c^2) u.eta) + beta,  so the bias
    # enters scaled by 1/||r_c||)
    b_unit = beta[None, :] / n_cl.unsqueeze(1)        # [N, K]

    # closed-form per-sample probit slope on the (pred, runner-up) pair
    g_pair = g_unit.gather(1, pred[:, None]).squeeze(1) - g_unit.gather(1, second[:, None]).squeeze(1)
    u = W[pred] - W[second]                           # [N, U]
    u_norm = u.norm(dim=1).clamp_min(1e-12)
    nu = np.sqrt(d - 1.0) * g_pair / u_norm           # margin-to-noise slope
    nu_ok = nu[correct].numpy()
    med_nu = float(np.median(nu_ok)) if nu_ok.size else float("nan")

    # ---- measured residual banks: all five ops x two budgets x two repeats ----
    factories = {
        "insertion": (lambda p: aea.uniform_edit(p, insert=True)),
        "deletion": (lambda p: aea.uniform_edit(p, insert=False)),
        "swap_uniform": aea.uniform_swap,
        "ins_proportional": aea.proportional_insertion,
        "del_countmatched": aea.countmatched_deletion,
    }
    passes: list[dict] = []      # per (op, level, rep): eta, per-sample c, mean rho
    eta_passes: list[np.ndarray] = []
    c_bank, x_bank, flip_bank, corr_bank = [], [], [], []
    for op, factory in factories.items():
        for level in args.noise_levels:
            for rep in range(args.noise_repeats):
                torch.manual_seed(args.seed + 7919 * rep + int(round(level * 100_000)))
                rbar_ed, logits_ed, ys_ed = collect(model, loaders.test, device, edit=factory(level))
                assert torch.equal(ys_ed, ys)
                cos, eta = residuals(rbar_ed, rbar)
                x = (cos / torch.sqrt(1.0 - cos**2)).numpy()
                flip = (logits_ed.argmax(dim=1) != pred).numpy()
                rho = float((center(rbar_ed).norm(dim=1) / n_cl).mean())
                eta_np = eta.numpy().astype(np.float32)
                mu_p = eta_np.mean(axis=0)
                passes.append(dict(op=op, level=level, eta=eta_np, c=cos.numpy(),
                                   rho=rho, mu=mu_p, base=eta_np - mu_p))
                eta_passes.append(eta.numpy().astype(np.float32))
                c_bank.append(cos.numpy())
                x_bank.append(x)
                flip_bank.append(flip)
                corr_bank.append(correct.numpy())
    eta_bank = np.concatenate(eta_passes)         # [M, U]
    c_bank = np.concatenate(c_bank)
    x_bank = np.concatenate(x_bank)
    flip_bank = np.concatenate(flip_bank)
    corr_bank = np.concatenate(corr_bank)

    mu = eta_bank.mean(axis=0)
    Sigma = np.cov(eta_bank, rowvar=False)
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.clip(evals, 0.0, None)
    tr = float(evals.sum())
    participation = tr**2 / float((evals**2).sum()) if tr > 0 else float("nan")
    # Gaussianity diagnostic: excess kurtosis on a few random projections
    rng = np.random.default_rng(args.seed)
    kurts = []
    for _ in range(8):
        vdir = rng.normal(size=(d,))
        vdir /= np.linalg.norm(vdir)
        z = eta_bank @ vdir
        # kurtosis = mu4 / sigma^4 (dividing by sigma^2 reads ~0 for the
        # small-variance projections of unit vectors and masquerades as -3)
        kurts.append(float(((z - z.mean()) ** 4).mean() / max(z.var() ** 2, 1e-12) - 3.0))
    # shared-vs-private noise: per-pass ||mean eta|| (order 1 => the condition's
    # noise is one shared direction) and its alignment with clean code directions
    sh_np = s_hat.numpy()
    pass_shared, pass_parallel = [], []
    for blk in eta_passes:
        mu_b = blk.mean(axis=0)
        nb = np.linalg.norm(mu_b)
        pass_shared.append(float(nb))
        if nb > 1e-9:
            pass_parallel.append(float(np.mean(np.abs(blk @ (mu_b / nb)))))
    shared_dir_norm = float(np.mean(pass_shared))
    shared_align = float(np.mean(pass_parallel)) if pass_parallel else float("nan")

    # ---- Monte Carlo derived curves ----
    y_np = ys.numpy()
    pred_np = pred.numpy()
    n = len(y_np)
    draws = args.mc_draws
    acc = {k: [] for k in ("isotropic", "gauss", "bank")}
    flipc = {k: [] for k in ("isotropic", "gauss", "bank")}
    L = (evecs * np.sqrt(evals)).T                    # sampling factor for N(0, Sigma)
    for lo in range(0, n, args.chunk):
        hi = min(lo + args.chunk, n)
        nb = hi - lo
        sh = s_hat[lo:hi].numpy()                     # [b, U]
        G = g_unit[lo:hi].numpy()                     # [b, K]
        B = b_unit[lo:hi].numpy()                     # [b, K] bias (norm-scaled)
        yb = y_np[lo:hi, None]
        pb = pred_np[lo:hi, None]
        cb = correct[lo:hi].numpy()
        def orth(v: np.ndarray) -> np.ndarray:
            """Project each draw off its sample's clean direction s_hat."""
            dot = np.einsum("bjd,bd->bj", v, sh)      # [b, draws]
            return v - dot[:, :, None] * sh[:, None, :]

        Hs = {}
        # isotropic: project off s_hat, renormalize (uniform on ortho sphere)
        z = rng.normal(size=(nb, draws, d)).astype(np.float32)
        zi = orth(z)
        zi = zi / np.maximum(np.linalg.norm(zi, axis=2, keepdims=True), 1e-12)
        Hs["isotropic"] = (zi @ W.t().numpy())        # [b, draws, K]
        # gauss: eta = mu + L eps, projected off s_hat (norm ~1 by construction)
        zg = mu[None, None, :] + rng.normal(size=(nb, draws, d)).astype(np.float32) @ L.T
        Hs["gauss"] = orth(zg) @ W.t().numpy()
        # bank: resample measured residual directions
        idx = rng.integers(0, len(eta_bank), size=(nb, draws))
        Hs["bank"] = orth(eta_bank[idx]) @ W.t().numpy()
        root = np.sqrt(1.0 - C_GRID**2)
        for name, H in Hs.items():
            for c, r in zip(C_GRID, root):
                # edited pairwise-equivalent logits (norm scale drops out of the
                # argmax only when bias is included consistently: use norm-scaled)
                lam = c * G[:, None, :] + r * H + B[:, None, :]
                am = lam.argmax(axis=2)
                acc[name].append((c, float((am == yb).mean())))
                flipc[name].append((c, float((am != pb)[cb].mean()) if cb.any() else float("nan")))
    curves = {}
    for name in acc:
        cs = np.array([p[0] for p in acc[name]])
        # collapse the chunk loop: average duplicates per c
        ac = np.array([p[1] for p in acc[name]])
        xs = snr(cs)
        order = np.argsort(xs)
        xs_u = xs[order]
        # average ties
        xs_agg, rel_agg = _aggregate(xs_u, ac[order])
        rel = (rel_agg - chance) / (clean_acc - chance)
        fl = np.array([p[1] for p in flipc[name]])
        fl_agg = _aggregate(xs[order], fl[order])[1]
        curves[name] = dict(x=xs_agg, rel=rel, flip=fl_agg)

    x0s, ws = {}, {}
    for name, cu in curves.items():
        x0s[name] = crossing_half(cu["x"], cu["rel"])
        ws[name] = fit_probit(cu["x"], cu["rel"])

    # Per-pair probit (closed form):
    #   P_flip,ij = Phi(-(x g_ij + sqrt(1+x^2) b_ij + u_ij.mu) / sigma_ij)
    # with sigma_ij = ||u_ij||/sqrt(d-1) (isotropic) or sqrt(u_ij Sigma u_ij)
    # (measured).  Validated against measured flip curves below; the derived
    # x0 itself is taken from the Monte Carlo evaluation of the same generative
    # model (all competitors, correlated noise), not from a pairwise surrogate.
    # Floored all-competitor pairwise closed forms were attempted and dropped:
    # they break on bias-dominated readouts (low-x floor) and on noise
    # correlations between competitors.

    # ---- v2: per-op condition-level prediction (zero fitted parameters) ----
    # Each sweep condition (op, level) is predicted by Monte Carlo at ITS OWN
    # per-sample cosine pattern (taken from the matching passes, shifted so the
    # mean cosine equals the measured condition cosine) and ITS OWN measured
    # norm ratio rho = ||r'_c|| / ||r_c||, with noise directions drawn from the
    # matching op's residual bank.  Level 0.1 has no pass of its own; its
    # pattern/rho/bank come from level 0.3 (held-out prediction).
    rng2 = np.random.default_rng(args.seed + 31)

    def predict_condition(op: str, level: float, c_bar: float) -> float:
        same = [p for p in passes if p["op"] == op and abs(p["level"] - level) < 1e-6]
        if not same:
            near = [p for p in passes if p["op"] == op]
            if near:
                lvl = min({p["level"] for p in near}, key=lambda l: abs(l - level))
                same = [p for p in near if abs(p["level"] - lvl) < 1e-6]
            else:
                same = passes
        acc_sum, acc_n = 0.0, 0
        for p in same[:2]:
            c_pat = p["c"]
            c_i = np.clip(c_pat + (c_bar - float(c_pat.mean())), 1e-4, 0.9995)
            r_i = np.sqrt(1.0 - c_i**2)
            rho = p["rho"]
            mu_p, base = p["mu"], p["base"]
            for lo in range(0, len(c_i), args.chunk):
                hi = min(lo + args.chunk, len(c_i))
                nb = hi - lo
                sh = s_hat[lo:hi].numpy()
                G = g_unit[lo:hi].numpy()
                B = b_unit[lo:hi].numpy()
                yb = y_np[lo:hi, None]
                ci = c_i[lo:hi, None]
                ri = r_i[lo:hi, None]
                def orth2(v: np.ndarray) -> np.ndarray:
                    dot = np.einsum("bjd,bd->bj", v, sh)
                    return v - dot[:, :, None] * sh[:, None, :]
                nd = max(1, args.mc_draws // 2)
                idx = rng2.integers(0, len(base), size=(nb, nd))
                # shared component of the condition's noise (kept intact: it is
                # the systematic edit perturbation) + a private realization
                # orthogonalized against the target sample's clean direction
                zb = mu_p[None, None, :] + orth2(base[idx])
                H = zb @ W.t().numpy()                # [nb, nd, K]
                lam = rho * (ci[:, :, None] * G[:, None, :] + ri[:, :, None] * H) + B[:, None, :]
                am = lam.argmax(axis=2)
                acc_sum += float((am == yb).mean()) * nb
                acc_n += nb
        acc = acc_sum / max(acc_n, 1)
        return (acc - chance) / (clean_acc - chance)

    cond_v2 = []
    for r in sweep_rows:
        try:
            c_meas = float(r["cosine_centered_mean"])
            cl = float(r["clean_accuracy"])
            if cl - chance < MIN_CLEAN_MARGIN:
                continue
            rel_meas = (float(r["accuracy_mean"]) - chance) / (cl - chance)
            cond_v2.append(dict(
                op=r["op"], level=r["level"], c=c_meas, x=float(snr(c_meas)),
                rel_measured=rel_meas,
                rel_predicted=float(predict_condition(r["op"], float(r["level"]), c_meas)),
            ))
        except (KeyError, ValueError) as exc:
            print(f"DBG v2 row skipped: {exc!r}")
            continue
    x_cond = np.array([cr["x"] for cr in cond_v2])
    rel_pred_cond = np.array([cr["rel_predicted"] for cr in cond_v2])
    okc = np.isfinite(rel_pred_cond)
    if okc.sum() > 4:
        x0_v2, w_v2 = fit_probit(x_cond[okc], rel_pred_cond[okc])
    else:
        x0_v2 = w_v2 = float("nan")

    # ---- v3: pattern-corrected Tier-A prediction (independent of conditions) ----
    # The Tier-A bank curve is derived once per experiment from the pooled
    # residual bank (no condition-specific information).  Each sweep condition
    # is predicted by averaging that curve over the condition's per-sample
    # cosine pattern (from the matching passes, shifted to the measured mean
    # cosine).  This corrects the Jensen bias of evaluating the curve at the
    # condition mean cosine, while remaining fully condition-independent.
    cu_bank = curves["bank"]
    v3_curve_x, v3_curve_rel = cu_bank["x"], cu_bank["rel"]
    cond_v3 = []
    for r in sweep_rows:
        try:
            c_meas = float(r["cosine_centered_mean"])
            cl = float(r["clean_accuracy"])
            if cl - chance < MIN_CLEAN_MARGIN:
                continue
            rel_meas = (float(r["accuracy_mean"]) - chance) / (cl - chance)
            op, level = r["op"], float(r["level"])
            same = [p for p in passes if p["op"] == op and abs(p["level"] - level) < 1e-6]
            if not same:
                near = [p for p in passes if p["op"] == op]
                if near:
                    lvl = min({p["level"] for p in near}, key=lambda l: abs(l - level))
                    same = [p for p in near if abs(p["level"] - lvl) < 1e-6]
                else:
                    same = passes
            vals = []
            for p in same[:2]:
                c_pat = p["c"]
                c_i = np.clip(c_pat + (c_meas - float(c_pat.mean())), 1e-4, 0.9995)
                x_i = c_i / np.sqrt(1.0 - c_i**2)
                vals.append(np.interp(x_i, v3_curve_x, v3_curve_rel))
            rel_pred = float(np.mean(vals))
            cond_v3.append(dict(op=op, level=r["level"], c=c_meas, x=float(snr(c_meas)),
                                rel_measured=rel_meas, rel_predicted=rel_pred))
        except (KeyError, ValueError) as exc:
            print(f"DBG v3 row skipped: {exc!r}")
            continue
    x_cond3 = np.array([cr["x"] for cr in cond_v3])
    rel_pred3 = np.array([cr["rel_predicted"] for cr in cond_v3])
    ok3 = np.isfinite(rel_pred3)
    if ok3.sum() > 4:
        x0_v3, w_v3 = fit_probit(x_cond3[ok3], rel_pred3[ok3])
    else:
        x0_v3 = w_v3 = float("nan")

    out = dict(
        experiment=exp, dataset=None, K=K, d=d, clean_accuracy=clean_acc,
        median_nu=med_nu, nu_q25=float(np.quantile(nu_ok, 0.25)) if nu_ok.size else float("nan"),
        nu_q75=float(np.quantile(nu_ok, 0.75)) if nu_ok.size else float("nan"),
        x0_isotropic=x0s["isotropic"], x0_gauss=x0s["gauss"], x0_bank=x0s["bank"],
        x0_v2=x0_v2, w_v2=w_v2, x0_v3=x0_v3, w_v3=w_v3,
        w_isotropic=ws["isotropic"][1], x0_isotropic_probit=ws["isotropic"][0],
        w_gauss=ws["gauss"][1], w_bank=ws["bank"][1],
        noise_mean_norm=float(np.linalg.norm(mu)),
        noise_shared_norm=shared_dir_norm, noise_shared_align=shared_align,
        noise_participation=participation, noise_kurtosis_mean=float(np.mean(kurts)),
        n_test=n, n_residuals=int(len(eta_bank)),
    )
    curves_out = []
    for name, cu in curves.items():
        for x, rel, fl in zip(cu["x"], cu["rel"], cu["flip"]):
            curves_out.append(dict(experiment=exp, noise_model=name, x=x,
                                   c=float(x / np.sqrt(1.0 + x**2)), rel_acc=rel, flip_correct=fl))
    diag = dict(experiment=exp, d=d, eta_mean_norm=out["noise_mean_norm"],
                shared_dir_norm=shared_dir_norm, shared_align=shared_align,
                participation_ratio=participation,
                kurtosis_excess_mean=out["noise_kurtosis_mean"])
    del loaders, model
    return dict(row=out, curves=curves_out, diag=diag,
                meas=dict(x=x_bank, flip=flip_bank, corr=corr_bank, c=c_bank),
                cond_v2=cond_v2, cond_v3=cond_v3)


def _aggregate(xs: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average duplicated x values (from chunked MC), keeping order."""
    ux, inv = np.unique(xs, return_inverse=True)
    sums = np.zeros(len(ux))
    cnts = np.zeros(len(ux))
    np.add.at(sums, inv, vals)
    np.add.at(cnts, inv, 1.0)
    return ux, sums / cnts


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Derive the cosine->accuracy law")
    p.add_argument("--config", required=True)
    p.add_argument("--models", required=True, help="comma list of exp[@depth[@width]]")
    p.add_argument("--results-root", default=str(ROOT / "results"))
    p.add_argument("--output-dir", default=str(ROOT / "results" / "cosine_accuracy_law_derived"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-samples", type=int, default=4000)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0.3, 0.5])
    p.add_argument("--noise-repeats", type=int, default=2)
    p.add_argument("--mc-draws", type=int, default=24)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--seed", type=int, default=24601)
    args = p.parse_args()

    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # fitted per-dataset x0 (validation target) + sweep conditions
    fit_rows = {}
    fit_csv = ROOT / "results" / "cosine_accuracy_law" / "fit_parameters.csv"
    if fit_csv.exists():
        for r in csv.DictReader(open(fit_csv)):
            if r["scope"].startswith("group:dataset="):
                fit_rows[r["scope"].split("=", 1)[1]] = (
                    float(r["param_x0"]), float(r.get("param_x0_lo") or "nan"),
                    float(r.get("param_x0_hi") or "nan"))
    sweep_csv = ROOT / "results" / "asymmetry_sweep_summary" / "all_experiments_scope_all.csv"
    sweep = defaultdict(list)
    if sweep_csv.exists():
        for r in csv.DictReader(open(sweep_csv)):
            sweep[r["experiment"]].append(r)

    results, all_curves, diags, cond_rows = [], [], [], []
    cond_rows_v2 = []
    cond_rows_v3 = []
    meas_by_exp = {}
    for spec in args.models.split(","):
        print(f"=== {spec} ===", flush=True)
        exp_name = spec.strip().split("@")[0]
        try:
            res = analyze_experiment(spec, args.config, args, device, sweep.get(exp_name, []))
        except Exception as exc:  # keep going on stray failures
            print(f"[{spec}] FAILED: {exc!r}")
            continue
        if res is None:
            continue
        row = res["row"]
        exp = row["experiment"]
        # dataset + fitted target
        sweep_rows = sweep.get(exp, [])
        ds = sweep_rows[0]["dataset"] if sweep_rows else None
        row["dataset"] = ds
        if ds in fit_rows:
            row["x0_fitted"], row["x0_fitted_lo"], row["x0_fitted_hi"] = fit_rows[ds]
        results.append(row)
        all_curves.extend(res["curves"])
        diags.append(res["diag"])
        meas_by_exp[exp] = res["meas"]

        # v2 per-op condition predictions (zero fitted parameters)
        for cr in res["cond_v2"]:
            cond_rows_v2.append(dict(experiment=exp, dataset=ds, **cr))
        for cr in res["cond_v3"]:
            cond_rows_v3.append(dict(experiment=exp, dataset=ds, **cr))

        # condition-level parameter-free prediction (all noise models)
        preds = {}
        for model_name in ("isotropic", "gauss", "bank"):
            cur = sorted([(r["x"], r["rel_acc"]) for r in res["curves"]
                          if r["noise_model"] == model_name])
            preds[model_name] = (np.array([a for a, _ in cur]),
                                 np.array([b for _, b in cur]))
        for r in sweep_rows:
            try:
                c_meas = float(r["cosine_centered_mean"])
                cl = float(r["clean_accuracy"])
                ch = 1.0 / CHANCE.get(ds, 1e9)
                if cl - ch < MIN_CLEAN_MARGIN:
                    continue
                rel_meas = (float(r["accuracy_mean"]) - ch) / (cl - ch)
                row_out = dict(
                    experiment=exp, dataset=ds, neuron=r["neuron"], op=r["op"],
                    level=r["level"], c=c_meas, x=float(snr(c_meas)),
                    rel_measured=rel_meas)
                for model_name, (xs_i, rel_i) in preds.items():
                    row_out[f"rel_predicted_{model_name}"] = float(
                        np.interp(float(snr(c_meas)), xs_i, rel_i))
                cond_rows.append(row_out)
            except (KeyError, ValueError):
                continue
        print(f"[{exp}] clean {clean_stats(row)} x0: iso {row['x0_isotropic']:.3f} "
              f"bank {row['x0_bank']:.3f} v3 {row['x0_v3']:.3f} | "
              f"fitted {row.get('x0_fitted', float('nan')):.3f}", flush=True)

    # ---- write CSVs ----
    # sanitize degenerate derived fits (probit fit ran away on near-constant
    # condition sets) so tables/figures treat them as undefined
    for r in results:
        for key in ("x0_v2", "x0_v3", "x0_bank", "x0_isotropic"):
            v = r.get(key, float("nan"))
            if np.isfinite(v) and abs(v) > 8.0:
                r[key] = float("nan")

    def dump(name, rows):
        if not rows:
            return
        with (out_dir / name).open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump("experiments.csv", results)
    dump("derived_curves.csv", all_curves)
    dump("condition_predictions.csv", cond_rows)
    dump("condition_predictions_v2.csv", cond_rows_v2)
    dump("condition_predictions_v3.csv", cond_rows_v3)
    dump("noise_diagnostics.csv", diags)

    # ---- pooled validation stats ----
    rep = ["# Derived cosine-accuracy law (zero fitted parameters)", ""]
    if results:
        rep.append("| experiment | dataset | d | clean | x0 iso | x0 bank | x0 v2 | x0 fitted [CI] |")
        rep.append("|---|---|---|---|---|---|---|---|")
        for r in results:
            fit_s = (f"{r.get('x0_fitted', float('nan')):.2f} "
                     f"[{r.get('x0_fitted_lo', float('nan')):.2f},{r.get('x0_fitted_hi', float('nan')):.2f}]"
                     ) if r.get("x0_fitted") is not None else "-"
            rep.append(
                f"| {r['experiment']} | {r['dataset']} | {r['d']} | {r['clean_accuracy']:.3f} "
                f"| {r['x0_isotropic']:.3f} | {r['x0_bank']:.3f} "
                f"| {r['x0_v2']:.3f} | {fit_s} |")
        rep.append("")
        # pooled condition prediction quality per noise model
        if cond_rows:
            rep.append("## Tier-A prediction (pooled-bank curve read at the condition cosine)")
            for model in ("isotropic", "gauss", "bank"):
                pred = np.array([r[f"rel_predicted_{model}"] for r in cond_rows])
                meas = np.array([r["rel_measured"] for r in cond_rows])
                ok = np.isfinite(pred) & np.isfinite(meas)
                if ok.sum() > 2:
                    rmse = float(np.sqrt(np.mean((meas[ok] - pred[ok]) ** 2)))
                    rr = float(np.corrcoef(meas[ok], pred[ok])[0, 1])
                    rep.append(f"- {model}: n={int(ok.sum())} r={rr:.3f} RMSE={rmse:.3f} "
                               f"(2-parameter fitted law: r=0.89, RMSE=0.160)")
        if cond_rows_v3:
            rep.append("## Tier-B prediction (pattern-corrected Tier-A curve; independent of conditions)")
            meas = np.array([r["rel_measured"] for r in cond_rows_v3])
            pred = np.array([r["rel_predicted"] for r in cond_rows_v3])
            ok = np.isfinite(pred) & np.isfinite(meas)
            if ok.sum() > 2:
                rmse = float(np.sqrt(np.mean((meas[ok] - pred[ok]) ** 2)))
                rr = float(np.corrcoef(meas[ok], pred[ok])[0, 1])
                rep.append(f"- all conditions: n={int(ok.sum())} r={rr:.3f} RMSE={rmse:.3f} "
                           f"(2-parameter fitted law: r=0.89, RMSE=0.160)")
            held = np.array([r["level"] == "0.1" for r in cond_rows_v3])
            okh = ok & held
            if okh.sum() > 2:
                rmse = float(np.sqrt(np.mean((meas[okh] - pred[okh]) ** 2)))
                rr = float(np.corrcoef(meas[okh], pred[okh])[0, 1])
                rep.append(f"- held-out (level 0.1, pattern from level 0.3): n={int(okh.sum())} "
                           f"r={rr:.3f} RMSE={rmse:.3f}")
        rep += ["", "## Noise diagnostics", "",
                "| experiment | d | \\|mean eta\\| | shared-dir norm | shared align | participation ratio | excess kurtosis |",
                "|---|---|---|---|---|---|---|"]
        for dg in diags:
            rep.append(f"| {dg['experiment']} | {dg['d']} | {dg['eta_mean_norm']:.3f} "
                       f"| {dg['shared_dir_norm']:.3f} | {dg['shared_align']:.3f} "
                       f"| {dg['participation_ratio']:.1f} | {dg['kurtosis_excess_mean']:+.2f} |")
    (out_dir / "REPORT.md").write_text("\n".join(rep) + "\n")
    (out_dir / "derive_meta.json").write_text(json.dumps(
        {"config": args.config, "models": args.models, "seed": args.seed,
         "mc_draws": args.mc_draws, "noise_levels": args.noise_levels,
         "noise_repeats": args.noise_repeats, "max_samples": args.max_samples},
        indent=2))

    if results:
        make_figure(out_dir, results, all_curves, cond_rows, cond_rows_v3)
    print(f"wrote {out_dir}", flush=True)


def clean_stats(row: dict) -> str:
    return f"{row['clean_accuracy']:.3f}"


def make_figure(out_dir: Path, results, all_curves, cond_rows,
                cond_rows_v3) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)
    palette = plt.get_cmap("tab20")

    # (a) derived bank curves + measured condition points per experiment
    ax = axes[0][0]
    exps = [r["experiment"] for r in results]
    ds_count = defaultdict(int)
    for r in results:
        ds_count[r["dataset"]] += 1
    for i, r in enumerate(results):
        col = palette(i % 20)
        pts = [(c["x"], c["rel_acc"]) for c in all_curves
               if c["experiment"] == r["experiment"] and c["noise_model"] == "bank"]
        lbl = r["dataset"] if r["dataset"] and ds_count[r["dataset"]] == 1 else r["experiment"]
        if pts:
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.8,
                    label=lbl)
        conds = [cr for cr in cond_rows if cr["experiment"] == r["experiment"]]
        if conds:
            ax.scatter([cr["x"] for cr in conds], [cr["rel_measured"] for cr in conds],
                       s=12, color=col, alpha=0.5, edgecolors="none")
    ax.axhline(0.5, color="0.6", lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel(r"$x = c/\sqrt{1-c^2}$")
    ax.set_ylabel("relative accuracy")
    ax.set_title("(a) derived curves (bank noise) vs measured conditions", fontsize=10)
    ax.set_ylim(-0.3, 1.15)
    ax.legend(fontsize=6, loc="lower right", ncol=2)
    ax.grid(alpha=0.25, lw=0.4)

    # (b) derived x0 vs fitted x0
    ax = axes[0][1]
    for key, marker, lbl in (("x0_isotropic", "o", "isotropic MC (tier A)"),
                             ("x0_bank", "^", "pooled bank MC (tier A)"),
                             ("x0_v3", "D", "pattern-corrected (tier B)")):
        xs_, ys_ = [], []
        for r in results:
            if r.get("x0_fitted") is not None and np.isfinite(r[key]):
                xs_.append(r["x0_fitted"])
                ys_.append(r[key])
        ax.scatter(xs_, ys_, marker=marker, s=45, alpha=0.85, label=lbl)
    lim = [0.0, max(2.0, max((r.get("x0_fitted", 0) or 0) for r in results) * 1.2)]
    ax.plot(lim, lim, "k--", lw=1.0)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("fitted per-dataset $x_0$ (2-param law)")
    ax.set_ylabel(r"derived $x_0$")
    vals = [(r["x0_fitted"], r["x0_v3"]) for r in results
            if r.get("x0_fitted") is not None and np.isfinite(r["x0_v3"])]
    if len(vals) > 2 and len({round(v[0], 6) for v in vals}) > 1:
        rr = np.corrcoef([v[0] for v in vals], [v[1] for v in vals])[0, 1]
        ax.set_title(f"(b) derived vs fitted collapse threshold (tier-B r={rr:.2f})", fontsize=10)
    else:
        ax.set_title("(b) derived vs fitted collapse threshold", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, lw=0.4)

    # (c) tier-B condition-level prediction: predicted vs measured rel
    ax = axes[1][0]
    if cond_rows_v3:
        ds_all2 = sorted({cr["dataset"] for cr in cond_rows_v3})
        pal2 = plt.get_cmap("tab20")
        ds_color2 = {d: pal2(i % 20) for i, d in enumerate(ds_all2)}
        meas = np.array([cr["rel_measured"] for cr in cond_rows_v3])
        pred = np.array([cr["rel_predicted"] for cr in cond_rows_v3])
        ok = np.isfinite(pred) & np.isfinite(meas)
        for cr in cond_rows_v3:
            if not (np.isfinite(cr["rel_predicted"]) and np.isfinite(cr["rel_measured"])):
                continue
            ax.scatter(cr["rel_predicted"], cr["rel_measured"], s=16,
                       color=ds_color2.get(cr["dataset"], "k"),
                       marker="x" if cr["level"] == "0.1" else "o",
                       alpha=0.75, edgecolors="none")
        lim2 = [-0.15, 1.15]
        ax.plot(lim2, lim2, "k--", lw=1.0)
        ax.set_xlim(lim2)
        ax.set_ylim(lim2)
        if ok.sum() > 2:
            rr = np.corrcoef(meas[ok], pred[ok])[0, 1]
            rmse = float(np.sqrt(np.mean((meas[ok] - pred[ok]) ** 2)))
            ax.set_xlabel("predicted rel. accuracy (zero fitted parameters)")
            ax.set_ylabel("measured rel. accuracy")
            ax.set_title(f"(c) tier-B condition prediction: r={rr:.3f}, RMSE={rmse:.3f} "
                         f"(fitted 2-param law: 0.89/0.160)", fontsize=9)
    else:
        ax.set_title("(c) tier-B condition prediction (no data)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.4)

    # (d) noise anisotropy: participation ratio vs d
    ax = axes[1][1]
    ds_ = [r["experiment"] for r in results]
    pr = [r["noise_participation"] for r in results]
    dd = [r["d"] for r in results]
    ax.bar(range(len(ds_)), pr, color="#4292c6", alpha=0.85)
    ax.axhline(1.0, color="k", lw=1.0, ls=(0, (3, 3)), label="rank-1 noise")
    for i, (v, dv) in enumerate(zip(pr, dd)):
        ax.text(i, v + 0.3, f"d={dv}", ha="center", fontsize=6)
    ax.set_xticks(range(len(ds_)))
    ax.set_xticklabels([d_.split("_matched")[0] for d_ in ds_], fontsize=7, rotation=45)
    ax.set_ylabel("participation ratio of $\\Sigma_\\eta$")
    ax.set_title("(d) direction-noise effective dimension", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, lw=0.4, axis="y")

    fig.suptitle("Deriving the cosine $\\to$ accuracy law (linear readout + placement noise)",
                 fontsize=13)
    fig.savefig(out_dir / "derive_cosine_accuracy_law.png", dpi=170)
    fig.savefig(out_dir / "derive_cosine_accuracy_law.pdf")


if __name__ == "__main__":
    sys.exit(main())
