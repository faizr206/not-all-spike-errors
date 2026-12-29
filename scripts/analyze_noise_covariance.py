#!/usr/bin/env python
"""Predictive theory of the direction-noise covariance.

Summary-report next-steps item: "A predictive theory of the direction-noise
covariance: why does placement noise collapse to a ~10-40-dimensional
manifold?"  The derived cosine-accuracy law (derive_cosine_accuracy_law.py)
draws its zero-parameter predictions from the MEASURED residual bank; this
script asks whether the bank's covariance could have been predicted from
clean data alone, and what sets its effective dimension.

Per experiment (same model list as the derived-law run):
  1. Clean code geometry: unit centered-rate directions s_hat, their
     covariance C_s (the "clean direction manifold"), spectrum, PR.
  2. Residual banks for the five edit ops (same passes as the derived law),
     pooled + per-op + per-pass-private noise covariances, spectra, PR.
  3. Dimension forensics:
       - participation ratio bootstrap vs bank size, with a matched-size
         clean-direction control (is the low PR an estimator artifact?)
       - Marchenko-Pastur bulk-edge rank estimate
       - power-law spectral decay fit
  4. What sets the subspace (clean-only predictors):
       - principal angles top-k(Sigma_eta) vs top-k(C_s), random baseline
       - overlap with the readout row-span (span of the head weight rows)
       - cross-op subspace sharing (network property vs edit property)
       - per-neuron noise variance vs clean variance (Spearman)
       - alignment of each pass's shared direction mu_p with clean candidate
         vectors: population mean direction, raw mean-rate profile,
         per-neuron rate std, first-layer fan-in norm, readout column norm
  5. Payoff (Tier-C, zero-edit-information): re-run the derived-law Monte
     Carlo with noise drawn from a PREDICTED covariance
         Sigma_pred = scale * C_s ,  mu_pred = shared_norm * m_hat
     instead of the measured bank; derived curves and per-condition
     predictions are compared with the measured conditions and the bank
     control.  scale is fixed by the unit-norm constraint of eta (no fit).

Outputs -> results/noise_covariance_theory/
  experiments.csv                  headline numbers per experiment
  pr_bootstrap.csv                 PR vs bank size (eta vs matched clean control)
  subspace_alignment.csv           top-k angles/overlaps + random baselines
  op_subspace_sharing.csv          cross-op top-k principal angles + per-op PR
  covariance_spectrum.csv          top-64 eigenvalues, eta-private vs clean
  mu_alignment.csv                 shared-direction alignment with clean vectors
  tierC_condition_predictions.csv  predicted vs measured per condition
  REPORT.md, noise_covariance_theory.png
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dcl = _load_module("dcl", ROOT / "scripts" / "derive_cosine_accuracy_law.py")
acs = dcl.acs
aea = acs.aea

from src.config import load_config  # noqa: E402
from src.data import make_loaders  # noqa: E402
from src.models import build_model  # noqa: E402

CHANCE = dcl.CHANCE
MIN_CLEAN_MARGIN = dcl.MIN_CLEAN_MARGIN
C_GRID = dcl.C_GRID
snr = dcl.snr
crossing_half = dcl.crossing_half
collect = dcl.collect
residuals = dcl.residuals
center = dcl.center

EDIT_FACTORIES = {
    "insertion": (lambda p: aea.uniform_edit(p, insert=True)),
    "deletion": (lambda p: aea.uniform_edit(p, insert=False)),
    "swap_uniform": aea.uniform_swap,
    "ins_proportional": aea.proportional_insertion,
    "del_countmatched": aea.countmatched_deletion,
}
K_SUBSPACES = (5, 10, 20, 40)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def participation_ratio(evals: np.ndarray) -> float:
    evals = np.clip(np.asarray(evals, dtype=np.float64), 0.0, None)
    tr = float(evals.sum())
    if tr <= 0:
        return float("nan")
    return tr**2 / float((evals**2).sum())


def pr_of_samples(rows: np.ndarray) -> float:
    return participation_ratio(np.linalg.eigvalsh(np.cov(rows, rowvar=False)))


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosines of principal angles between two d x k orthonormal bases."""
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return np.clip(s, -1.0, 1.0)


def topk_basis(evecs: np.ndarray, k: int) -> np.ndarray:
    """eigh returns ascending eigenvalues; top-k = last k columns."""
    q, _ = np.linalg.qr(evecs[:, -k:])
    return q


def random_mean_cos2(k: int, d: int, reps: int = 200, seed: int = 0) -> float:
    rng = np.random.default_rng(seed + 101)
    vals = []
    for _ in range(reps):
        q1, _ = np.linalg.qr(rng.normal(size=(d, k)))
        q2, _ = np.linalg.qr(rng.normal(size=(d, k)))
        vals.append(float(np.mean(principal_angles(q1, q2) ** 2)))
    return float(np.mean(vals))


def random_rowspace_overlap(k: int, d: int, rows: int, reps: int = 200, seed: int = 0) -> float:
    rng = np.random.default_rng(seed + 202)
    vals = []
    for _ in range(reps):
        qb, _ = np.linalg.qr(rng.normal(size=(d, k)))
        qr_, _ = np.linalg.qr(rng.normal(size=(d, rows)))
        vals.append(float(np.sum((qr_.T @ qb) ** 2) / k))
    return float(np.mean(vals))


def excess_kurtosis(eta: np.ndarray, n_proj: int = 8, seed: int = 0) -> float:
    rng = np.random.default_rng(seed + 303)
    kurts = []
    for _ in range(n_proj):
        v = rng.normal(size=(eta.shape[1],))
        v /= np.linalg.norm(v)
        z = eta.astype(np.float64) @ v
        # kurtosis = mu4 / sigma^4 (the /sigma^2 variant reads ~0 for small-variance
        # projections and masquerades as excess -3)
        kurts.append(float(np.mean((z - z.mean()) ** 4) / max(z.var() ** 2, 1e-18)))
    return float(np.mean(kurts) - 3.0)


def mp_rank(evals: np.ndarray, d: int, m: int) -> tuple[float, int]:
    """Marchenko-Pastur bulk edge and count of eigenvalues above it."""
    if m <= d:
        return float("nan"), -1
    edge = (1.0 + np.sqrt(d / m)) ** 2
    return float(edge), int((evals > edge).sum())


def power_law_slope(evals: np.ndarray, head: int = 60) -> float:
    """Log-log slope over the top `head` eigenvalues (more negative = steeper)."""
    ev = np.sort(np.clip(evals, 1e-18, None))[::-1][:head]
    if len(ev) < 10 or ev[0] <= 0:
        return float("nan")
    x = np.log(np.arange(1, len(ev) + 1))
    y = np.log(ev)
    return float(np.polyfit(x, y, 1)[0])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# per-experiment analysis
# ---------------------------------------------------------------------------

def analyze_experiment(spec: str, base_config: str, args, device) -> dict | None:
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
    W = W.float()                                       # [K, U]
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
    s_hat = (l_c / n_cl.unsqueeze(1))                   # [N, U]
    sh = s_hat.numpy().astype(np.float64)
    n = sh.shape[0]
    g_unit = (s_hat @ W.t())
    b_unit = beta[None, :].float() / n_cl.unsqueeze(1)
    y_np = ys.numpy()
    pred_np = pred.numpy()
    correct_np = correct.numpy()

    # ---- clean direction manifold ----
    m_vec = sh.mean(axis=0)
    m_norm = float(np.linalg.norm(m_vec))
    m_dir = m_vec / max(m_norm, 1e-12)
    Cs = np.cov(sh, rowvar=False)
    evals_s, evecs_s = np.linalg.eigh(Cs)
    evals_s = np.clip(evals_s, 0.0, None)
    pr_clean = participation_ratio(evals_s)

    # per-neuron clean candidate vectors for mu alignment
    rbar_np = rbar.numpy().astype(np.float64)
    targets = {
        "mean_direction": m_dir,
        "raw_mean_rate": rbar_np.mean(axis=0),
        "raw_rate_std": rbar_np.std(axis=0),
        "readout_col_norm": np.linalg.norm(W.numpy().astype(np.float64), axis=0),
    }
    for block in getattr(model, "layers", []):
        lin = getattr(block, "linear", None)
        if lin is not None:
            targets["fanin_norm"] = lin.weight.detach().abs().norm(dim=1).cpu().numpy().astype(np.float64)
            break

    # ---- residual banks (mirrors derive_cosine_accuracy_law exactly) ----
    passes: list[dict] = []
    eta_passes: list[np.ndarray] = []
    for op, factory in EDIT_FACTORIES.items():
        for level in args.noise_levels:
            for rep in range(args.noise_repeats):
                torch.manual_seed(args.seed + 7919 * rep + int(round(level * 100_000)))
                rbar_ed, _logits_ed, ys_ed = collect(model, loaders.test, device,
                                                     edit=factory(level))
                assert torch.equal(ys_ed, ys)
                cos, eta = residuals(rbar_ed, rbar)
                rho = float((center(rbar_ed).norm(dim=1) / n_cl).mean())
                eta_np = eta.numpy().astype(np.float64)
                mu_p = eta_np.mean(axis=0)
                passes.append(dict(op=op, level=level, rho=rho,
                                   c=cos.numpy(), mu=mu_p, base=eta_np - mu_p))
                eta_passes.append(eta_np)

    eta_bank = np.concatenate(eta_passes)
    M = len(eta_bank)
    eta_norm = float(np.linalg.norm(eta_bank, axis=1).mean())   # ~1 sanity check

    Sigma_pool = np.cov(eta_bank, rowvar=False)
    pr_pool = participation_ratio(np.linalg.eigvalsh(Sigma_pool))

    base_bank = np.concatenate([p["base"] for p in passes])
    Sigma_priv = np.cov(base_bank, rowvar=False)
    evals_v, evecs_v = np.linalg.eigh(Sigma_priv)
    evals_v = np.clip(evals_v, 0.0, None)
    pr_priv = participation_ratio(evals_v)

    # ---- shared-direction stats per pass and per op ----
    mu_rows_out = []
    per_op_mu: dict[str, list[np.ndarray]] = defaultdict(list)
    for p in passes:
        per_op_mu[p["op"]].append(p["mu"])
    for op, mus in per_op_mu.items():
        mu_op = np.mean(mus, axis=0)
        for name, vec in targets.items():
            mu_rows_out.append(dict(experiment=exp, op=op,
                                    mu_norm=float(np.linalg.norm(mu_op)),
                                    target=name, cos=cosine(mu_op, vec)))
    shared_norm = float(np.mean([np.linalg.norm(p["mu"]) for p in passes]))

    # ---- dimension forensics ----
    rng = np.random.default_rng(args.seed + 7919)
    boot_rows = []
    for n_sub in args.bootstrap_sizes:
        have_eta = n_sub <= M
        have_clean = n_sub <= n
        if not (have_eta or have_clean):
            continue
        eta_vals = ([float(pr_of_samples(eta_bank[rng.choice(M, n_sub, replace=False)]))
                     for _ in range(args.bootstrap_reps)] if have_eta else [])
        cl_vals = ([float(pr_of_samples(sh[rng.choice(n, n_sub, replace=False)]))
                    for _ in range(args.bootstrap_reps)] if have_clean else [])
        boot_rows.append(dict(experiment=exp, n_sub=n_sub,
                              pr_eta_mean=float(np.mean(eta_vals)) if eta_vals else float("nan"),
                              pr_eta_std=float(np.std(eta_vals)) if eta_vals else float("nan"),
                              pr_clean_mean=float(np.mean(cl_vals)) if cl_vals else float("nan"),
                              pr_clean_std=float(np.std(cl_vals)) if cl_vals else float("nan")))
    mp_edge, mp_rank_priv = mp_rank(evals_v, d, M)
    pl_slope = power_law_slope(evals_v)
    kurt = excess_kurtosis(eta_bank, seed=args.seed)
    # for a sphere-like distribution in k dimensions the coordinate marginal has
    # excess kurtosis -6/(k+2); invert it as an independent dimension estimate
    kurt_dim = (6.0 / -kurt - 2.0) if kurt < -1e-6 else float("nan")

    # ---- subspace alignment ----
    sub_rows, spec_rows = [], []
    row_q = min(K, d)
    qw, _ = np.linalg.qr(W.t().numpy().astype(np.float64))
    cos2_rand = {k: random_mean_cos2(k, d, seed=args.seed) for k in K_SUBSPACES}
    ovl_rand = {k: random_rowspace_overlap(k, d, row_q, seed=args.seed) for k in K_SUBSPACES}
    for k in K_SUBSPACES:
        an = topk_basis(evecs_v, k)
        asc = topk_basis(evecs_s, k)
        ang = principal_angles(an, asc)
        sub_rows.append(dict(
            experiment=exp, k=k,
            mean_cos2_eta_vs_clean=float(np.mean(ang**2)),
            mean_cos2_random_baseline=cos2_rand[k],
            overlap_eta_in_readout=float(np.sum((qw.T @ an) ** 2) / k),
            overlap_clean_in_readout=float(np.sum((qw.T @ asc) ** 2) / k),
            overlap_random_in_readout=ovl_rand[k],
        ))
    # spectrum prediction: eigenvalue ranking/shape match (top 64)
    top = min(64, d)
    ev_eta = np.sort(evals_v)[::-1][:top]
    ev_cl = np.sort(evals_s)[::-1][:top]
    rho_log = float(spearmanr(np.log(ev_eta + 1e-18), np.log(ev_cl + 1e-18)).statistic)
    median_ratio = float(np.median(ev_eta / np.maximum(ev_cl, 1e-18)))
    for rank, (a, b) in enumerate(zip(ev_eta, ev_cl), start=1):
        spec_rows.append(dict(experiment=exp, rank=rank, eval_eta_private=float(a),
                              eval_clean=float(b)))
    var_rho = float(spearmanr(np.diag(Sigma_priv), np.diag(Cs)).statistic)

    # ---- per-op private covariances + cross-op sharing ----
    op_cov = {}
    op_pr = {}
    op_dim_rows = []
    for op in EDIT_FACTORIES:
        rows = np.concatenate([p["base"] for p in passes if p["op"] == op])
        ev, evec = np.linalg.eigh(np.cov(rows, rowvar=False))
        op_cov[op] = (np.clip(ev, 0.0, None), evec)
        op_pr[op] = participation_ratio(ev)
        ku = excess_kurtosis(rows, seed=args.seed)
        kd = (6.0 / -ku - 2.0) if ku < -1e-6 else float("nan")
        op_dim_rows.append(dict(experiment=exp, op=op, pr=op_pr[op],
                                kurtosis=ku, kurt_dim=kd))
    share_rows = []
    ops = list(EDIT_FACTORIES)
    for i, op_a in enumerate(ops):
        for op_b in ops[i + 1:]:
            ka = topk_basis(op_cov[op_a][1], 10)
            kb = topk_basis(op_cov[op_b][1], 10)
            ang = principal_angles(ka, kb)
            share_rows.append(dict(experiment=exp, op_a=op_a, op_b=op_b, k=10,
                                   mean_cos2=float(np.mean(ang**2)),
                                   mean_cos2_random_baseline=cos2_rand[10]))

    # ---- Tier-C Monte Carlo: predicted covariance instead of measured bank ----
    # Sigma_pred = scale * C_s; scale fixed by E||eta||^2 = 1 (eta are unit
    # vectors): pred0 mu=0, scale 1/tr; pred1 mu = shared_norm * m_dir,
    # scale (1-shared_norm^2)/tr.  No fitted parameter.
    tr_s = float(evals_s.sum())
    if tr_s <= 0:
        print(f"[{exp}] degenerate clean covariance, skipped")
        return None
    scale0 = 1.0 / tr_s
    scale1 = max(1.0 - shared_norm**2, 0.05) / tr_s
    mu_pred = shared_norm * m_dir
    L0 = (evecs_s * np.sqrt(evals_s * scale0)).astype(np.float32)   # [d, d]
    L1 = (evecs_s * np.sqrt(evals_s * scale1)).astype(np.float32)
    Wt = W.t().numpy().astype(np.float32)
    g_all = g_unit.numpy()
    b_all = b_unit.numpy()
    sh_t = s_hat
    root = np.sqrt(1.0 - C_GRID**2)

    def run_mc(sampler) -> tuple[np.ndarray, np.ndarray]:
        acc_pts, flip_pts = [], []
        for lo in range(0, n, args.chunk):
            hi = min(lo + args.chunk, n)
            nb = hi - lo
            shb = sh_t[lo:hi].numpy()
            G = g_all[lo:hi]
            B = b_all[lo:hi]
            yb = y_np[lo:hi, None]
            pb = pred_np[lo:hi, None]
            cb = correct_np[lo:hi]
            H = sampler(nb, shb) @ Wt                   # [b, draws, U] -> [b, draws, K]
            for c, r in zip(C_GRID, root):
                lam = c * G[:, None, :] + r * H + B[:, None, :]
                am = lam.argmax(axis=2)
                acc_pts.append((c, float((am == yb).mean())))
                flip_pts.append((c, float((am != pb)[cb].mean()) if cb.any() else float("nan")))
        cs = np.array([p[0] for p in acc_pts])
        rel = np.array([p[1] for p in acc_pts])
        fl = np.array([p[1] for p in flip_pts])
        xs = snr(cs)
        order = np.argsort(xs)
        xs_u, rel_agg = dcl._aggregate(xs[order], rel[order])
        fl_agg = dcl._aggregate(xs[order], fl[order])[1]
        return xs_u, (rel_agg - chance) / (clean_acc - chance)

    def _orth(v: np.ndarray, shb: np.ndarray) -> np.ndarray:
        dot = np.einsum("bjd,bd->bj", v, shb)
        return v - dot[:, :, None] * shb[:, None, :]

    def sampler_bank(nb, shb):
        idx = rng.integers(0, M, size=(nb, args.mc_draws))
        return _orth(eta_bank[idx].astype(np.float32), shb)

    def sampler_iso(nb, shb):
        z = rng.normal(size=(nb, args.mc_draws, d)).astype(np.float32)
        z = _orth(z, shb)
        return z / np.maximum(np.linalg.norm(z, axis=2, keepdims=True), 1e-12)

    def sampler_pred(L, mu_vec):
        def fn(nb, shb):
            z = rng.normal(size=(nb, args.mc_draws, d)).astype(np.float32) @ L.T
            if mu_vec is not None:
                z = z + mu_vec[None, None, :]
            return _orth(z, shb)
        return fn

    curves = {}
    for tag, fn in (
        ("bank", sampler_bank),
        ("isotropic", sampler_iso),
        ("pred0", sampler_pred(L0, None)),
        ("pred1", sampler_pred(L1, mu_pred.astype(np.float32))),
    ):
        x, rel = run_mc(fn)
        curves[tag] = (x, rel)

    x0 = {tag: crossing_half(x, rel) for tag, (x, rel) in curves.items()}
    for key, v in x0.items():
        if np.isfinite(v) and abs(v) > 8.0:
            x0[key] = float("nan")

    # ---- Tier-C condition predictions (pattern + rho measured, noise predicted) ----
    rng2 = np.random.default_rng(args.seed + 31)

    def predict_condition(op: str, level: float, c_bar: float, tag: str) -> float:
        same = [p for p in passes if p["op"] == op and abs(p["level"] - level) < 1e-6]
        if not same:
            near = [p for p in passes if p["op"] == op]
            if near:
                lvl = min({p["level"] for p in near}, key=lambda l: abs(l - level))
                same = [p for p in near if abs(p["level"] - lvl) < 1e-6]
            else:
                same = passes
        mu_use = None if tag == "pred0" else mu_pred.astype(np.float32)
        L_use = L0 if tag == "pred0" else L1
        acc_sum, acc_n = 0.0, 0
        for p in same[:2]:
            c_pat = p["c"]
            c_i = np.clip(c_pat + (c_bar - float(c_pat.mean())), 1e-4, 0.9995)
            r_i = np.sqrt(1.0 - c_i**2)
            rho = p["rho"]
            for lo in range(0, len(c_i), args.chunk):
                hi = min(lo + args.chunk, len(c_i))
                nb = hi - lo
                shb = sh_t[lo:hi].numpy()
                G = g_all[lo:hi]
                B = b_all[lo:hi]
                yb = y_np[lo:hi, None]
                ci = c_i[lo:hi, None]
                ri = r_i[lo:hi, None]
                nd = max(1, args.mc_draws // 2)
                z = rng2.normal(size=(nb, nd, d)).astype(np.float32) @ L_use.T
                if mu_use is not None:
                    z = z + mu_use[None, None, :]
                zb = _orth(z.astype(np.float32), shb)
                H = zb @ Wt
                lam = rho * (ci[:, :, None] * G[:, None, :] + ri[:, :, None] * H) + B[:, None, :]
                am = lam.argmax(axis=2)
                acc_sum += float((am == yb).mean()) * nb
                acc_n += nb
        return (acc_sum / max(acc_n, 1) - chance) / (clean_acc - chance)

    return dict(
        experiment=exp, K=K, d=d, n_test=n, n_residuals=M,
        clean_accuracy=clean_acc, eta_norm=eta_norm,
        pr_pooled=pr_pool, pr_private=pr_priv, pr_clean=pr_clean,
        op_pr=op_pr,
        mp_edge=mp_edge, mp_rank=mp_rank_priv, pl_slope=pl_slope,
        kurtosis=kurt, kurt_dim=kurt_dim,
        shared_norm=shared_norm, m_norm=m_norm,
        spec_rho_log=rho_log, spec_median_ratio=median_ratio,
        var_rho=var_rho,
        x0=x0, curves=curves, passes=passes,
        pred_fns=predict_condition,
        boot_rows=boot_rows, sub_rows=sub_rows, share_rows=share_rows,
        spec_rows=spec_rows, mu_rows=mu_rows_out, op_dim_rows=op_dim_rows,
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Predictive theory of the direction-noise covariance")
    p.add_argument("--config", required=True)
    p.add_argument("--models", required=True, help="comma list of exp[@depth[@width[@config]]]")
    p.add_argument("--results-root", default=str(ROOT / "results"))
    p.add_argument("--output-dir", default=str(ROOT / "results" / "noise_covariance_theory"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-samples", type=int, default=4000)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0.3, 0.5])
    p.add_argument("--noise-repeats", type=int, default=2)
    p.add_argument("--mc-draws", type=int, default=16)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--bootstrap-sizes", type=int, nargs="+",
                   default=[256, 512, 1024, 2048, 4000])
    p.add_argument("--bootstrap-reps", type=int, default=8)
    p.add_argument("--seed", type=int, default=24601)
    args = p.parse_args()

    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    results = []
    boot_rows, sub_rows, share_rows, spec_rows, mu_rows, tierc_rows, op_dim_rows = \
        [], [], [], [], [], [], []
    for spec in args.models.split(","):
        print(f"=== {spec} ===", flush=True)
        exp_name = spec.strip().split("@")[0]
        try:
            res = analyze_experiment(spec, args.config, args, device)
        except Exception as exc:
            print(f"[{spec}] FAILED: {exc!r}")
            continue
        if res is None:
            continue
        exp = res["experiment"]
        sweep_rows = sweep.get(exp_name, [])
        ds = sweep_rows[0]["dataset"] if sweep_rows else None
        if ds in fit_rows:
            res["x0_fitted"], res["x0_fitted_lo"], res["x0_fitted_hi"] = fit_rows[ds]

        boot_rows.extend(res["boot_rows"])
        sub_rows.extend(res["sub_rows"])
        share_rows.extend(res["share_rows"])
        spec_rows.extend(res["spec_rows"])
        mu_rows.extend(res["mu_rows"])
        op_dim_rows.extend(res["op_dim_rows"])

        # Tier-C condition predictions
        for r in sweep_rows:
            try:
                c_meas = float(r["cosine_centered_mean"])
                cl = float(r["clean_accuracy"])
                ch = 1.0 / CHANCE.get(ds, 1e9)
                if cl - ch < MIN_CLEAN_MARGIN:
                    continue
                rel_meas = (float(r["accuracy_mean"]) - ch) / (cl - ch)
                op, level = r["op"], float(r["level"])
                tierc_rows.append(dict(
                    experiment=exp, dataset=ds, op=op, level=level,
                    c=c_meas, x=float(snr(c_meas)), rel_measured=rel_meas,
                    rel_pred0=float(res["pred_fns"](op, level, c_meas, "pred0")),
                    rel_pred1=float(res["pred_fns"](op, level, c_meas, "pred1")),
                ))
            except (KeyError, ValueError) as exc:
                print(f"DBG tierC row skipped: {exc!r}")
                continue

        results.append(res)
        prs = " ".join(f"{op}:{v:.1f}" for op, v in res["op_pr"].items())
        print(f"[{exp}] clean {res['clean_accuracy']:.3f} "
              f"PR eta {res['pr_private']:.1f} clean {res['pr_clean']:.1f} | {prs} "
              f"| x0 bank {res['x0']['bank']:.3f} pred1 {res['x0']['pred1']:.3f} "
              f"| fitted {res.get('x0_fitted', float('nan')):.3f}", flush=True)

    # ---- assemble CSVs ----
    exp_rows = []
    for res in results:
        exp_rows.append(dict(
            experiment=res["experiment"], K=res["K"], d=res["d"], n_test=res["n_test"],
            n_residuals=res["n_residuals"], clean_accuracy=res["clean_accuracy"],
            eta_norm=res["eta_norm"],
            pr_pooled=res["pr_pooled"], pr_private=res["pr_private"], pr_clean=res["pr_clean"],
            mp_edge=res["mp_edge"], mp_rank=res["mp_rank"], pl_slope=res["pl_slope"],
            kurtosis=res["kurtosis"], kurt_dim=res["kurt_dim"], shared_norm=res["shared_norm"], m_norm=res["m_norm"],
            spec_rho_log=res["spec_rho_log"], spec_median_ratio=res["spec_median_ratio"],
            var_rho=res["var_rho"],
            x0_isotropic=res["x0"]["isotropic"], x0_bank=res["x0"]["bank"],
            x0_pred0=res["x0"]["pred0"], x0_pred1=res["x0"]["pred1"],
            x0_fitted=res.get("x0_fitted", float("nan")),
            x0_fitted_lo=res.get("x0_fitted_lo", float("nan")),
            x0_fitted_hi=res.get("x0_fitted_hi", float("nan")),
        ))

    def dump(name, rows, fields=None):
        if not rows:
            return
        keys = fields or list(rows[0].keys())
        with (out_dir / name).open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})

    dump("experiments.csv", exp_rows)
    dump("pr_bootstrap.csv", boot_rows)
    dump("subspace_alignment.csv", sub_rows)
    dump("op_subspace_sharing.csv", share_rows)
    dump("covariance_spectrum.csv", spec_rows)
    dump("mu_alignment.csv", mu_rows)
    dump("op_dimension.csv", op_dim_rows)
    dump("tierC_condition_predictions.csv", tierc_rows)

    # ---- REPORT.md ----
    rep = ["# Predictive theory of the direction-noise covariance", ""]
    if results:
        rep += ["## Headline", "",
                "| experiment | PR eta | PR clean | kurt dim | MP rank | PL slope | x0 bank | x0 pred0 | x0 pred1 | x0 fitted |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for r in exp_rows:
            rep.append(
                f"| {r['experiment']} | {r['pr_private']:.1f} | {r['pr_clean']:.1f} "
                f"| {r['kurt_dim']:.1f} "
                f"| {r['mp_rank']} | {r['pl_slope']:+.2f} "
                f"| {r['x0_bank']:.3f} | {r['x0_pred0']:.3f} | {r['x0_pred1']:.3f} "
                f"| {r['x0_fitted']:.3f} |")
        rep += ["", "Dimension forensics notes:",
                "- `PR eta` is the participation ratio of the per-pass-centered (private) noise covariance;",
                "- `PR clean` is the same estimator on clean unit directions (the clean code manifold);",
                "- `kurt dim` inverts the coordinate-marginal excess kurtosis of a sphere-like distribution (excess = -6/(k+2));",
                "- bootstrap curves in `pr_bootstrap.csv` show whether either estimate has converged;",
                "- `MP rank` counts eigenvalues above the Marchenko-Pastur bulk edge;",
                "- `PL slope` is the log-log spectral slope (top 60 eigenvalues).", ""]
        rep += ["## Subspace alignment (top-k angles/overlaps)", "",
                "| experiment | k | mean cos^2 eta-vs-clean | random | overlap eta-in-readout | clean | random |",
                "|---|---|---|---|---|---|---|"]
        for r in sub_rows:
            rep.append(
                f"| {r['experiment']} | {r['k']} | {r['mean_cos2_eta_vs_clean']:.3f} "
                f"| {r['mean_cos2_random_baseline']:.3f} "
                f"| {r['overlap_eta_in_readout']:.3f} | {r['overlap_clean_in_readout']:.3f} "
                f"| {r['overlap_random_in_readout']:.3f} |")
        rep += ["", "## Cross-op subspace sharing (top-10 private subspaces)", "",
                "| experiment | op pair | mean cos^2 | random |",
                "|---|---|---|---|"]
        for r in share_rows:
            rep.append(f"| {r['experiment']} | {r['op_a']} vs {r['op_b']} "
                       f"| {r['mean_cos2']:.3f} | {r['mean_cos2_random_baseline']:.3f} |")
        rep += ["", "## Per-op noise dimension (PR, kurtosis-implied)", "",
                "| experiment | op | PR | excess kurtosis | kurt dim |",
                "|---|---|---|---|---|"]
        for r in op_dim_rows:
            rep.append(f"| {r['experiment']} | {r['op']} | {r['pr']:.1f} "
                       f"| {r['kurtosis']:+.3f} | {r['kurt_dim']:.1f} |")
        agg = defaultdict(dict)
        for r in mu_rows:
            agg[(r["experiment"], r["op"])][r["target"]] = (r["cos"], r["mu_norm"])
        rep += ["## Shared-direction alignment with clean candidate vectors", "",
                "| experiment | op | mu norm | mean dir | raw mean rate | rate std | fan-in norm | readout col |",
                "|---|---|---|---|---|---|---|---|"]
        for (exp_, op_), d_ in agg.items():
            g = lambda t: d_.get(t, (float("nan"),))[0]
            rep.append(
                f"| {exp_} | {op_} | {d_['mean_direction'][1]:.3f} "
                f"| {g('mean_direction'):.3f} | {g('raw_mean_rate'):.3f} "
                f"| {g('raw_rate_std'):.3f} | {g('fanin_norm'):.3f} "
                f"| {g('readout_col_norm'):.3f} |")
        rep += ["", "## Tier-C condition prediction (noise covariance predicted from clean data)", ""]
        for tag, lbl in (("rel_pred0", "pred0 (mu=0, Sigma=1*Cs/tr Cs)"),
                         ("rel_pred1", "pred1 (mu=shared*m_dir, Sigma=(1-s^2)*Cs/tr Cs)")):
            pred = np.array([r[tag] for r in tierc_rows])
            meas = np.array([r["rel_measured"] for r in tierc_rows])
            ok = np.isfinite(pred) & np.isfinite(meas)
            if ok.sum() > 2:
                rmse = float(np.sqrt(np.mean((meas[ok] - pred[ok]) ** 2)))
                rr = float(np.corrcoef(meas[ok], pred[ok])[0, 1])
                rep.append(f"- {lbl}: n={int(ok.sum())} r={rr:.3f} RMSE={rmse:.3f}")
        rep += ["", "Reference points (derived law): bank r=0.724 RMSE=0.208; "
                "2-parameter fitted law r=0.89 RMSE=0.160."]
    (out_dir / "REPORT.md").write_text("\n".join(x for x in rep if x is not None) + "\n")
    (out_dir / "noise_covariance_meta.json").write_text(json.dumps(
        {"config": args.config, "models": args.models, "seed": args.seed,
         "mc_draws": args.mc_draws, "noise_levels": args.noise_levels,
         "noise_repeats": args.noise_repeats, "max_samples": args.max_samples,
         "bootstrap_sizes": args.bootstrap_sizes, "bootstrap_reps": args.bootstrap_reps},
        indent=2))

    if results:
        make_figure(out_dir, results, boot_rows, sub_rows, tierc_rows)
    print(f"wrote {out_dir}", flush=True)


def make_figure(out_dir: Path, results, boot_rows, sub_rows, tierc_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)
    palette = plt.get_cmap("tab20")

    # (a) PR bootstrap vs bank size: eta (solid) vs matched clean directions (dashed)
    ax = axes[0][0]
    by_exp = defaultdict(dict)
    for r in boot_rows:
        by_exp[r["experiment"]][r["n_sub"]] = r
    for i, (exp, sizes) in enumerate(by_exp.items()):
        col = palette(i % 20)
        ns = sorted(sizes)
        ax.plot(ns, [sizes[n_]["pr_eta_mean"] for n_ in ns], color=col, lw=1.6,
                label=exp)
        ax.plot(ns, [sizes[n_]["pr_clean_mean"] for n_ in ns], color=col, lw=1.2,
                ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_xlabel("bank size n")
    ax.set_ylabel("participation ratio")
    ax.set_title("(a) PR vs sample size: noise (solid) vs clean directions (dashed)", fontsize=9)
    ax.legend(fontsize=5, ncol=2)
    ax.grid(alpha=0.25, lw=0.4)

    # (b) top-k alignment with the clean manifold
    ax = axes[0][1]
    exps = sorted({r["experiment"] for r in sub_rows})
    for i, exp in enumerate(exps):
        pts = sorted([(r["k"], r["mean_cos2_eta_vs_clean"]) for r in sub_rows
                      if r["experiment"] == exp])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4,
                color=palette(i % 20), lw=1.4, label=exp)
    base = sorted([(r["k"], r["mean_cos2_random_baseline"]) for r in sub_rows
                   if r["experiment"] == exps[0]])
    ax.plot([b[0] for b in base], [b[1] for b in base], color="k", lw=1.4,
            ls=(0, (4, 3)), label="random subspaces")
    ax.set_xscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel(r"mean $\cos^2$ of principal angles")
    ax.set_title("(b) noise top-k subspace vs clean-direction top-k subspace", fontsize=9)
    ax.legend(fontsize=5, ncol=2)
    ax.grid(alpha=0.25, lw=0.4)

    # (c) covariance spectra overlay (normalized to their first eigenvalue)
    ax = axes[1][0]
    spec_csv = out_dir / "covariance_spectrum.csv"
    if spec_csv.exists():
        by_exp = defaultdict(list)
        for r in csv.DictReader(open(spec_csv)):
            by_exp[r["experiment"]].append((int(r["rank"]), float(r["eval_eta_private"]),
                                            float(r["eval_clean"])))
        for i, (exp, pts) in enumerate(by_exp.items()):
            pts.sort()
            col = palette(i % 20)
            ranks = np.array([p[0] for p in pts])
            ev_eta = np.array([p[1] for p in pts])
            ev_cl = np.array([p[2] for p in pts])
            ax.plot(ranks, ev_eta / ev_eta[0], color=col, lw=1.5, label=exp)
            ax.plot(ranks, ev_cl / ev_cl[0], color=col, lw=1.2, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("eigenvalue rank")
        ax.set_ylabel("normalized eigenvalue")
        ax.set_title("(c) noise spectrum (solid) vs clean-direction spectrum (dashed)", fontsize=9)
        ax.legend(fontsize=5, ncol=2)
        ax.grid(alpha=0.25, lw=0.4)

    # (d) Tier-C predicted vs measured
    ax = axes[1][1]
    if tierc_rows:
        ds_all = sorted({r["dataset"] for r in tierc_rows})
        ds_color = {dd: palette(i % 20) for i, dd in enumerate(ds_all)}
        for r in tierc_rows:
            if not (np.isfinite(r["rel_pred1"]) and np.isfinite(r["rel_measured"])):
                continue
            ax.scatter(r["rel_pred1"], r["rel_measured"], s=16,
                       color=ds_color.get(r["dataset"], "k"), alpha=0.75,
                       edgecolors="none")
        lim = [-0.15, 1.15]
        ax.plot(lim, lim, "k--", lw=1.0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        meas = np.array([r["rel_measured"] for r in tierc_rows])
        pred = np.array([r["rel_pred1"] for r in tierc_rows])
        ok = np.isfinite(meas) & np.isfinite(pred)
        if ok.sum() > 2:
            rr = np.corrcoef(meas[ok], pred[ok])[0, 1]
            rmse = float(np.sqrt(np.mean((meas[ok] - pred[ok]) ** 2)))
            ax.set_xlabel("predicted rel. accuracy (predicted noise covariance)")
            ax.set_ylabel("measured rel. accuracy")
            ax.set_title(f"(d) Tier-C prediction: r={rr:.3f}, RMSE={rmse:.3f}", fontsize=9)
    ax.grid(alpha=0.25, lw=0.4)

    fig.suptitle("Direction-noise covariance: dimension, subspace, and clean-only prediction",
                 fontsize=13)
    fig.savefig(out_dir / "noise_covariance_theory.png", dpi=170)
    fig.savefig(out_dir / "noise_covariance_theory.pdf")


if __name__ == "__main__":
    sys.exit(main())
