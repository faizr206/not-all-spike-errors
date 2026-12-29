"""Measure threshold slack UNDER spike edits (deletion / proportional insertion).

The existing threshold-slack analysis (analyze_threshold_slack.py) instruments
only CLEAN forward passes: it censuses v/theta at fire events per layer and
probes how the census shifts when theta is swept.  Whether the slack story
survives contact with the actual edits is so far an arithmetic inference
("votes at 2x theta minus 30% of spikes still clear 1.4x theta").

This script closes that gap.  It replays the network layer-by-layer with the
SAME edit hooks as the asymmetry battery (each spiking stage's OUTPUT spikes
are edited, exactly as in analyze_edit_asymmetry.forward_collect) and records,
per layer and condition:

  * fire-voltage ratio v/theta at every fire event (LIF) or u/(theta+q) (BRF):
    median, IQR, p05, and the marginal fraction (< 1.05 * threshold)
  * subthreshold near-miss histogram (p50 / p99)
  * paired per-neuron spike counts against the clean pass on the SAME test
    samples (the test loader is deterministic):
      - recruited units: silent in clean, firing under the edit; their share
        of the edited spike mass, and the voltage distribution of their fires
      - silenced units: firing in clean, silent under the edit
      - Pearson correlation between clean count and count delta across units
      - rate ratio (edited / clean total spikes)

Interpretation guide (depth-2 MLP, edits at every stage):
  * hidden0's dynamics always see the raw data (the edit hits hidden0's
    output), so the informative layer is the LAST hidden layer.
  * deletion thins volleys but only surviving volleys fire, so the last
    layer's fire-median should stay near the clean value (survivor
    selection), recruited units should be ~0, silenced units > 0.
  * proportional insertion preserves the rate profile (insertion weight is
    the neuron's own count and only empty bins are filled), so recruited
    units at hidden0 are ~0; its damage is mistimed volleys, which the LIF
    nonlinearly converts into extra near-threshold firing at hidden1
    (recruitment > 0, marginal fires up, rate ratio > 1 + p).

Example:
  python scripts/analyze_slack_under_edits.py --device cuda \
      --levels 0.3,0.5 --repeats 2 --max-samples 384
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model

import analyze_edit_asymmetry as aea

SUB_BINS = 100
MARGINAL = 1.05
DEFAULT_EXPERIMENTS = (
    "shd_matched_lif_mlp,"
    "shd_matched_lif_mlp_leak,"
    "shd_matched_brf_mlp,"
    "har_matched_lif_mlp,"
    "gasdrift_matched_lif_mlp,"
    "mitbih_matched_lif_mlp,"
    "hydraulic_accum_matched_lif_mlp,"
    "hydraulic_cooler_matched_lif_mlp,"
    "hydraulic_leak_matched_lif_mlp,"
    "hydraulic_stable_matched_lif_mlp,"
    "hydraulic_valve_matched_lif_mlp"
)


def neuron_kind(cfg: dict) -> str:
    return str(cfg.get("model", {}).get("neuron", {}).get("type", "lif")).lower()


def make_ops(levels: list[float]) -> dict[str, dict[float, Callable[[torch.Tensor], torch.Tensor]]]:
    """Edit factories keyed op -> level -> fn, matching the asymmetry battery."""
    ops: dict[str, dict[float, Callable[[torch.Tensor], torch.Tensor]]] = {}
    for level in levels:
        ops.setdefault("deletion", {})[level] = aea.uniform_edit(level, insert=False)
        ops.setdefault("ins_proportional", {})[level] = aea.proportional_insertion(level)
        ops.setdefault("insertion", {})[level] = aea.uniform_edit(level, insert=True)
    return ops


@torch.no_grad()
def replay_pass(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    kind: str,
    edit_fns: list[Callable[[torch.Tensor], torch.Tensor] | None],
    max_samples: int,
    recruit_candidates: list[torch.Tensor] | None = None,
    max_fire_total: int = 2_000_000,
) -> tuple[list[dict[str, Any]], int]:
    """One instrumented pass; edit_fns[i] edits stage i's OUTPUT spikes (or None).

    Mirrors analyze_edit_asymmetry.forward_collect: the edit lands AFTER the
    stage's dynamics, so stage i's recorded membrane statistics are driven by
    stage i-1's edited output (stage 0 sees raw data).

    recruit_candidates[i] is a bool tensor over stage i's units marking units
    SILENT in the clean pass; fire ratios of those units are collected
    separately (vectorized) so recruited-fire statistics stay exact without
    per-event Python loops.
    """
    layers = [blk for _, blk in aea.spiking_stages(model)]
    n_layers = len(layers)
    fire: list[list] = [[] for _ in range(n_layers)]
    recruit_fire: list[list] = [[] for _ in range(n_layers)]
    hist = [torch.zeros(SUB_BINS) for _ in range(n_layers)]
    counts: list[torch.Tensor | None] = [None] * n_layers
    total_spikes = [0] * n_layers
    seen = 0
    for x, _ in loader:
        y = model._as_time_major(x.to(device))
        t_steps, batch = y.shape[0], y.shape[1]
        for i, blk in enumerate(layers):
            z = blk.linear(y.flatten(0, 1))
            z = blk.bn(z).reshape(t_steps, batch, -1)
            spikes = []
            fire_batch: list[torch.Tensor] = []
            recruit_batch: list[torch.Tensor] = []
            hist_batch = torch.zeros(SUB_BINS)
            if kind in {"lif", "qif"}:
                cfg = blk.neuron.cfg
                theta, leak = float(cfg.threshold), float(cfg.leak)
                v = torch.zeros_like(z[0])
                for t in range(t_steps):
                    v = leak * v + z[t]
                    s = (v >= theta).float()
                    mask = s > 0.5
                    if bool(mask.any()):
                        ratios = v[mask].detach().float().cpu() / theta
                        fire_batch.append(ratios)
                        if recruit_candidates is not None:
                            units = torch.nonzero(mask)[:, 1].cpu()
                            recruit_batch.append(ratios[recruit_candidates[i][units]])
                    sub = v[v < theta].detach().float().cpu()
                    if sub.numel() > 0:
                        hist_batch += torch.histc(sub, bins=SUB_BINS, min=0.0, max=theta)
                    spikes.append(s)
                    v = v * (1.0 - s)  # hard reset (matches cfg.reset == "hard")
            elif kind in {"brf", "balanced_rf", "balanced-resonate-fire", "balanced_resonate_fire"}:
                cfg = blk.neuron.cfg
                theta = float(cfg.threshold)
                dt = float(cfg.brf_dt)
                input_scale = float(cfg.brf_input_scale)
                ref_decay = float(cfg.brf_ref_decay)
                omega = torch.abs(blk.neuron.omega).to(dtype=z.dtype, device=z.device)
                b_offset = torch.abs(blk.neuron.b_offset).to(dtype=z.dtype, device=z.device)
                u = torch.zeros_like(z[0])
                v = torch.zeros_like(z[0])
                q = torch.zeros_like(z[0])
                for t in range(t_steps):
                    stable_term = 1.0 - torch.square(dt * omega)
                    p_omega = (-1.0 + torch.sqrt(torch.clamp(stable_term, min=1e-6))) / dt
                    b = p_omega - b_offset - q
                    u_next = u + b * u * dt - omega * v * dt + z[t] * input_scale * dt
                    v = v + omega * u * dt + b * v * dt
                    u = u_next
                    eff_theta = (theta + q).clamp_min(1e-12)
                    s = (u >= eff_theta).float()
                    mask = s > 0.5
                    if bool(mask.any()):
                        ratios = (u[mask] / eff_theta[mask]).detach().float().cpu()
                        fire_batch.append(ratios)
                        if recruit_candidates is not None:
                            units = torch.nonzero(mask)[:, 1].cpu()
                            recruit_batch.append(ratios[recruit_candidates[i][units]])
                    ratio = u / eff_theta
                    sub = ratio[(ratio >= 0.0) & (ratio < 1.0)].detach().float().cpu()
                    if sub.numel() > 0:
                        hist_batch += torch.histc(sub, bins=SUB_BINS, min=0.0, max=1.0)
                    spikes.append(s)
                    q = q * ref_decay + s  # refractory adaptation (no membrane reset)
            else:
                raise SystemExit(f"unsupported neuron kind: {kind}")
            sp = torch.stack(spikes)  # [T, B, N]
            # edit THIS stage's output (as forward_collect does); the post-edit
            # counts are what the next stage / head consumes
            if edit_fns[i] is not None:
                sp_out = edit_fns[i](sp)
            else:
                sp_out = sp
            ns = sp_out.sum(dim=(0, 1)).detach().float().cpu()
            counts[i] = ns if counts[i] is None else counts[i] + ns
            total_spikes[i] += int(sp_out.sum().item())
            if fire_batch and len(fire[i]) < max_fire_total:
                fire[i].extend(fire_batch)
            if recruit_batch:
                recruit_fire[i].extend(recruit_batch)
            y = sp_out
        seen += x.shape[0]
        if max_samples and seen >= max_samples:
            break
    out = []
    for i in range(n_layers):
        fire_all = torch.cat(fire[i]).numpy() if fire[i] else np.array([])
        rec_all = torch.cat(recruit_fire[i]).numpy() if recruit_fire[i] else np.array([])
        centers = np.linspace(0.0, 1.0, SUB_BINS + 1)[:-1] + 0.5 / SUB_BINS
        h = hist[i].numpy()
        cum = np.cumsum(h) / max(h.sum(), 1.0)
        p99 = float(centers[np.searchsorted(cum, 0.99)]) if h.sum() > 0 else float("nan")
        p50 = float(centers[np.searchsorted(cum, 0.50)]) if h.sum() > 0 else float("nan")
        out.append(
            dict(
                fire_v=fire_all,
                recruit_fire_v=rec_all,
                counts=counts[i],
                hist=h,
                sub_p50=p50,
                sub_p99=p99,
                total_spikes=total_spikes[i],
            )
        )
    return out, seen


def fire_summary(fire_v: np.ndarray) -> dict[str, float]:
    if fire_v.size == 0:
        return dict(
            fire_median=float("nan"),
            fire_iqr25=float("nan"),
            fire_iqr75=float("nan"),
            fire_p05=float("nan"),
            marginal_frac=float("nan"),
            fire_events=0,
        )
    q25, q75 = np.percentile(fire_v, [25, 75])
    return dict(
        fire_median=float(np.median(fire_v)),
        fire_iqr25=float(q25),
        fire_iqr75=float(q75),
        fire_p05=float(np.percentile(fire_v, 5)),
        marginal_frac=float((fire_v < MARGINAL).mean()),
        fire_events=int(fire_v.size),
    )


def recruitment_summary(clean_pass: dict, edit_pass: dict) -> dict[str, float]:
    clean_counts = clean_pass["counts"]
    edit_counts = edit_pass["counts"]
    clean_total = float(clean_counts.sum())
    edit_total = float(edit_counts.sum())
    active_clean = clean_counts > 0
    active_edit = edit_counts > 0
    recruited = (~active_clean) & active_edit
    silenced = active_clean & (~active_edit)
    rec_fire = edit_pass["recruit_fire_v"]
    a = clean_counts.to(torch.float64)
    b = (edit_counts - clean_counts).to(torch.float64)
    if a.std() > 0 and b.std() > 0:
        corr = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))
    else:
        corr = float("nan")
    return dict(
        rate_ratio=edit_total / max(clean_total, 1.0),
        active_clean_frac=float(active_clean.float().mean()),
        active_edit_frac=float(active_edit.float().mean()),
        recruited_units_frac=float(recruited.float().mean()),
        recruited_spike_share=float(edit_counts[recruited].sum() / max(edit_total, 1.0)),
        recruited_fire_median=float(np.median(rec_fire)) if rec_fire.size else float("nan"),
        recruited_marginal_frac=float((rec_fire < MARGINAL).mean()) if rec_fire.size else float("nan"),
        recruited_fire_events=int(rec_fire.size),
        silenced_units_frac=float(silenced.float().mean()),
        corr_clean_delta=corr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Threshold slack under spike edits")
    parser.add_argument("--experiments", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--levels", default="0.3,0.5")
    parser.add_argument("--ops", default="deletion,ins_proportional",
                        help="Comma-separated subset of {deletion, ins_proportional, insertion}")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=384)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    levels = [float(v) for v in args.levels.split(",")]
    op_names = [v.strip() for v in args.ops.split(",")]
    ops_all = make_ops(levels)
    results_root = Path(args.results_root)

    fields = [
        "experiment", "kind", "layer", "op", "level", "repeat", "samples",
        "fire_median", "fire_iqr25", "fire_iqr75", "fire_p05", "marginal_frac",
        "fire_events", "sub_p50", "sub_p99",
        "rate_ratio", "active_clean_frac", "active_edit_frac",
        "recruited_units_frac", "recruited_spike_share",
        "recruited_fire_median", "recruited_marginal_frac", "recruited_fire_events",
        "silenced_units_frac", "corr_clean_delta",
        "total_spikes",
    ]
    all_rows: list[dict] = []

    for exp in [e.strip() for e in args.experiments.split(",") if e.strip()]:
        cfg = load_config(str(ROOT / "config" / f"{exp}.yaml"))
        cfg["dataset"]["loader"]["num_workers"] = args.num_workers
        loaders = make_loaders(cfg)
        model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
        ckpt = results_root / exp / "checkpoint_best.pt"
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        kind = neuron_kind(cfg)
        n_layers = len(aea.spiking_stages(model))
        print(f"[{exp}] kind={kind} layers={n_layers} device={device}", flush=True)

        # clean reference pass (deterministic; same loader order for all passes)
        clean_passes, samples_seen = replay_pass(
            model, loaders.test, device, kind, [None] * n_layers, args.max_samples
        )
        # units silent in the clean pass: any fire they produce under an edit is
        # recruitment; collect their fire ratios exactly (vectorized)
        recruit_candidates = [p["counts"] == 0 for p in clean_passes]

        rows: list[dict] = []
        for i in range(n_layers):
            row = dict(
                experiment=exp, kind=kind, layer=f"hidden{i}", op="clean",
                level=0.0, repeat=0, samples=samples_seen,
                **fire_summary(clean_passes[i]["fire_v"]),
                sub_p50=clean_passes[i]["sub_p50"], sub_p99=clean_passes[i]["sub_p99"],
                **recruitment_summary(clean_passes[i], clean_passes[i]),
                total_spikes=clean_passes[i]["total_spikes"],
            )
            row["rate_ratio"] = 1.0
            row["recruited_units_frac"] = 0.0
            row["recruited_spike_share"] = 0.0
            row["recruited_fire_median"] = float("nan")
            row["recruited_marginal_frac"] = float("nan")
            row["recruited_fire_events"] = 0
            row["silenced_units_frac"] = 0.0
            row["corr_clean_delta"] = 1.0
            rows.append(row)

        for op in op_names:
            for level in levels:
                fn = ops_all[op][level]
                for repeat in range(args.repeats):
                    torch.manual_seed(args.seed + 7919 * repeat + int(round(level * 100_000)))
                    edit_passes, _ = replay_pass(
                        model, loaders.test, device, kind, [fn] * n_layers,
                        args.max_samples, recruit_candidates,
                    )
                    for i in range(n_layers):
                        rows.append(
                            dict(
                                experiment=exp, kind=kind, layer=f"hidden{i}",
                                op=op, level=level, repeat=repeat, samples=samples_seen,
                                **fire_summary(edit_passes[i]["fire_v"]),
                                sub_p50=edit_passes[i]["sub_p50"],
                                sub_p99=edit_passes[i]["sub_p99"],
                                **recruitment_summary(clean_passes[i], edit_passes[i]),
                                total_spikes=edit_passes[i]["total_spikes"],
                            )
                        )
                    last = rows[-n_layers:]
                    print(
                        f"  [{exp}] {op} p={level:g} r{repeat}: "
                        + " ".join(
                            f"h{i} med={r['fire_median']:.2f} marg={r['marginal_frac']:.3f} "
                            f"rate x{r['rate_ratio']:.2f} rec={r['recruited_units_frac']:.3f}"
                            for i, r in enumerate(last)
                        ),
                        flush=True,
                    )

        out_dir = results_root / exp / "slack_under_edits"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "slack_under_edits.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        all_rows.extend(rows)

    # combined summary across experiments
    summary_dir = results_root / "slack_under_edits"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with (summary_dir / "all_experiments.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {summary_dir / 'all_experiments.csv'}", flush=True)


if __name__ == "__main__":
    main()
