#!/usr/bin/env python
"""Non-spiking (analog) control for the spike-edit asymmetry.

The report's central claim is that uniform spike INSERTION is catastrophic
while uniform spike DELETION is nearly free, because insertion scrambles the
direction of the population rate code that a linear readout consumes.  All
evidence so far comes from spiking (LIF) networks.  This script tests the
non-spiking counterfactual on the existing trained rate MLP
(results/shd_rate_mlp, config/shd_rate_mlp.yaml): a plain ReLU+BatchNorm MLP
reading the 700-channel mean firing rate of SHD.

Matched-L0 edits are applied to the BINARY input spike matrix [T, 700] before
time-collapse, exactly mirroring the spike-edit budget definition:

  deletion(p)   set a uniformly random p-fraction of the 1-entries to 0
  insertion(p)  set floor(p * n_ones) uniformly random 0-entries to 1
                (same number of edited bins as deletion at the same p)
  swap(p)       move a p-fraction of the 1-entries to uniformly random
                zero positions (count-preserving relocation)

If the deletion/insertion asymmetry is a property of linear-readout rate
codes (not of spikes per se), the analog MLP should reproduce the ordering
deletion ~ swap-free-ish > insertion under INPUT-scope edits.

Outputs -> results/shd_rate_mlp/input_edit_asymmetry/
  input_edit_asymmetry.csv   per op x level x repeat
  REPORT.md                  short summary
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_shd_rate_mlp import RateMLP, RateVectorDataset  # noqa: E402
from src.data import SHDDataset  # noqa: E402

CONFIG = ROOT / "config" / "shd_rate_mlp.yaml"
CKPT = ROOT / "results" / "shd_rate_mlp" / "checkpoint_best.pt"
OUT = ROOT / "results" / "shd_rate_mlp" / "input_edit_asymmetry"
LEVELS = (0.1, 0.3, 0.5)
REPEATS = 3
OPS = ("deletion", "insertion", "swap")
SEED = 12345
MAX_SAMPLES = 0  # full SHD test set (2264 samples)


def centered_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine after removing the per-sample mean over channels (common mode)."""
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def edit_matrix(spikes: torch.Tensor, op: str, p: float, gen: torch.Generator) -> torch.Tensor:
    """spikes: [T, F] binary. Returns an edited copy (same shape)."""
    out = spikes.clone()
    flat = out.flatten()
    ones = flat.nonzero(as_tuple=False).flatten()
    n_edit = int(p * ones.numel())
    if n_edit == 0:
        return out
    perm = torch.randperm(ones.numel(), generator=gen)[:n_edit]
    chosen = ones[perm]
    if op == "deletion":
        flat[chosen] = 0.0
    elif op == "insertion":
        # ADD new spikes at uniformly random zero positions (budget-matched to
        # deletion: floor(p * n_ones) additional bins set to 1).
        zeros = (flat == 0).nonzero(as_tuple=False).flatten()
        dest = zeros[torch.randperm(zeros.numel(), generator=gen)[:n_edit]]
        flat[dest] = 1.0
    else:  # swap: relocate existing spikes (count-preserving)
        zeros = (flat == 0).nonzero(as_tuple=False).flatten()
        dest = zeros[torch.randperm(zeros.numel(), generator=gen)[:n_edit]]
        flat[chosen] = 0.0
        flat[dest] = 1.0
    return flat.view_as(out)


def main() -> None:
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--checkpoint", default=str(CKPT))
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument(
        "--bn-recalibrate", action="store_true",
        help="Before each condition, re-estimate every BatchNorm's running statistics from the "
             "training set edited with the same op and budget (then restore them).",
    )
    args = parser.parse_args()
    out_dir = Path(args.output_dir)

    cfg = yaml.safe_load(Path(args.config).read_text())
    ds_cfg = cfg["dataset"]
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_test = SHDDataset(
        Path(ds_cfg.get("root", "data/SHD")) / str(ds_cfg.get("test_file", "shd_test.h5")),
        input_features=int(ds_cfg.get("input_features", 700)),
        timesteps=int(ds_cfg.get("timesteps", 100)),
        duration_s=float(ds_cfg.get("duration_s", 1.4)),
        binary=bool(ds_cfg.get("binary", True)),
    )
    num_classes = 20
    model = RateMLP(cfg.get("model", {}), int(ds_cfg.get("input_features", 700)), num_classes)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval().to(device)

    # Pre-load the whole (small) test set: binary tensors [T, F] + labels.
    spikes_all, labels_all = [], []
    for i in range(len(base_test)):
        x, _y = base_test[i]
        if torch.is_tensor(_y):
            y = int(_y.item())
        else:
            y = int(_y)
        spikes_all.append(x)
        labels_all.append(y)
    if MAX_SAMPLES:
        spikes_all, labels_all = spikes_all[:MAX_SAMPLES], labels_all[:MAX_SAMPLES]
    labels = torch.tensor(labels_all, device=device)

    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if args.bn_recalibrate and not bns:
        raise SystemExit("--bn-recalibrate given but the model has no BatchNorm layers")
    bn_saved = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone(),
                 m.momentum) for m in bns]
    train_spikes: list[torch.Tensor] = []
    if args.bn_recalibrate:
        base_train = SHDDataset(
            Path(ds_cfg.get("root", "data/SHD")) / str(ds_cfg.get("train_file", "shd_train.h5")),
            input_features=int(ds_cfg.get("input_features", 700)),
            timesteps=int(ds_cfg.get("timesteps", 100)),
            duration_s=float(ds_cfg.get("duration_s", 1.4)),
            binary=bool(ds_cfg.get("binary", True)),
        )
        train_spikes = [base_train[i][0] for i in range(len(base_train))]

    def recalibrate_bn(spikes: list[torch.Tensor]) -> None:
        for m in bns:
            m.reset_running_stats()
            m.momentum = None  # cumulative average over all training samples
            m.train()
        with torch.no_grad():
            for start in range(0, len(spikes), 512):
                rates = torch.stack([s.mean(dim=0) for s in spikes[start:start + 512]]).to(device)
                model(rates)
        for m in bns:
            m.eval()

    def restore_bn() -> None:
        for m, (mean, var, nbt, momentum) in zip(bns, bn_saved):
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)
            m.num_batches_tracked.copy_(nbt)
            m.momentum = momentum

    def logits_from(spikes: list[torch.Tensor]) -> torch.Tensor:
        rates = torch.stack([s.mean(dim=0) for s in spikes]).to(device)
        with torch.no_grad():
            return model(rates), rates

    clean_logits, clean_rates = logits_from(spikes_all)
    clean_acc = (clean_logits.argmax(dim=1) == labels).float().mean().item()
    print(f"clean accuracy: {clean_acc:.4f}  (n={len(labels)})")
    clean_recal_acc = None
    if args.bn_recalibrate:
        recalibrate_bn(train_spikes)
        clean_recal_acc = (logits_from(spikes_all)[0].argmax(dim=1) == labels).float().mean().item()
        restore_bn()
        print(f"clean accuracy with BN recalibrated on clean train data: {clean_recal_acc:.4f}")

    rows = []
    for repeat in range(REPEATS):
        gen = torch.Generator().manual_seed(SEED + 1000 * repeat + 7)
        for op in OPS:
            for p in LEVELS:
                if args.bn_recalibrate:
                    recalibrate_bn([edit_matrix(s, op, p, gen) for s in train_spikes])
                edited = [edit_matrix(s, op, p, gen) for s in spikes_all]
                logits, rates = logits_from(edited)
                if args.bn_recalibrate:
                    restore_bn()
                acc = (logits.argmax(dim=1) == labels).float().mean().item()
                cos = centered_cosine(rates, clean_rates).mean().item()
                raw_cos = torch.nn.functional.cosine_similarity(
                    rates, clean_rates, dim=-1
                ).mean().item()
                rate_ratio = (rates.sum(dim=1) / clean_rates.sum(dim=1).clamp_min(1e-9)).mean().item()
                rows.append(
                    dict(
                        op=op,
                        level=p,
                        repeat=repeat,
                        accuracy=round(acc, 4),
                        accuracy_drop_pp=round((clean_acc - acc) * 100, 2),
                        cosine_centered=round(cos, 4),
                        cosine_raw=round(raw_cos, 4),
                        rate_ratio=round(rate_ratio, 4),
                    )
                )
                print(
                    f"{op:9s} p={p:.1f} rep={repeat}: acc={acc:.4f} "
                    f"({(clean_acc - acc) * 100:+.1f} pp)  c_cos={cos:.3f}  rate_ratio={rate_ratio:.3f}"
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "input_edit_asymmetry.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Mean-over-repeats summary for the report.
    import statistics as st

    lines = [
        "# Analog (non-spiking) control: matched-L0 input edits on shd_rate_mlp",
        "",
        f"- Checkpoint: `{args.checkpoint}` (use_batchnorm={bool(bns)})",
        f"- Clean accuracy: `{clean_acc:.4f}` (ReLU MLP, 2x512, mean-rate input)",
        f"- BatchNorm recalibrated on edited training data per condition: {args.bn_recalibrate}"
        + (f" (clean, recalibrated on clean train data: `{clean_recal_acc:.4f}`)" if clean_recal_acc is not None else ""),
        f"- Protocol: binary input matrix edits (deletion/insertion/swap), budgets 0.1/0.3/0.5,",
        f"  insertion budget-matched to deletion (floor(p * n_ones) bins), {REPEATS} repeats, seed {SEED}",
        "",
        "| op | p | acc (mean) | drop (pp) | centered cosine | rate ratio |",
        "|---|---|---|---|---|---|",
    ]
    for op in OPS:
        for p in LEVELS:
            sub = [r for r in rows if r["op"] == op and r["level"] == p]
            acc = st.mean(r["accuracy"] for r in sub)
            drop = st.mean(r["accuracy_drop_pp"] for r in sub)
            cos = st.mean(r["cosine_centered"] for r in sub)
            rr = st.mean(r["rate_ratio"] for r in sub)
            lines.append(f"| {op} | {p} | {acc:.3f} | {drop:+.1f} | {cos:.3f} | {rr:.3f} |")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir}/input_edit_asymmetry.csv and REPORT.md")


if __name__ == "__main__":
    main()
