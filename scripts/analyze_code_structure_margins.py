#!/usr/bin/env python
"""Margin-structure probe (companion to analyze_code_structure.py).

The main probe script measures op dose-response and shuffle sensitivity but
no longer writes flip-by-margin tables.  This companion script answers:

  M1  How large is the clean decision margin (top1 - top2 logit gap) of
      correct predictions, in absolute and cosine-normalized units?
  M2  Are flips concentrated in low-margin predictions?  (flip rate by
      clean-margin quintile per op/level)
  M3  How big is the logit displacement caused by each edit op relative to
      the margin it has to cross?  (||d logits|| / margin -- the noise scale
      of the cosine-to-accuracy law, per dataset)

Reuses the model-building / forward / edit-op machinery of
scripts/analyze_code_structure.py by importing it (never modifies it).

Outputs -> <output-dir>/
  clean_margins.csv      per-experiment clean margin / confidence / per-class stats
  flip_by_margin.csv     flip rate by clean-margin quintile per op/level
  margins_REPORT.md      compact auto-summary
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import random
import sys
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

from src.config import load_config
from src.data import make_loaders
from src.models import build_model


@torch.no_grad()
def collect_logits(model, loader, device, edit=None):
    """Return (logits [N,C], labels [N]) with an optional global hidden edit."""
    stages = [name for name, _ in aea.spiking_stages(model)]
    outs, ys = [], []
    model._hidden_edit = {}
    model._global_edit = edit
    for x, y in loader:
        logits = acs.forward_logits(model, x.to(device), stages)["logits"]
        outs.append(logits.float().cpu())
        ys.append(y)
    model._global_edit = None
    model._hidden_edit = {}
    return torch.cat(outs), torch.cat(ys)


def main() -> None:
    parser = argparse.ArgumentParser(description="Margin-structure probe")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", required=True,
                        help="Comma-separated exp[@depth[@width]] entries")
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--levels", default="0.1,0.3,0.5")
    parser.add_argument("--op-repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=24601)
    args = parser.parse_args()

    acs.set_seed(args.seed)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [float(v) for v in args.levels.split(",")]

    clean_rows: list[dict] = []
    flip_rows: list[dict] = []
    report_lines: list[str] = [
        "# Margin-structure probe", "",
        f"config `{args.config}` -- models `{args.models}`", "",
    ]

    for spec in args.models.split(","):
        exp, depth, width, spec_config = acs.parse_model_spec(spec.strip())
        config_path = spec_config or args.config
        ckpt = Path(args.results_root) / exp / "checkpoint_best.pt"
        cfg = load_config(config_path)
        if width:
            cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
        cfg["dataset"]["loader"]["num_workers"] = args.num_workers
        cfg["dataset"]["loader"]["eval_batch_size"] = args.eval_batch_size
        if args.max_samples > 0:
            cfg["dataset"]["test_subset"] = args.max_samples
        loaders = make_loaders(cfg)
        model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        model._hidden_edit = {}
        model._global_edit = None
        print(f"[{exp}] loaded {ckpt.name}", flush=True)

        # ---- clean logits, margins --------------------------------------
        clean_logits, ys = collect_logits(model, loaders.test, device)
        pred = clean_logits.argmax(dim=1)
        correct = pred == ys
        top2 = clean_logits.topk(2, dim=1).values
        margin = top2[:, 0] - top2[:, 1]
        l2 = clean_logits.norm(dim=1).clamp_min(1e-8)
        rel_margin = margin / l2  # cosine-style, scale-invariant
        true_prob = torch.softmax(clean_logits, dim=1).gather(1, ys[:, None]).squeeze(1)
        clean_acc = correct.float().mean().item()

        m = correct
        row = {
            "experiment": exp,
            "clean_accuracy": clean_acc,
            "n": int(ys.numel()),
            "margin_mean_correct": margin[m].mean().item() if m.any() else float("nan"),
            "margin_median_correct": margin[m].median().item() if m.any() else float("nan"),
            "margin_q10_correct": torch.quantile(margin[m].float(), 0.1).item() if m.any() else float("nan"),
            "margin_q25_correct": torch.quantile(margin[m].float(), 0.25).item() if m.any() else float("nan"),
            "margin_q75_correct": torch.quantile(margin[m].float(), 0.75).item() if m.any() else float("nan"),
            "margin_q90_correct": torch.quantile(margin[m].float(), 0.9).item() if m.any() else float("nan"),
            "relmargin_median_correct": rel_margin[m].median().item() if m.any() else float("nan"),
            "relmargin_q25_correct": torch.quantile(rel_margin[m].float(), 0.25).item() if m.any() else float("nan"),
            "trueprob_mean_correct": true_prob[m].mean().item() if m.any() else float("nan"),
            "trueprob_median_correct": true_prob[m].median().item() if m.any() else float("nan"),
            "logit_l2_mean": l2.mean().item(),
        }
        clean_rows.append(row)
        print(f"[{exp}] clean acc {clean_acc:.4f}  median margin {row['margin_median_correct']:.3f} "
              f"(rel {row['relmargin_median_correct']:.3f})", flush=True)

        # per-class clean stats
        for cls in sorted(set(int(v) for v in ys.tolist())):
            cm = ys == cls
            ccorrect = cm & correct
            clean_rows.append({
                "experiment": exp,
                "clean_accuracy": ccorrect.sum().item() / max(cm.sum().item(), 1),
                "n": int(cm.sum().item()),
                "margin_mean_correct": margin[ccorrect].mean().item() if ccorrect.any() else float("nan"),
                "margin_median_correct": margin[ccorrect].median().item() if ccorrect.any() else float("nan"),
                "relmargin_median_correct": rel_margin[ccorrect].median().item() if ccorrect.any() else float("nan"),
                "trueprob_mean_correct": true_prob[ccorrect].mean().item() if ccorrect.any() else float("nan"),
            } | {"class": cls})

        # quintile edges from correct-sample margins
        if m.any():
            edges = torch.quantile(margin[m].float(), torch.tensor([0.2, 0.4, 0.6, 0.8]))
            quintile = torch.clamp(torch.searchsorted(edges, margin), 0, 4)  # 0..4
        else:
            quintile = torch.zeros_like(margin, dtype=torch.long)

        # ---- per-op edits: flips by margin quintile + logit displacement --
        factories = {
            "deletion": (lambda p: aea.uniform_edit(p, insert=False)),
            "insertion": (lambda p: aea.uniform_edit(p, insert=True)),
            "swap_uniform": aea.uniform_swap,
            "ins_proportional": aea.proportional_insertion,
            "del_countmatched": aea.countmatched_deletion,
        }
        report_lines.append(f"## {exp}")
        report_lines.append("")
        report_lines.append(f"- clean acc {clean_acc:.4f}; median correct margin "
                            f"{row['margin_median_correct']:.3f}; median rel margin "
                            f"{row['relmargin_median_correct']:.3f}; quintile edges "
                            f"{[round(v, 3) for v in edges.tolist()]}")
        report_lines.append("")
        report_lines.append("| op | level | Q1 flip | Q2 | Q3 | Q4 | Q5 | all | mean ||dlogit||/median margin |")
        report_lines.append("|---|---|---|---|---|---|---|---|---|")
        for op, factory in factories.items():
            for level in levels:
                q_flips = torch.zeros(5, dtype=torch.long)
                q_n = torch.zeros(5, dtype=torch.long)
                flips_all = 0
                n_all = 0
                delta_l2_sum = 0.0
                n_delta = 0
                for repeat in range(args.op_repeats):
                    torch.manual_seed(args.seed + 7919 * repeat + int(round(level * 100_000)))
                    edit = factory(level)
                    ed_logits, ed_ys = collect_logits(model, loaders.test, device, edit=edit)
                    assert torch.equal(ed_ys, ys), "test loader order must be deterministic"
                    ed_pred = ed_logits.argmax(dim=1)
                    flip = ed_pred != pred
                    q_flips += torch.bincount(quintile[correct][flip[correct]],
                                              minlength=5)[:5]
                    q_n += torch.bincount(quintile[correct], minlength=5)[:5]
                    flips_all += int(flip[correct].sum())
                    n_all += int(correct.sum())
                    delta_l2_sum += (ed_logits - clean_logits).norm(dim=1).sum().item()
                    n_delta += ys.numel()
                rates = [q_flips[q].item() / max(q_n[q].item(), 1) for q in range(5)]
                rate_all = flips_all / max(n_all, 1)
                mean_delta = delta_l2_sum / max(n_delta, 1)
                med = row["margin_median_correct"]
                ratio = mean_delta / med if med and med == med else float("nan")
                flip_rows.append({
                    "experiment": exp, "op": op, "level": level, "quintile": "all",
                    "n": n_all, "flips": flips_all, "flip_rate": rate_all,
                    "mean_delta_logit_l2": mean_delta,
                    "delta_over_median_margin": ratio,
                })
                for q in range(5):
                    flip_rows.append({
                        "experiment": exp, "op": op, "level": level, "quintile": q + 1,
                        "n": int(q_n[q]), "flips": int(q_flips[q]),
                        "flip_rate": rates[q],
                        "mean_delta_logit_l2": mean_delta,
                        "delta_over_median_margin": ratio,
                    })
                report_lines.append(
                    f"| {op} | {level:g} | " + " | ".join(f"{r:.3f}" for r in rates)
                    + f" | {rate_all:.3f} | {ratio:.2f} |")
                print(f"  {op} p={level:g}: flip(correct) {rate_all:.4f} "
                      f"Q1 {rates[0]:.3f} Q5 {rates[4]:.3f} ||dlogit||/medmargin {ratio:.2f}", flush=True)
        report_lines.append("")

        # persist incrementally
        write_outputs(out_dir, clean_rows, flip_rows, report_lines,
                      {"config": args.config, "models": args.models,
                       "max_samples": args.max_samples, "op_repeats": args.op_repeats})

    write_outputs(out_dir, clean_rows, flip_rows, report_lines,
                  {"config": args.config, "models": args.models,
                   "max_samples": args.max_samples, "op_repeats": args.op_repeats})
    print(f"wrote {out_dir}", flush=True)


def write_outputs(out_dir: Path, clean_rows, flip_rows, report_lines, meta: dict) -> None:
    clean_fields = ["experiment", "class", "clean_accuracy", "n",
                    "margin_mean_correct", "margin_median_correct",
                    "margin_q10_correct", "margin_q25_correct",
                    "margin_q75_correct", "margin_q90_correct",
                    "relmargin_median_correct", "relmargin_q25_correct",
                    "trueprob_mean_correct", "trueprob_median_correct",
                    "logit_l2_mean"]
    with (out_dir / "clean_margins.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=clean_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clean_rows)
    flip_fields = ["experiment", "op", "level", "quintile", "n", "flips",
                   "flip_rate", "mean_delta_logit_l2", "delta_over_median_margin"]
    with (out_dir / "flip_by_margin.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=flip_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flip_rows)
    (out_dir / "margins_probe_meta.json").write_text(__import__("json").dumps(meta, indent=2))
    (out_dir / "margins_REPORT.md").write_text("\n".join(report_lines) + "\n")


if __name__ == "__main__":
    main()
