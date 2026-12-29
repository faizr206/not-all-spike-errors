"""Materialize the snn-temporal rotation benchmarks (reversal / OddCount) as dense .npz.

The snn-temporal project defines two synthetic temporal benchmarks rendered on the
fly from MNIST/CIFAR-10 images (tsnn.data.rotation, T=16 frames of 32x32, 4 classes):

  reversal : a disc (circular crop) rotates at a random per-sequence speed and
             reverses direction r in {0..3} times at random steps -> label r.
             Reading the label requires spike ORDER (direction trace).
  oddcount : a static disc jumps by +45 degrees in k in {0..3} randomly chosen
             frames -> label k. Order-free temporal INTEGRATION.

This script renders the fixed, seeded test splits (and optionally fixed train
splits) and stores them as dense [N, T, F] arrays (x uint8 {0,1} for binarized
MNIST, y int64) compatible with dr_snn. Training uses on-the-fly rendering
(src/rot_task.py) following the original protocol (fresh sequences every
batch); only the test split must be frozen on disk so the perturbation and
asymmetry analyses see a fixed evaluation set.

The rendering code is imported from the snn-temporal repository so the tasks are
bit-identical to the original benchmarks.

Example:
  python scripts/generate_rot_task_data.py \
      --source-root /path/to/snn-temporal \
      --data-root /path/to/snn-temporal/data
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

TASK_ABBR = {"reversal": "rev", "oddcount": "odd"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        default=os.environ.get("TSNN_REPO"),
        required="TSNN_REPO" not in os.environ,
        help="snn-temporal repository root (must contain src/tsnn/data/rotation.py).",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("TSNN_DATA"),
        required="TSNN_DATA" not in os.environ,
        help="Directory with the source MNIST/CIFAR-10 parquet caches (TSNN_DATA).",
    )
    parser.add_argument("--data", default="mnist", choices=("mnist", "c10"))
    parser.add_argument("--tasks", default="reversal,oddcount")
    parser.add_argument("--splits", default="test", help="Comma-separated subset of {train,test}.")
    parser.add_argument("--n-train", type=int, default=100_000)
    parser.add_argument("--n-test", type=int, default=10_000)
    parser.add_argument("--chunk", type=int, default=1_000, help="Sequences rendered per GPU batch.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the train split.")
    parser.add_argument("--test-seed", type=int, default=1234, help="Seed for the test split.")
    parser.add_argument("--out-root", default="data/rot_tasks")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="Regenerate even if the .npz files exist.")
    return parser.parse_args()


def image_index_order(pool_size: int, n: int, seed: int) -> torch.Tensor:
    """Deterministic image sampling order (randperm cycles, wrap-around)."""
    gen = torch.Generator().manual_seed(seed)
    cycles = n // pool_size + 1
    return torch.cat([torch.randperm(pool_size, generator=gen) for _ in range(cycles)])[:n]


def render_split(
    task: str,
    pool: torch.Tensor,
    n: int,
    seed: int,
    num_classes: int,
    *,
    binary: bool,
    timesteps: int,
    features: int,
    chunk: int,
    device: torch.device,
    sequences_fn,
) -> tuple[np.ndarray, np.ndarray]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    order = image_index_order(len(pool), n, seed)
    xs = np.empty((n, timesteps, features), dtype=np.uint8 if binary else np.float16)
    ys = np.empty(n, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n, chunk):
            sel = order[start : start + chunk].to(device)
            y = torch.randint(0, num_classes, (len(sel),), device=device, generator=g)
            frames = sequences_fn(pool[sel], y, g, binary, task)  # [B, T, C, 32, 32]
            flat = frames.reshape(frames.shape[0], timesteps, -1)
            if binary:
                block = (flat > 0.5).to(torch.uint8)
            else:
                block = flat.to(torch.float16)
            xs[start : start + len(sel)] = block.cpu().numpy()
            ys[start : start + len(sel)] = y.cpu().numpy()
    return xs, ys


def main() -> None:
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in TASK_ABBR]
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}; expected subsets of {sorted(TASK_ABBR)}")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    bad = [s for s in splits if s not in {"train", "test"}]
    if bad:
        raise ValueError(f"Unknown splits: {bad}; expected subsets of ['train', 'test']")
    if not torch.cuda.is_available():
        raise RuntimeError("Rotation rendering requires CUDA (tsnn.data.rotation.disk defaults to cuda).")

    source_root = Path(args.source_root).resolve()
    if not (source_root / "src" / "tsnn" / "data" / "rotation.py").exists():
        raise FileNotFoundError(f"rotation.py not found under {source_root}/src/tsnn/data")

    # tsnn.paths reads TSNN_DATA at import time, so set it before importing tsnn.
    os.environ["TSNN_DATA"] = str(Path(args.data_root).resolve())
    sys.path.insert(0, str(source_root / "src"))

    from tsnn.data.rotation import NCLS, T, load_source, sequences  # noqa: E402

    device = torch.device(args.device)
    x_train, _, x_test, _ = load_source(args.data)  # uint8 [N, C, 32, 32] on device
    binary = args.data == "mnist"
    features = int(np.prod(x_train.shape[1:]))  # C * 32 * 32

    out_dir = ROOT / args.out_root
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": str(source_root),
        "source_data": str(Path(args.data_root).resolve()),
        "source_images": args.data,
        "binary_frames": binary,
        "tasks": tasks,
        "timesteps": int(T),
        "input_features": features,
        "num_classes": int(NCLS[tasks[0]]),
        "rendering": "tsnn.data.rotation.sequences (imported verbatim from snn-temporal)",
        "splits": {},
    }

    for task in tasks:
        num_classes = int(NCLS[task])
        for split in splits:
            if split == "train":
                pool, n, seed = x_train, args.n_train, args.seed
            else:
                pool, n, seed = x_test, args.n_test, args.test_seed
            out_path = out_dir / f"{TASK_ABBR[task]}_{args.data}_{split}.npz"
            if out_path.exists() and not args.force:
                print(f"[skip] {out_path} exists (use --force to regenerate)")
                continue
            print(f"[render] {task}/{split}: n={n} seed={seed} pool={len(pool)}", flush=True)
            xs, ys = render_split(
                task,
                pool,
                n,
                seed,
                num_classes,
                binary=binary,
                timesteps=int(T),
                features=features,
                chunk=args.chunk,
                device=device,
                sequences_fn=sequences,
            )
            np.savez_compressed(out_path, x=xs, y=ys)
            counts = {int(k): int(v) for k, v in zip(*np.unique(ys, return_counts=True))}
            print(f"[done] {out_path} x={xs.shape} {xs.dtype} labels={counts}", flush=True)
            meta["splits"][f"{task}/{split}"] = {
                "path": str(out_path),
                "n": int(n),
                "seed": int(seed),
                "label_counts": counts,
            }

    meta_path = out_dir / f"{TASK_ABBR[tasks[0]]}_{args.data}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[meta] {meta_path}")


if __name__ == "__main__":
    main()
