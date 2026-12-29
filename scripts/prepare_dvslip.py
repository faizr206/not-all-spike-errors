"""DVS-Lip raw events -> binned event-count frames for the spike-edit experiments.

Input: the tonic layout ``<raw>/{train,test}/<word>/*.npy``, one structured array
per clip with fields (t [us], x, y, p) on the 128x128 mouth crop (Tan et al. 2022,
100 words, official speaker split).

Output (``<out>/T<T>/``):
  train_x.npy, test_x.npy  uint8 (N, T, 2, size, size) event counts, clipped at 255
  train_y.npy, test_y.npy  int64 labels, words in sorted order
  classes.txt              the word for each label
  .complete                written last; jobs check it before training

Each clip is split by time into T equal bins (same scheme as the paper's DVS
Gesture / CIFAR10-DVS frames) and pixel coordinates are rescaled 128 -> size.
The binning matches build_dvslip() in temporal_SNN/src/tsnn/data/neuro.py.
The loader in src/data.py binarizes the counts (count > 0) per sample.
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SENSOR = 128


def bin_events(path: str, T: int, size: int) -> np.ndarray:
    ev = np.load(path)
    fr = np.zeros((T, 2, size, size), np.int32)
    t = ev["t"].astype(np.int64)
    if len(t):
        x = ev["x"].astype(np.int64)
        y = ev["y"].astype(np.int64)
        p = ev["p"].astype(np.int64)
        span = max(1, int(t.max() - t.min()) + 1)
        tb = np.minimum((t - t.min()) * T // span, T - 1)
        np.add.at(
            fr,
            (tb, p, np.minimum(y * size // SENSOR, size - 1), np.minimum(x * size // SENSOR, size - 1)),
            1,
        )
    return np.minimum(fr, 255).astype(np.uint8)


def _work(args: tuple[str, int, int]) -> np.ndarray:
    return bin_events(*args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/tsnn_raw/DVS-Lip")
    ap.add_argument("--out", default="data/DVS-Lip_frames")
    ap.add_argument("--timesteps", type=int, default=30)
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out) / f"T{args.timesteps}"
    marker = out / ".complete"
    if marker.exists():
        print(f"already complete: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)

    classes = sorted(d.name for d in (raw / "train").iterdir() if d.is_dir())
    test_classes = sorted(d.name for d in (raw / "test").iterdir() if d.is_dir())
    if len(classes) != 100 or classes != test_classes:
        raise SystemExit(f"expected the same 100 words in train and test, got {len(classes)}/{len(test_classes)}")
    index = {c: i for i, c in enumerate(classes)}
    (out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    for split in ("train", "test"):
        files = sorted(str(f) for f in (raw / split).glob("*/*.npy"))
        labels = np.array([index[Path(f).parent.name] for f in files], np.int64)
        x = np.lib.format.open_memmap(
            out / f"{split}_x.npy.tmp", mode="w+", dtype=np.uint8,
            shape=(len(files), args.timesteps, 2, args.size, args.size),
        )
        with Pool(args.workers) as pool:
            jobs = [(f, args.timesteps, args.size) for f in files]
            for i, fr in enumerate(pool.imap(_work, jobs, chunksize=32)):
                x[i] = fr
                if (i + 1) % 2000 == 0:
                    print(f"{split}: {i + 1}/{len(files)}", flush=True)
        x.flush()
        del x
        os.replace(out / f"{split}_x.npy.tmp", out / f"{split}_x.npy")
        np.save(out / f"{split}_y.npy", labels)
        xs = np.load(out / f"{split}_x.npy", mmap_mode="r")
        active = float((xs[:: max(1, len(files) // 500)] > 0).mean())
        print(f"{split}: {len(files)} clips, shape {xs.shape}, {len(np.unique(labels))} classes, "
              f"active-pixel fraction (subsample) {active:.4f}", flush=True)

    marker.touch()
    print(f"done: {out}")


if __name__ == "__main__":
    main()
