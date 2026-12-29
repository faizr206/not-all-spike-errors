"""On-the-fly rendering of the snn-temporal rotation benchmarks (reversal/OddCount).

Port of `snn-temporal/src/tsnn/data/rotation.py` so training batches can be
rendered fresh (new labels and angles every draw), matching the original
benchmark protocol: sequences are an infinite stream, never repeated. The fixed
test splits rendered by scripts/generate_rot_task_data.py stay on disk as .npz.

Tasks (T=16 frames of 32x32, 4 classes):
  reversal : disc rotates at a random per-sequence speed and reverses direction
             r in {0..3} times -> label r (order-sensitive).
  oddcount : static disc jumps +45 deg in k in {0..3} random frames -> label k
             (order-free integration).

Source images come from the snn-temporal parquet caches (MNIST binarized,
digit 0 excluded; CIFAR-10 continuous).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

T = 16
NCLS: dict[str, int] = {"reversal": 4, "oddcount": 4}

_DISK_CACHE: dict[tuple[int, float, str], torch.Tensor] = {}


def disk(n: int = 32, r: float = 16.0, device: str = "cpu") -> torch.Tensor:
    key = (n, r, str(device))
    if key not in _DISK_CACHE:
        c = (n - 1) / 2
        ys, xs = torch.meshgrid(
            torch.arange(n, device=device) - c,
            torch.arange(n, device=device) - c,
            indexing="ij",
        )
        _DISK_CACHE[key] = ((xs**2 + ys**2) <= r**2).float()
    return _DISK_CACHE[key]


def rotate(x: torch.Tensor, deg: torch.Tensor, up: int = 1) -> torch.Tensor:
    """Rotate (B,C,H,W) float images by per-sample degrees; up>1 resamples at up-x."""
    B, C, H, W = x.shape
    if up > 1:
        x = F.interpolate(x, scale_factor=up, mode="bicubic", align_corners=False)
    th = torch.deg2rad(deg)
    A = torch.stack(
        [
            torch.stack([th.cos(), -th.sin(), torch.zeros_like(th)], 1),
            torch.stack([th.sin(), th.cos(), torch.zeros_like(th)], 1),
        ],
        1,
    )
    x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), mode="bilinear", align_corners=False)
    return F.interpolate(x, size=(H, W), mode="area") if up > 1 else x


def angles(task: str, y: torch.Tensor, g: torch.Generator, t: int = T) -> torch.Tensor:
    """Per-sample frame angles (B,t) in degrees for labels y, drawn with generator g."""
    B, dev = len(y), y.device
    uniform = lambda *s: torch.rand(*s, device=dev, generator=g)
    if task == "oddcount":
        odd = torch.argsort(uniform(B, t), 1) < y[:, None]
        return 360 * uniform(B, 1) + 45.0 * odd.float()
    mag = ((10 + 50 * uniform(B, 1)) * (0.5 + uniform(B, t - 1))).clamp(max=60)
    flips = torch.zeros(B, t - 1, device=dev)
    pos = torch.argsort(uniform(B, t - 2), 1) + 1  # a flip at index p reverses steps p, p+1, ...
    flips.scatter_(1, pos, (torch.arange(t - 2, device=dev)[None] < y[:, None]).float())
    steps = mag * torch.where(uniform(B, 1) < 0.5, -1.0, 1.0) * (1 - 2 * (flips.cumsum(1) % 2))
    start = 360 * uniform(B, 1)
    return torch.cat([start, start + steps.cumsum(1)], 1)


def frames(x: torch.Tensor, ang: torch.Tensor, binary: bool, t: int = T) -> torch.Tensor:
    """uint8 images (B,C,32,32), angles (B,t) -> circular frames (B,t,C,32,32)."""
    m = disk(device=str(x.device))
    src = (x.float() / 255 if binary else (x.float() / 255)) * m
    fr = rotate(src.repeat_interleave(t, 0), ang.flatten() % 360, up=4) * m
    return ((fr > 0.5).float() if binary else fr).view(len(x), t, *x.shape[1:])


def sequences(x: torch.Tensor, y: torch.Tensor, g: torch.Generator, binary: bool, task: str, t: int = T) -> torch.Tensor:
    """Render a batch of sequences of length t for labels y."""
    ang = angles(task, y, g, t=t)
    return frames(x, ang, binary, t=t)


def load_image_pool(source: str, data_root: str | Path, limit: int | None = None) -> torch.Tensor:
    """Load source images as uint8 (N,C,32,32) on CPU from the snn-temporal parquet cache.

    mnist : column `image` (PNG L 28x28) + `label`; digit 0 excluded (rotation
            invariant), padded 28->32. c10 : column `img` (PNG RGB 32x32).
    """
    import pyarrow.parquet as pq
    from PIL import Image

    data_root = Path(data_root)
    if source == "mnist":
        path = data_root / "mnist" / "mnist_train.parquet"
    elif source == "c10":
        path = data_root / "c10_train.parquet"
    else:
        raise ValueError(f"Unsupported rot-task source: {source}")

    table = pq.read_table(path)
    frames_col = "image" if source == "mnist" else "img"
    label_col = "label" if source == "mnist" else "fine_label"
    images = table.column(frames_col).to_pylist()
    labels = table.column(label_col).to_pylist()
    out = []
    for img, label in zip(images, labels):
        if source == "mnist" and int(label) == 0:
            continue
        arr = np.array(Image.open(io.BytesIO(img["bytes"])))
        if source == "mnist":
            arr = np.pad(arr, ((2, 2), (2, 2)))
        out.append(arr)
        if limit is not None and len(out) >= limit:
            break
    x = torch.from_numpy(np.stack(out)).contiguous()
    return x if x.ndim == 4 else x[:, None]  # [N, C, 32, 32]


class RotTaskDataset(Dataset):
    """Index-only dataset; rendering happens in the collate_fn (see make_rot_collate)."""

    def __init__(self, length: int) -> None:
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> int:
        return idx


def make_rot_collate(
    pool: torch.Tensor,
    task: str,
    binary: bool,
    seed: int,
    device: torch.device,
):
    """Fresh labels + angles per batch, rendered on `device` (GPU-render like the original).

    The generator lives in the main process (num_workers=0), so batches are
    reproducible given `seed` yet never repeat across epochs.
    """
    if task not in NCLS:
        raise ValueError(f"Unsupported rot task: {task}")
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))

    def collate(indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.as_tensor(list(indices), dtype=torch.long, device=pool.device)
        y = torch.randint(0, NCLS[task], (len(idx),), device=pool.device, generator=g)
        fr = sequences(pool[idx], y, g, binary, task)  # [B, T, C, 32, 32]
        x = fr.reshape(fr.shape[0], fr.shape[1], -1).float()
        return x.cpu(), y.cpu()

    return collate


def rot_task_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the dataset config for name == rot_task."""
    task = str(cfg.get("task", "reversal")).lower()
    if task not in NCLS:
        raise ValueError(f"dataset.task must be one of {sorted(NCLS)}, got {task}")
    return {"task": task}
