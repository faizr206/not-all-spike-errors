from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data import random_split
from torchvision import datasets, transforms

if "bool" not in np.__dict__:
    np.bool = np.bool_


@dataclass(frozen=True)
class LoaderBundle:
    train: DataLoader
    test: DataLoader
    input_channels: int
    num_classes: int
    val: DataLoader | None = None


class SHDDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        timesteps: int = 100,
        duration_s: float = 1.4,
        input_features: int = 700,
        binary: bool = True,
    ) -> None:
        self.path = Path(path)
        self.timesteps = timesteps
        self.duration_s = duration_s
        self.input_features = input_features
        self.binary = binary
        self._file = None
        if not self.path.exists():
            raise FileNotFoundError(f"SHD file not found: {self.path}")
        import h5py

        with h5py.File(self.path, "r") as f:
            self._length = len(f["labels"])

    def __len__(self) -> int:
        return self._length

    def _h5(self):
        if self._file is None:
            import h5py

            self._file = h5py.File(self.path, "r")
        return self._file

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        f = self._h5()
        times = np.asarray(f["spikes"]["times"][idx], dtype=np.float32)
        units = np.asarray(f["spikes"]["units"][idx], dtype=np.int64)
        label = int(f["labels"][idx])

        frames = np.zeros((self.timesteps, self.input_features), dtype=np.float32)
        valid = (units >= 0) & (units < self.input_features) & (times >= 0.0) & (times <= self.duration_s)
        if np.any(valid):
            bin_idx = np.floor(times[valid] / self.duration_s * self.timesteps).astype(np.int64)
            bin_idx = np.clip(bin_idx, 0, self.timesteps - 1)
            if self.binary:
                frames[bin_idx, units[valid]] = 1.0
            else:
                np.add.at(frames, (bin_idx, units[valid]), 1.0)
        return torch.from_numpy(frames), label


class NpzTemporalDataset(Dataset):
    """Dense [N, T, F] classification samples stored in .npz (x float32, y int64)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.path}")
        with np.load(self.path) as data:
            self.x = np.ascontiguousarray(data["x"], dtype=np.float32)
            self.y = np.ascontiguousarray(data["y"], dtype=np.int64)
        if self.x.ndim != 3:
            raise ValueError(f"Expected x with shape [N, T, F] in {self.path}, got {self.x.shape}")

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return torch.from_numpy(self.x[idx]), int(self.y[idx])


class EventFrameAugment:
    """Train-time geometric augmentation of [T, C, H, W] event frames.

    One random translation (zero padded, up to ``shift`` pixels per axis) and,
    with ``hflip``, a horizontal flip with probability 0.5, both shared by all
    timesteps of a clip. Only pixel positions move: per-pixel event counts and
    timing are unchanged, so the network is never trained on spike deletion or
    insertion (the perturbations the paper measures).
    """

    def __init__(self, shift: int = 0, hflip: bool = False) -> None:
        self.shift = int(shift)
        self.hflip = bool(hflip)

    @property
    def active(self) -> bool:
        return self.shift > 0 or self.hflip

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.hflip and bool(torch.rand(()) < 0.5):
            x = x.flip(-1)
        if self.shift > 0:
            dy, dx = torch.randint(-self.shift, self.shift + 1, (2,)).tolist()
            h, w = x.shape[-2:]
            out = torch.zeros_like(x)
            out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
                x[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
            x = out
        return x


class MaxPoolFrames:
    """k x k max-pool of [T, C, H, W] frames (an OR over each block once binarized)."""

    def __init__(self, k: int) -> None:
        self.k = int(k)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x.to(torch.float32), self.k)


class ComposeFrames:
    def __init__(self, steps) -> None:
        self.steps = list(steps)

    def __call__(self, x):
        for step in self.steps:
            x = step(x)
        return x


class NpyFrameDataset(Dataset):
    """Event-count frames [N, T, C, H, W] (uint8 .npy) plus int64 labels.

    The frame file is memory-mapped lazily in each process, so DataLoader
    workers share the page cache instead of holding private copies.
    """

    def __init__(self, x_path: str | Path, y_path: str | Path, transform=None) -> None:
        self.x_path = Path(x_path)
        if not self.x_path.exists():
            raise FileNotFoundError(f"Frame file not found: {self.x_path}")
        self.y = np.load(y_path).astype(np.int64)
        shape = np.load(self.x_path, mmap_mode="r").shape
        if len(shape) != 5 or shape[0] != len(self.y):
            raise ValueError(f"Expected [N, T, C, H, W] frames matching {len(self.y)} labels, got {shape}")
        self.transform = transform
        self._x = None

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._x is None:
            self._x = np.load(self.x_path, mmap_mode="r")
        frames = torch.from_numpy(np.array(self._x[idx]))
        if self.transform is not None:
            frames = self.transform(frames)
        return frames, int(self.y[idx])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_x"] = None
        return state


class DVSFrameTransform:
    def __init__(self, img_size: int, binary: bool = True, flatten: bool = False) -> None:
        self.img_size = img_size
        self.binary = binary
        self.flatten = flatten

    def __call__(self, frames) -> torch.Tensor:
        x = torch.as_tensor(frames, dtype=torch.float32)
        if self.binary:
            x = (x > 0).to(torch.float32)
        elif x.max() > 0:
            x = x / x.max().clamp_min(1.0)
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="nearest")
        if self.flatten:
            # [T, C, H, W] -> [T, C*H*W] feature vectors for MLP models.
            x = x.reshape(x.shape[0], -1)
        return x


def _subset(dataset: Dataset, n: int | None, seed: int) -> Dataset:
    if n is None or n <= 0 or n >= len(dataset):
        return dataset
    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=gen)[:n].tolist()
    return Subset(dataset, indices)


def _make_cifar10(cfg: dict[str, Any]) -> LoaderBundle:
    root = Path(cfg.get("root", "data/CIFAR10"))
    img_size = int(cfg.get("img_size", 32))
    download = bool(cfg.get("download", False))
    augment = bool(cfg.get("augment", True))
    train_tfms = []
    if img_size != 32:
        train_tfms.append(transforms.Resize((img_size, img_size)))
    if augment:
        train_tfms.extend([transforms.RandomCrop(img_size, padding=4), transforms.RandomHorizontalFlip()])
    train_tfms.append(transforms.ToTensor())
    test_tfms = []
    if img_size != 32:
        test_tfms.append(transforms.Resize((img_size, img_size)))
    test_tfms.append(transforms.ToTensor())

    train_set = datasets.CIFAR10(root=str(root), train=True, transform=transforms.Compose(train_tfms), download=download)
    test_set = datasets.CIFAR10(root=str(root), train=False, transform=transforms.Compose(test_tfms), download=download)
    train_set = _subset(train_set, cfg.get("train_subset"), int(cfg.get("seed", 0)))
    test_set = _subset(test_set, cfg.get("test_subset"), int(cfg.get("seed", 0)) + 1)
    return _bundle(train_set, test_set, input_channels=3, cfg=cfg)


def _make_cifar10_dvs(cfg: dict[str, Any]) -> LoaderBundle:
    from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

    root_path = Path(cfg.get("root", "data/CIFAR10DVS"))
    root = str(root_path)
    frames_number = int(cfg.get("frames_number", cfg.get("timesteps", 10)))
    img_size = int(cfg.get("img_size", 48))
    transform = DVSFrameTransform(img_size=img_size, binary=bool(cfg.get("binary_frames", True)))
    split_by = str(cfg.get("split_by", "time"))
    try:
        full_set = CIFAR10DVS(
            root=root,
            data_type="frame",
            frames_number=frames_number,
            split_by=split_by,
            transform=transform,
        )
    except FileNotFoundError as exc:
        events_np = root_path / "events_np"
        frames = root_path / f"frames_number_{frames_number}_split_by_{split_by}"
        hint = (
            "CIFAR10-DVS cache looks incomplete. Run:\n"
            f"  python scripts/download_datasets.py "
            f"--dataset cifar10_dvs --data-root {root_path.parent} --frames-number {frames_number} --split-by {split_by}\n"
            f"This will rebuild partial caches such as {events_np} and {frames}."
        )
        raise FileNotFoundError(hint) from exc
    train_set, test_set = _split_to_train_test_set(
        train_ratio=float(cfg.get("train_ratio", 0.9)),
        origin_dataset=full_set,
        num_classes=10,
        random_split=bool(cfg.get("random_split", True)),
    )
    train_set = _subset(train_set, cfg.get("train_subset"), int(cfg.get("seed", 0)))
    test_set = _subset(test_set, cfg.get("test_subset"), int(cfg.get("seed", 0)) + 1)
    return _bundle(train_set, test_set, input_channels=2, cfg=cfg)


def _split_to_train_test_set(
    train_ratio: float,
    origin_dataset: Dataset,
    num_classes: int,
    random_split: bool = False,
) -> tuple[Subset, Subset]:
    """Split class-balanced datasets without loading every sample for labels."""
    label_idx = [[] for _ in range(num_classes)]
    if hasattr(origin_dataset, "samples"):
        for i, sample in enumerate(origin_dataset.samples):
            label_idx[int(sample[1])].append(i)
    else:
        import spikingjelly.datasets as sjds

        return sjds.split_to_train_test_set(
            train_ratio=train_ratio,
            origin_dataset=origin_dataset,
            num_classes=num_classes,
            random_split=random_split,
        )

    if random_split:
        for indices in label_idx:
            np.random.shuffle(indices)

    train_idx = []
    test_idx = []
    for indices in label_idx:
        pos = int(np.ceil(len(indices) * train_ratio))
        train_idx.extend(indices[:pos])
        test_idx.extend(indices[pos:])

    return Subset(origin_dataset, train_idx), Subset(origin_dataset, test_idx)


def _make_shd(cfg: dict[str, Any]) -> LoaderBundle:
    root = Path(cfg.get("root", "data/SHD"))
    timesteps = int(cfg.get("timesteps", 100))
    duration_s = float(cfg.get("duration_s", 1.4))
    input_features = int(cfg.get("input_features", 700))
    train_set = SHDDataset(
        root / str(cfg.get("train_file", "shd_train.h5")),
        timesteps=timesteps,
        duration_s=duration_s,
        input_features=input_features,
        binary=bool(cfg.get("binary", True)),
    )
    test_set = SHDDataset(
        root / str(cfg.get("test_file", "shd_test.h5")),
        timesteps=timesteps,
        duration_s=duration_s,
        input_features=input_features,
        binary=bool(cfg.get("binary", True)),
    )
    train_set = _subset(train_set, cfg.get("train_subset"), int(cfg.get("seed", 0)))
    test_set = _subset(test_set, cfg.get("test_subset"), int(cfg.get("seed", 0)) + 1)
    return _bundle(train_set, test_set, input_channels=input_features, cfg=cfg, num_classes=20)


def _make_temporal_npz(cfg: dict[str, Any]) -> LoaderBundle:
    root = Path(cfg.get("root", "data/temporal_datasets/processed"))
    raw_train = NpzTemporalDataset(root / str(cfg.get("train_file", "train.npz")))
    raw_test = NpzTemporalDataset(root / str(cfg.get("test_file", "test.npz")))
    seed = int(cfg.get("seed", 0))
    train_set = _subset(raw_train, cfg.get("train_subset"), seed)
    test_set = _subset(raw_test, cfg.get("test_subset"), seed + 1)
    return _bundle(
        train_set,
        test_set,
        input_channels=int(cfg.get("input_features", raw_train.x.shape[2])),
        cfg=cfg,
        num_classes=int(cfg.get("num_classes", int(raw_train.y.max()) + 1)),
    )


def _make_rot_task(cfg: dict[str, Any]) -> LoaderBundle:
    """snn-temporal reversal/OddCount benchmarks: fresh rendered train batches
    (on-the-fly, GPU) plus a fixed pre-rendered test split (.npz). Mirrors the
    original protocol where train sequences are never repeated."""
    from .rot_task import NCLS, RotTaskDataset, load_image_pool, make_rot_collate

    task = str(cfg.get("task", "reversal")).lower()
    if task not in NCLS:
        raise ValueError(f"dataset.task must be one of {sorted(NCLS)}, got {task}")
    source = str(cfg.get("source", "mnist")).lower()
    binary = bool(cfg.get("binary", source == "mnist"))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    pool = load_image_pool(source, cfg.get("source_root", "data/rot_tasks/source"))
    train_set = RotTaskDataset(len(pool))
    collate = make_rot_collate(
        pool.to(device), task, binary, int(cfg.get("seed", 0)) + 1, device
    )

    loader_cfg = cfg.get("loader", {})
    batch_size = int(loader_cfg.get("batch_size", cfg.get("batch_size", 128)))
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(loader_cfg.get("num_workers", 0)),
        collate_fn=collate,
        pin_memory=bool(loader_cfg.get("pin_memory", True)),
        drop_last=bool(loader_cfg.get("drop_last", True)),
    )

    test_root = Path(cfg.get("root", "data/rot_tasks"))
    test_set = NpzTemporalDataset(test_root / str(cfg.get("test_file", f"{'rev' if task == 'reversal' else 'odd'}_{source}_test.npz")))
    test_loader = DataLoader(
        test_set,
        batch_size=int(loader_cfg.get("eval_batch_size", batch_size)),
        shuffle=False,
        num_workers=int(loader_cfg.get("eval_num_workers", loader_cfg.get("num_workers", 4))),
        pin_memory=bool(loader_cfg.get("pin_memory", True)),
    )
    input_features = int(np.prod(pool.shape[1:]))
    return LoaderBundle(
        train=train_loader,
        val=None,
        test=test_loader,
        input_channels=input_features,
        num_classes=int(NCLS[task]),
    )


def _make_ssc(cfg: dict[str, Any]) -> LoaderBundle:
    root = Path(cfg.get("root", "data/SSC"))
    timesteps = int(cfg.get("timesteps", 100))
    duration_s = float(cfg.get("duration_s", 1.0))
    input_features = int(cfg.get("input_features", 700))

    def dataset(file_key: str, default: str) -> SHDDataset:
        return SHDDataset(
            root / str(cfg.get(file_key, default)),
            timesteps=timesteps,
            duration_s=duration_s,
            input_features=input_features,
            binary=bool(cfg.get("binary", True)),
        )

    train_set = dataset("train_file", "ssc_train.h5")
    val_set = dataset("validation_file", "ssc_valid.h5")
    test_set = dataset("test_file", "ssc_test.h5")
    seed = int(cfg.get("seed", 0))
    train_set = _subset(train_set, cfg.get("train_subset"), seed)
    val_set = _subset(val_set, cfg.get("validation_subset"), seed + 1)
    test_set = _subset(test_set, cfg.get("test_subset"), seed + 2)
    return _bundle(
        train_set,
        test_set,
        input_channels=input_features,
        cfg=cfg,
        num_classes=35,
        val_set=val_set,
    )


def _make_dvs_gesture(cfg: dict[str, Any]) -> LoaderBundle:
    from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

    root = str(Path(cfg.get("root", "data/DVSGesture/spikingjelly_cache")))
    frames_number = int(cfg.get("frames_number", cfg.get("timesteps", 16)))
    img_size = int(cfg.get("img_size", 48))
    flatten = bool(cfg.get("flatten", False))
    transform = DVSFrameTransform(
        img_size=img_size, binary=bool(cfg.get("binary_frames", True)), flatten=flatten
    )
    common = {
        "root": root,
        "data_type": "frame",
        "frames_number": frames_number,
        "split_by": str(cfg.get("split_by", "time")),
        "transform": transform,
    }
    train_set = DVS128Gesture(train=True, **common)
    test_set = DVS128Gesture(train=False, **common)
    seed = int(cfg.get("seed", 0))
    train_set = _subset(train_set, cfg.get("train_subset"), seed)
    test_set = _subset(test_set, cfg.get("test_subset"), seed + 1)
    # Flattened frames feed MLP models: each timestep is a C*H*W feature vector.
    input_channels = 2 * img_size * img_size if flatten else 2
    return _bundle(train_set, test_set, input_channels=input_channels, cfg=cfg, num_classes=11)


def _make_dvs_lip(cfg: dict[str, Any]) -> LoaderBundle:
    """DVS-Lip (100 words, official split) from scripts/prepare_dvslip.py frames."""
    timesteps = int(cfg.get("frames_number", cfg.get("timesteps", 30)))
    root = Path(cfg.get("root", "data/DVS-Lip_frames")) / f"T{timesteps}"
    if not (root / ".complete").exists():
        raise FileNotFoundError(f"DVS-Lip frames not ready at {root}; run scripts/prepare_dvslip.py")
    pool = int(cfg.get("pool", 1))  # k x k max-pool of the 48x48 frames (1 = off)
    img_size = int(cfg.get("img_size", 48)) // pool
    flatten = bool(cfg.get("flatten", False))
    frame_tf = DVSFrameTransform(
        img_size=img_size, binary=bool(cfg.get("binary_frames", True)), flatten=flatten
    )
    aug_cfg = dict(cfg.get("augment") or {})
    augment = EventFrameAugment(shift=int(aug_cfg.get("shift", 0)), hflip=bool(aug_cfg.get("hflip", False)))

    def make(split: str, aug: bool) -> Dataset:
        steps = ([augment] if aug and augment.active else []) + ([MaxPoolFrames(pool)] if pool > 1 else [])
        return NpyFrameDataset(
            root / f"{split}_x.npy", root / f"{split}_y.npy", ComposeFrames(steps + [frame_tf])
        )

    seed = int(cfg.get("seed", 0))
    train_aug = _subset(make("train", aug=True), cfg.get("train_subset"), seed)
    train_plain = _subset(make("train", aug=False), cfg.get("train_subset"), seed)
    test_set = _subset(make("test", aug=False), cfg.get("test_subset"), seed + 1)
    # Split train/val here (same indices _bundle's random_split would draw) so
    # augmentation reaches the training clips only, never validation.
    val_set = None
    validation_split = float(cfg.get("validation_split", 0.0))
    train_set = train_aug
    if validation_split > 0.0:
        n = len(train_plain)
        val_size = int(validation_split * n)
        gen = torch.Generator().manual_seed(seed)
        train_idx, val_idx = random_split(range(n), [n - val_size, val_size], generator=gen)
        train_set = Subset(train_aug, list(train_idx))
        val_set = Subset(train_plain, list(val_idx))
    input_channels = 2 * img_size * img_size if flatten else 2
    return _bundle(
        train_set, test_set, input_channels=input_channels,
        cfg={**cfg, "validation_split": 0.0}, num_classes=100, val_set=val_set,
    )


def _bundle(
    train_set: Dataset,
    test_set: Dataset,
    input_channels: int,
    cfg: dict[str, Any],
    num_classes: int = 10,
    val_set: Dataset | None = None,
) -> LoaderBundle:
    loader_cfg = cfg.get("loader", {})
    validation_split = float(cfg.get("validation_split", 0.0))
    if validation_split > 0.0:
        if val_set is not None:
            raise ValueError("Use either an explicit validation set or validation_split, not both")
        val_size = int(validation_split * len(train_set))
        if val_size <= 0 or val_size >= len(train_set):
            raise ValueError(f"Invalid validation_split={validation_split} for dataset length {len(train_set)}")
        train_size = len(train_set) - val_size
        gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
        train_set, val_set = random_split(train_set, [train_size, val_size], generator=gen)
    batch_size = int(loader_cfg.get("batch_size", cfg.get("batch_size", 64)))
    num_workers = int(loader_cfg.get("num_workers", cfg.get("num_workers", 4)))
    pin_memory = bool(loader_cfg.get("pin_memory", True))
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=bool(loader_cfg.get("drop_last", False)),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=int(loader_cfg.get("eval_batch_size", batch_size)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(
            val_set,
            batch_size=int(loader_cfg.get("eval_batch_size", batch_size)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader.is_validation_loader = True
    return LoaderBundle(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        input_channels=input_channels,
        num_classes=num_classes,
    )


def make_loaders(cfg: dict[str, Any]) -> LoaderBundle:
    dataset_cfg = dict(cfg.get("dataset", {}))
    dataset_cfg.setdefault("seed", cfg.get("seed", 0))
    name = str(dataset_cfg.get("name", "cifar10")).lower()
    np.random.seed(int(dataset_cfg.get("seed", cfg.get("seed", 0))))
    if name in {"cifar10", "cifar-10"}:
        return _make_cifar10(dataset_cfg)
    if name in {"cifar10_dvs", "cifar10-dvs", "cifar10dvs"}:
        return _make_cifar10_dvs(dataset_cfg)
    if name == "shd":
        return _make_shd(dataset_cfg)
    if name in {"temporal_npz", "npz_temporal", "temporal-npz"}:
        return _make_temporal_npz(dataset_cfg)
    if name in {"rot_task", "rot_tasks", "rotation_task"}:
        return _make_rot_task(dataset_cfg)
    if name in {"ssc", "spiking_speech_commands", "spiking-speech-commands"}:
        return _make_ssc(dataset_cfg)
    if name in {"dvs_gesture", "dvs-gesture", "dvsgesture", "dvs128_gesture"}:
        return _make_dvs_gesture(dataset_cfg)
    if name in {"dvs_lip", "dvslip", "dvs-lip"}:
        return _make_dvs_lip(dataset_cfg)
    raise ValueError(f"Unsupported dataset: {name}")
