#!/usr/bin/env python
"""Convert the raw downloads in data/temporal_datasets into
dense [N, T, F] classification arrays stored as .npz, ready for the LIF-MLP
pipeline (dataset.name: temporal_npz).

Datasets
--------
har    UCI HAR: 9 inertial channels x 128 timesteps, 6 activities, official
       train/test split.  Channels are min-max scaled to [0, 1] using train
       statistics.
mitbih MIT-BIH Arrhythmia (raw WFDB): beats are extracted around each R-peak
       annotation, mapped to the 5 AAMI super-classes (N, S, V, F, Q), z-score
       normalised per beat, and split 80/20 with per-class stratification.
       Paced records (102, 104, 107, 217) are excluded and beats are mapped to
       the four AAMI classes N/S/V/F (Q "unknown" beats are discarded),
       following the standard inter-patient (DS1/DS2) protocol.

Outputs -> <root>/processed/
  har_train.npz / har_test.npz        arrays: x [N, T, F] float32, y [N] int64
  mitbih_train.npz / mitbih_test.npz  plus per-dataset summary json files.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

RAW_ROOT = Path("data/temporal_datasets")
OUT_ROOT = RAW_ROOT / "processed"

HAR_CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)
HAR_ACTIVITIES = {
    1: "walking", 2: "walking_upstairs", 3: "walking_downstairs",
    4: "sitting", 5: "standing", 6: "laying",
}

# Records that contain permanent pacemaker stimulation; excluded per AAMI.
PACED_RECORDS = {"102", "104", "107", "217"}
# de Chazal/AAMI beat-symbol mapping.  Q ("unknown": '/', 'f', 'Q') beats are
# discarded: with the paced records removed they are vanishingly rare (~8
# beats), and the standard inter-patient protocol classifies N/S/V/F only.
SYMBOL_TO_CLASS = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
}
CLASS_NAMES = ("N", "S", "V", "F")
MITBIH_WINDOW_PRE = 90   # samples before the R peak
MITBIH_WINDOW_POST = 97  # samples from the R peak (exclusive stop -> 187 total)


def _print_counter(label: str, counts: Counter | dict) -> str:
    return label + " " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))


def prepare_har() -> None:
    import pandas as pd

    har_dir = RAW_ROOT / "UCI HAR Dataset"
    if not har_dir.exists():
        with zipfile.ZipFile(RAW_ROOT / "UCI HAR Dataset.zip") as zf:
            zf.extractall(RAW_ROOT)
        har_dir = RAW_ROOT / "UCI HAR Dataset"

    def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
        channels = []
        for channel in HAR_CHANNELS:
            path = har_dir / split / "Inertial Signals" / f"{channel}_{split}.txt"
            values = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=np.float32)
            if values.shape[1] != 128:
                raise ValueError(f"Unexpected {channel}_{split} width {values.shape[1]}")
            channels.append(values)
        # [N, C, T] -> [N, T, C]
        x = np.stack(channels, axis=1).transpose(0, 2, 1)
        y = (
            pd.read_csv(har_dir / split / f"y_{split}.txt", sep=r"\s+", header=None)
            .to_numpy(dtype=np.int64).ravel() - 1
        )
        return x, y

    x_train, y_train = load_split("train")
    x_test, y_test = load_split("test")

    # Standardize each channel with train statistics, so the input is zero-mean
    # with unit variance.  Scale matters for LIF inputs: with leak 0.9 the
    # membrane integrates current into v_std = std(I)/sqrt(1-leak^2) ~ 2.3x the
    # per-step input std.  Min-max signals leave the membrane either saturated
    # (DC offset) or silent (tiny fluctuations); unit variance puts the first
    # layer in the same fluctuation-driven firing regime as the binary SHD
    # inputs (input current std ~0.6, membrane std ~1.3, threshold 1.0).
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(x_train.std(axis=(0, 1), keepdims=True), 1e-8)
    x_train = np.clip((x_train - mean) / std, -5.0, 5.0)
    x_test = np.clip((x_test - mean) / std, -5.0, 5.0)

    _save("har", x_train, y_train, x_test, y_test, extra={
        "timesteps": int(x_train.shape[1]),
        "input_features": int(x_train.shape[2]),
        "num_classes": len(HAR_ACTIVITIES),
        "class_names": list(HAR_ACTIVITIES.values()),
        "normalization": "per-channel (x - train_mean) / train_std, clipped to [-5, 5]",
    })


def prepare_mitbih(seed: int) -> None:
    import wfdb

    beats: dict[str, list[np.ndarray]] = {"train": [], "test": []}
    labels: dict[str, list[int]] = {"train": [], "test": []}
    record_sources: dict[str, str] = {}
    symbol_counts: Counter[str] = Counter()

    # de Chazal inter-patient split (DS1 train / DS2 test).  Together with the
    # four paced records the two sets cover all 48 recordings exactly once.
    ds1 = {"101", "106", "108", "109", "112", "115", "118", "119", "201",
           "203", "205", "207", "208", "209", "215", "220", "223", "230"}
    ds2 = {"100", "103", "105", "111", "113", "114", "116", "117", "121",
           "122", "123", "124", "200", "202", "210", "212", "213", "214",
           "219", "221", "222", "228", "231", "232", "233", "234"}

    for record_path in sorted(RAW_ROOT.glob("mitbih/*.hea")):
        record_name = record_path.stem
        if record_name in PACED_RECORDS or not record_name.isdigit():
            continue
        split = "train" if record_name in ds1 else "test" if record_name in ds2 else None
        if split is None:
            raise ValueError(f"Record {record_name} is not in DS1/DS2; extend the split lists")
        record = wfdb.rdrecord(str(record_path.parent / record_name))
        mlii = 0
        if record.sig_name is not None:
            for idx, name in enumerate(record.sig_name):
                if name.upper().startswith("MLII"):
                    mlii = idx
                    break
        signal = record.p_signal[:, mlii].astype(np.float32)
        annotation = wfdb.rdann(str(record_path.parent / record_name), "atr")
        n_total = len(signal)
        taken = 0
        for sample, symbol in zip(annotation.sample, annotation.symbol):
            class_id = SYMBOL_TO_CLASS.get(symbol)
            if class_id is None:
                continue
            start = int(sample) - MITBIH_WINDOW_PRE
            stop = int(sample) + MITBIH_WINDOW_POST
            if start < 0 or stop > n_total:
                continue
            window = signal[start:stop]
            std = float(window.std())
            if std < 1e-6:
                continue
            beats[split].append((window - window.mean()) / std)
            labels[split].append(class_id)
            symbol_counts[symbol] += 1
            taken += 1
        record_sources[record_name] = f"{split}:{taken}"

    rng = np.random.default_rng(seed)
    x_splits, y_splits = {}, {}
    for split in ("train", "test"):
        y = np.asarray(labels[split], dtype=np.int64)
        order = rng.permutation(len(y))
        x_splits[split] = np.stack([beats[split][i] for i in order]).astype(np.float32)
        x_splits[split] = x_splits[split][:, :, None]  # [N, T, 1]
        y_splits[split] = y[order]

    if x_splits["train"].shape[1] != MITBIH_WINDOW_PRE + MITBIH_WINDOW_POST:
        raise AssertionError("Unexpected beat window length")

    _save("mitbih", x_splits["train"], y_splits["train"], x_splits["test"], y_splits["test"], extra={
        "timesteps": int(x_splits["train"].shape[1]),
        "input_features": 1,
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "lead": "MLII",
        "window": f"{MITBIH_WINDOW_PRE} pre + {MITBIH_WINDOW_POST} post R-peak samples @360Hz",
        "normalization": "per-beat z-score",
        "paced_records_excluded": sorted(PACED_RECORDS),
        "records": record_sources,
        "symbol_counts": dict(symbol_counts),
    })


# UCI Condition Monitoring of Hydraulic Systems.  2205 cycles; 17 sensor
# channels acquired at 1 Hz (CE, CP, SE, TS1-4, VS1; 60 samples/cycle), 10 Hz
# (FS1, FS2; 600 samples/cycle) and 100 Hz (PS1-6, EPS1; 6000 samples/cycle).
# All channels are resampled onto a common 5 Hz grid (T=300).  Five condition
# targets live in profile.txt and become five separate classification datasets
# that share the same train/test split of cycles.
HYDRAULIC_CHANNELS_1HZ = ("CE", "CP", "SE", "TS1", "TS2", "TS3", "TS4", "VS1")
HYDRAULIC_CHANNELS_10HZ = ("FS1", "FS2")
HYDRAULIC_CHANNELS_100HZ = ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1")
HYDRAULIC_T = 300
HYDRAULIC_TARGETS = (
    ("cooler", "cooler condition (%)"),
    ("valve", "valve condition (%)"),
    ("leak", "internal pump leakage"),
    ("accum", "hydraulic accumulator (bar)"),
    ("stable", "stable flag"),
)


def _load_hydraulic_cycles() -> tuple[np.ndarray, np.ndarray]:
    """Return x [N, T=300, F=17] (unnormalised) and profile [N, 5]."""
    import pandas as pd

    root = RAW_ROOT / "hydraulic_data"
    profile = np.loadtxt(root / "profile.txt", dtype=np.float32)
    n = profile.shape[0]

    channels: list[np.ndarray] = []
    for channel in HYDRAULIC_CHANNELS_1HZ:
        values = pd.read_csv(root / f"{channel}.txt", sep=r"\s+", header=None).to_numpy(dtype=np.float32)
        assert values.shape == (n, 60), f"unexpected {channel} shape {values.shape}"
        channels.append(np.repeat(values, 5, axis=1))
    for channel in HYDRAULIC_CHANNELS_10HZ:
        values = pd.read_csv(root / f"{channel}.txt", sep=r"\s+", header=None).to_numpy(dtype=np.float32)
        assert values.shape == (n, 600), f"unexpected {channel} shape {values.shape}"
        channels.append(values.reshape(n, HYDRAULIC_T, 2).mean(axis=2))
    for channel in HYDRAULIC_CHANNELS_100HZ:
        values = pd.read_csv(root / f"{channel}.txt", sep=r"\s+", header=None).to_numpy(dtype=np.float32)
        assert values.shape == (n, 6000), f"unexpected {channel} shape {values.shape}"
        channels.append(values.reshape(n, HYDRAULIC_T, 20).mean(axis=2))
    x = np.stack(channels, axis=2)  # [N, T, F]
    assert x.shape == (n, HYDRAULIC_T, 17)
    return x, profile


def prepare_hydraulic(seed: int) -> None:
    x, profile = _load_hydraulic_cycles()
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(round(0.8 * n))
    train_idx, test_idx = order[:n_train], order[n_train:]

    mean = x[train_idx].mean(axis=(0, 1), keepdims=True)
    std = np.maximum(x[train_idx].std(axis=(0, 1), keepdims=True), 1e-8)
    x = np.clip((x - mean) / std, -5.0, 5.0)
    x_train, x_test = x[train_idx], x[test_idx]

    for target_id, (name, description) in enumerate(HYDRAULIC_TARGETS):
        raw = profile[:, target_id]
        classes = sorted(np.unique(raw).tolist())
        remap = {value: idx for idx, value in enumerate(classes)}
        y = np.asarray([remap[value] for value in raw], dtype=np.int64)
        _save(f"hydraulic_{name}", x_train, y[train_idx], x_test, y[test_idx], extra={
            "timesteps": int(x.shape[1]),
            "input_features": int(x.shape[2]),
            "num_classes": len(classes),
            "class_names": [str(value) for value in classes],
            "target_column": target_id,
            "target_description": description,
            "split": f"random {n_train}/{n - n_train} cycle split, seed {seed} (shared across targets)",
            "resampling": "1 Hz repeated 5x, 10 Hz averaged by 2, 100 Hz averaged by 20 -> common 5 Hz grid (T=300)",
            "normalization": "per-channel (x - train_mean) / train_std, clipped to [-5, 5]",
            "channels": list(HYDRAULIC_CHANNELS_1HZ + HYDRAULIC_CHANNELS_10HZ + HYDRAULIC_CHANNELS_100HZ),
        })


# UCI Gas Sensor Array Drift.  13,910 measurements across 10 batches (36
# months); each measurement holds the resistive responses of 8 sensors sampled
# at 16 acquisition times (0-750 s, 50 s steps).  The 128 features are stored
# time-major (features 8t..8t+7 = the 8 sensors at time t), verified by the
# column-scale pattern, and reshape to [T=16, F=8].
GASDRIFT_CLASS_NAMES = ("ammonia", "acetaldehyde", "acetone", "ethylene", "ethanol", "toluene")


def prepare_gasdrift(seed: int) -> None:
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    batches: list[np.ndarray] = []
    for batch_id in range(1, 11):
        path = RAW_ROOT / "gas_drift" / "Dataset" / f"batch{batch_id}.dat"
        rows, batch_labels = [], []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                fields = line.split()
                batch_labels.append(int(fields[0]) - 1)  # gas ids 1..6 -> 0..5
                values = np.zeros(128, dtype=np.float32)
                for field in fields[1:]:
                    index, value = field.split(":", 1)
                    values[int(index) - 1] = float(value)
                rows.append(values)
        labels.append(np.asarray(batch_labels, dtype=np.int64))
        features.append(np.stack(rows))
        batches.append(np.full(len(rows), batch_id, dtype=np.int64))
    x = np.concatenate(features)[:, None, :].reshape(-1, 16, 8)  # [N, T, F] time-major
    y = np.concatenate(labels)
    batch = np.concatenate(batches)
    counts = {GASDRIFT_CLASS_NAMES[c]: int((y == c).sum()) for c in range(6)}
    print(f"[gasdrift] raw class counts: {counts}")

    # Stratified 80/20 split so every gas appears in both splits.
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    test_idx: list[np.ndarray] = []
    for cls in range(6):
        idx = np.flatnonzero(y == cls)
        perm = rng.permutation(idx)
        n_train = int(round(0.8 * len(idx)))
        train_idx.append(perm[:n_train])
        test_idx.append(perm[n_train:])
    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)

    mean = x[train_idx].mean(axis=(0, 1), keepdims=True)
    std = np.maximum(x[train_idx].std(axis=(0, 1), keepdims=True), 1e-8)
    x = np.clip((x - mean) / std, -5.0, 5.0)

    _save("gasdrift", x[train_idx], y[train_idx], x[test_idx], y[test_idx], extra={
        "timesteps": int(x.shape[1]),
        "input_features": int(x.shape[2]),
        "num_classes": 6,
        "class_names": list(GASDRIFT_CLASS_NAMES),
        "feature_layout": "time-major: features 8t..8t+7 = 8 sensors at acquisition time t (0-750 s, 50 s steps)",
        "batches": {str(b): int((batch == b).sum()) for b in np.unique(batch)},
        "raw_class_counts": counts,
        "split": f"stratified per-class 80/20, seed {seed} (drift batches pooled)",
        "normalization": "per-feature (x - train_mean) / train_std, clipped to [-5, 5]",
    })


def _save(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    extra: dict,
) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_path = OUT_ROOT / f"{name}_train.npz"
    test_path = OUT_ROOT / f"{name}_test.npz"
    np.savez_compressed(train_path, x=x_train, y=y_train)
    np.savez_compressed(test_path, x=x_test, y=y_test)

    def class_counts(y: np.ndarray) -> dict[int, int]:
        return {int(cls): int((y == cls).sum()) for cls in np.unique(y)}

    summary = {
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "train_class_counts": class_counts(y_train),
        "test_class_counts": class_counts(y_test),
        "train_file": train_path.name,
        "test_file": test_path.name,
        **extra,
    }
    (OUT_ROOT / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(_print_counter(f"[{name}] train:", summary["train_class_counts"]))
    print(_print_counter(f"[{name}] test: ", summary["test_class_counts"]))
    print(f"[{name}] wrote {train_path} {train_path.stat().st_size / 1e6:.1f}MB, "
          f"{test_path} {test_path.stat().st_size / 1e6:.1f}MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("har", "mitbih", "hydraulic", "gasdrift", "both", "all"),
        default="both",
    )
    parser.add_argument("--seed", type=int, default=42, help="split shuffling seed")
    args = parser.parse_args()
    if args.dataset in ("har", "both", "all"):
        prepare_har()
    if args.dataset in ("mitbih", "both", "all"):
        prepare_mitbih(args.seed)
    if args.dataset in ("hydraulic", "all"):
        prepare_hydraulic(args.seed)
    if args.dataset in ("gasdrift", "all"):
        prepare_gasdrift(args.seed)


if __name__ == "__main__":
    main()
