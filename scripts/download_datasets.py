from __future__ import annotations

import argparse
import contextlib
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

if "bool" not in np.__dict__:
    np.bool = np.bool_


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_cifar10(root: Path) -> None:
    CIFAR10(root=str(root), train=True, download=True)
    CIFAR10(root=str(root), train=False, download=True)


def _count_files(root: Path, suffix: str) -> int:
    if not root.exists():
        return 0
    return sum(1 for _ in root.rglob(f"*{suffix}"))


def _remove_if_incomplete(path: Path, expected_count: int, suffix: str) -> None:
    if not path.exists():
        return
    actual_count = _count_files(path, suffix)
    if actual_count >= expected_count:
        return
    print(
        f"removing incomplete CIFAR10-DVS cache [{path}] "
        f"({actual_count}/{expected_count} {suffix} files)"
    )
    shutil.rmtree(path)


def repair_cifar10_dvs_cache(root: Path, frames_number: int, split_by: str) -> None:
    """Remove partial SpikingJelly caches so dataset init can rebuild them."""

    extract_root = root / "extract"
    events_np_root = root / "events_np"
    frames_root = root / f"frames_number_{frames_number}_split_by_{split_by}"

    expected_aedat = _count_files(extract_root, ".aedat")
    if extract_root.exists() and expected_aedat == 0:
        print(f"removing incomplete CIFAR10-DVS extract directory [{extract_root}]")
        shutil.rmtree(extract_root)
        expected_aedat = 0

    if expected_aedat > 0:
        _remove_if_incomplete(events_np_root, expected_aedat, ".npz")
        _remove_if_incomplete(frames_root, expected_aedat, ".npz")
    elif events_np_root.exists() and _count_files(events_np_root, ".npz") == 0:
        print(f"removing empty CIFAR10-DVS events cache [{events_np_root}]")
        shutil.rmtree(events_np_root)
    elif frames_root.exists() and _count_files(frames_root, ".npz") == 0:
        print(f"removing empty CIFAR10-DVS frames cache [{frames_root}]")
        shutil.rmtree(frames_root)


def download_cifar10_dvs(root: Path, frames_number: int = 10, split_by: str = "time", verbose: bool = False) -> None:
    from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

    download_root = root / "download"
    download_root.mkdir(parents=True, exist_ok=True)
    for filename, url, expected_md5 in CIFAR10DVS.resource_url_md5():
        path = download_root / filename
        if path.exists() and _md5(path) == expected_md5:
            print(f"{filename}: already downloaded")
            continue
        print(f"downloading {filename} from {url}")
        urllib.request.urlretrieve(url, path)
        actual = _md5(path)
        if actual != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {path}: expected {expected_md5}, got {actual}")

    repair_cifar10_dvs_cache(root, frames_number=frames_number, split_by=split_by)
    print("initializing SpikingJelly CIFAR10-DVS cache")
    expected = _count_files(root / "extract", ".aedat")
    log_path = root / "preprocess.log"
    try:
        if verbose:
            CIFAR10DVS(root=str(root), data_type="frame", frames_number=frames_number, split_by=split_by)
        else:
            with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
                CIFAR10DVS(root=str(root), data_type="frame", frames_number=frames_number, split_by=split_by)
            print(f"SpikingJelly preprocessing log: {log_path}")
    except FileNotFoundError as exc:
        events = _count_files(root / "events_np", ".npz")
        frames = _count_files(root / f"frames_number_{frames_number}_split_by_{split_by}", ".npz")
        raise FileNotFoundError(
            "CIFAR10-DVS preprocessing did not produce valid .npz files. "
            f"Expected about {expected}, found events_np={events}, frames={frames}. "
            f"See {log_path} for conversion output."
        ) from exc

    frames = _count_files(root / f"frames_number_{frames_number}_split_by_{split_by}", ".npz")
    if expected > 0 and frames < expected:
        raise RuntimeError(
            f"CIFAR10-DVS frame cache is incomplete: {frames}/{expected} .npz files. "
            f"Delete the partial cache or rerun this script; log: {log_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CIFAR-10 and CIFAR10-DVS datasets.")
    parser.add_argument("--dataset", choices=["cifar10", "cifar10_dvs", "all"], default="all")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--frames-number", type=int, default=10)
    parser.add_argument("--split-by", default="time")
    parser.add_argument("--verbose", action="store_true", help="Print SpikingJelly per-file preprocessing logs.")
    args = parser.parse_args()
    root = Path(args.data_root)
    if args.dataset in {"cifar10", "all"}:
        download_cifar10(root / "CIFAR10")
    if args.dataset in {"cifar10_dvs", "all"}:
        download_cifar10_dvs(
            root / "CIFAR10DVS",
            frames_number=args.frames_number,
            split_by=args.split_by,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
