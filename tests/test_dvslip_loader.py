import numpy as np
import torch

from src.data import make_loaders


def _write_split(root, split, n, rng):
    x = rng.integers(0, 3, size=(n, 5, 2, 8, 8), dtype=np.uint8)
    y = np.arange(n, dtype=np.int64) % 100
    np.save(root / f"{split}_x.npy", x)
    np.save(root / f"{split}_y.npy", y)
    return x, y


def _cfg(tmp_path, flatten):
    return {
        "seed": 0,
        "dataset": {
            "name": "dvs_lip",
            "root": str(tmp_path),
            "timesteps": 5,
            "img_size": 8,
            "binary_frames": True,
            "flatten": flatten,
            "validation_split": 0.25,
            "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False},
        },
    }


def _setup(tmp_path):
    root = tmp_path / "T5"
    root.mkdir()
    rng = np.random.default_rng(0)
    _write_split(root, "train", 12, rng)
    x_test, y_test = _write_split(root, "test", 6, rng)
    (root / ".complete").touch()
    return x_test, y_test


def test_dvslip_loader_flat_frames_are_binary(tmp_path):
    x_test, y_test = _setup(tmp_path)
    bundle = make_loaders(_cfg(tmp_path, flatten=True))
    assert bundle.num_classes == 100
    assert bundle.input_channels == 2 * 8 * 8
    assert len(bundle.train.dataset) == 9 and len(bundle.val.dataset) == 3
    xb, yb = next(iter(bundle.test))
    assert xb.shape == (4, 5, 128) and xb.dtype == torch.float32
    assert set(torch.unique(xb).tolist()) <= {0.0, 1.0}
    expected = torch.from_numpy((x_test[:4] > 0).reshape(4, 5, -1).astype(np.float32))
    assert torch.equal(xb, expected)
    assert yb.tolist() == y_test[:4].tolist()


def test_dvslip_loader_unflattened_keeps_frame_shape(tmp_path):
    _setup(tmp_path)
    bundle = make_loaders(_cfg(tmp_path, flatten=False))
    assert bundle.input_channels == 2
    xb, _ = next(iter(bundle.train))
    assert xb.shape == (4, 5, 2, 8, 8)


def test_augment_moves_pixels_without_adding_events():
    from src.data import EventFrameAugment

    torch.manual_seed(0)
    x = torch.zeros(3, 2, 8, 8, dtype=torch.uint8)
    x[:, :, 3:5, 3:5] = 2  # block away from the border survives any shift <= 2
    aug = EventFrameAugment(shift=2, hflip=True)
    for _ in range(20):
        y = aug(x)
        assert y.shape == x.shape and y.dtype == x.dtype
        assert int(y.sum()) == int(x.sum())
        assert torch.equal(y[0], y[1]) and torch.equal(y[1], y[2])  # same move for every timestep


def test_augmentation_reaches_train_only_and_pool_shrinks_input(tmp_path):
    x_test, _ = _setup(tmp_path)
    cfg = _cfg(tmp_path, flatten=True)
    cfg["dataset"]["augment"] = {"shift": 2, "hflip": True}
    cfg["dataset"]["pool"] = 2
    bundle = make_loaders(cfg)
    assert bundle.input_channels == 2 * 4 * 4
    plain = _cfg(tmp_path, flatten=True)
    plain["dataset"]["pool"] = 2
    ref = make_loaders(plain)
    # validation and test are identical with and without augmentation
    assert bundle.val.dataset.indices == ref.val.dataset.indices
    for a, b in ((bundle.val, ref.val), (bundle.test, ref.test)):
        xa, ya = next(iter(a))
        xb, yb = next(iter(b))
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    xt, _ = next(iter(bundle.test))
    pooled = torch.nn.functional.max_pool2d(torch.from_numpy(x_test[:4].astype(np.float32)).flatten(0, 1), 2)
    assert torch.equal(xt, (pooled > 0).float().reshape(4, 5, -1))
