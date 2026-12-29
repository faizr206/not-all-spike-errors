import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def _load():
    name = "analyze_insertion_mechanism"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


aim = _load()


def _spikes(t=20, b=4, u=30, p=0.15, silent=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(t, b, u, generator=g) < p).float()
    y[:, :, :silent] = 0.0  # first `silent` neurons never fire
    return y


def test_active_uniform_budget_and_support():
    torch.manual_seed(1)
    y = _spikes()
    out = aim.restricted_insertion(0.5, "active")(y)
    inserted = (out != 0) & (y == 0)
    assert not ((out == 0) & (y != 0)).any()            # nothing deleted
    assert not inserted[:, :, :10].any()                # silent neurons untouched
    k = aim.aea.budget_k((y != 0).sum(dim=(0, 2)), 0.5)
    assert torch.equal(inserted.sum(dim=(0, 2)), k)     # exact budget per sample


def test_silent_only_support_and_cap():
    torch.manual_seed(2)
    y = _spikes()
    out = aim.restricted_insertion(0.5, "silent")(y)
    inserted = (out != 0) & (y == 0)
    active = y.sum(dim=0) > 0
    assert not (inserted & active.unsqueeze(0)).any()   # active neurons untouched
    k = aim.aea.budget_k((y != 0).sum(dim=(0, 2)), 0.5)
    room = (~active).sum(dim=1) * y.shape[0]
    assert torch.equal(inserted.sum(dim=(0, 2)), torch.minimum(k, room))


def test_stage_geometry_deletion_is_along_code():
    torch.manual_seed(3)
    y = _spikes(t=200, b=8, u=40, p=0.3)
    # make rates heterogeneous so the centered code is well defined
    y[:, :, 30:] = (torch.rand(200, 8, 10) < 0.8).float()
    acc = aim.Acc()
    aim.stage_geometry(acc, "", y, aim.OPS["deletion"](0.5)(y), 0.5)
    assert abs(acc.mean("code_slope") + 0.5) < 0.1      # centered change ~ -p * centered code
    assert acc.mean("code_corr") > 0.8 or acc.mean("code_corr") < -0.8
    assert acc.mean("ins_share_silent") != acc.mean("ins_share_silent")  # nan: nothing inserted
    acc2 = aim.Acc()
    aim.stage_geometry(acc2, "", y, aim.OPS["insertion"](0.5)(y), 0.5)
    assert acc2.mean("floor_ratio") > 0.9               # uniform insertion adds ~ p * mean rate
    assert acc2.mean("ins_share_silent") > 0.2          # silent neurons get a large share


class _Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.linear = nn.Linear(i, o, bias=False)
        self.bn = nn.Identity()
        self.neuron = _Thresh()

    def forward(self, x):
        t, b = x.shape[:2]
        return self.neuron(self.linear(x.flatten(0, 1)).reshape(t, b, -1))


class _Thresh(nn.Module):
    def forward(self, x):  # memoryless threshold: deterministic, enough for the split test
        return (x > 0.2).float()


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(12, 16), _Block(16, 16), _Block(16, 8)])
        self.head = nn.Linear(8, 3)

    def _as_time_major(self, x):
        return x


def test_drive_split_both_reproduces_ordinary_edit():
    torch.manual_seed(4)
    model = _Toy().eval()
    x = (torch.rand(15, 5, 12) < 0.4).float()
    assert aim.drive_split_supported(model)
    out = aim.forward_drive_split(model, x, aim.OPS["insertion"](0.5))
    assert out["max_dev_both"] < 1e-5
    assert torch.all(out["floor_energy_share"] >= 0) and torch.all(out["floor_energy_share"] <= 1)
