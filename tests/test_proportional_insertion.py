import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


api = _load("analyze_proportional_insertion")


def _spikes(t=60, b=4, u=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    rates = torch.linspace(0.02, 0.6, u)
    y = (torch.rand(t, b, u, generator=g) < rates).float()
    y[:, :, :4] = 0.0      # silent neurons
    return y


def _inserted(y, out):
    assert not ((out == 0) & (y != 0)).any()    # nothing deleted
    return (out != 0) & (y == 0)


def test_capfix_budget_and_better_allocation():
    torch.manual_seed(0)
    y = _spikes(t=200)
    k = api.aea.budget_k((y != 0).sum(dim=(0, 2)), 0.5)
    ins_cf = _inserted(y, api.OPS["ins_prop_capfix"](0.5)(y))
    assert torch.equal(ins_cf.sum(dim=(0, 2)), k)
    assert not ins_cf[:, :, :4].any()           # silent neurons untouched
    ins_pp = _inserted(y, api.OPS["ins_proportional"](0.5)(y))
    n = (y != 0).sum(dim=0).float()
    busy = n > n.median()
    # capfix gives busy neurons a larger share than the existing op
    share = lambda ins: float(ins.sum(0).float()[busy].sum() / ins.sum())  # noqa: E731
    assert share(ins_cf) > share(ins_pp)


def test_exact_per_neuron_counts():
    torch.manual_seed(1)
    y = _spikes()
    ins = _inserted(y, api.OPS["ins_prop_exact"](0.5)(y))
    n = (y != 0).sum(dim=0)
    want = torch.minimum(api.aea.budget_k(n, 0.5), y.shape[0] - n)
    assert torch.equal(ins.sum(dim=0), want)


def test_anchored_only_near_existing_spikes():
    torch.manual_seed(2)
    y = _spikes()
    d = 2
    ins = _inserted(y, api.OPS["ins_anchored_d2"](0.5)(y))
    s = (y != 0).float().permute(1, 2, 0).reshape(-1, 1, y.shape[0])
    near = torch.nn.functional.conv1d(s, torch.ones(1, 1, 2 * d + 1), padding=d) > 0
    near = near.reshape(y.shape[1], y.shape[2], y.shape[0]).permute(2, 0, 1)
    assert ins.any()
    assert not (ins & ~near).any()


def test_gain_ops_scale_exactly():
    y = _spikes()
    assert torch.allclose(api.OPS["gain_up"](0.3)(y), 1.3 * y)
    assert torch.allclose(api.OPS["gain_down"](0.3)(y), 0.7 * y)


def test_current_split_all_reproduces_edit():
    spec = importlib.util.spec_from_file_location("test_insertion_mechanism",
                                                  ROOT / "tests" / "test_insertion_mechanism.py")
    tim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tim)
    torch.manual_seed(4)
    model = tim._Toy().eval()
    x = (torch.rand(15, 5, 12) < 0.4).float()
    for op in api.SPLIT_OPS:
        out = api.current_split(model, x, api.OPS[op](0.5), 0.5, api.SIGN[op])
        assert out["max_dev_all"] < 1e-5, op
        e = out["energy_gain"] + out["energy_alloc"] + out["energy_timing"]
        assert abs(e - 1.0) < 1e-6
