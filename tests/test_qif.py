from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from src.models import MLPSpikeNet, RSNNSpikeNet, VGGSpikeNet, build_model
from src.neurons import QuadraticIntegrateFireSpike, RecurrentSpikeCell, build_neuron


def _qif_config() -> dict:
    return {
        "type": "qif",
        "threshold": 1.0,
        "reset": "hard",
        "qif_rest": 0.0,
        "qif_critical": 1.0,
        "qif_tau": 1.0,
        "qif_dt": 1.0,
        "qif_input_scale": 1.0,
        "qif_reset_voltage": 0.0,
    }


def test_qif_dynamics_hard_reset_and_gradient() -> None:
    neuron = build_neuron(_qif_config())
    assert isinstance(neuron, QuadraticIntegrateFireSpike)
    neuron.record_voltage = True
    inputs = torch.tensor([[[0.5]], [[0.8]], [[0.0]]], requires_grad=True)

    spikes = neuron(inputs)

    assert torch.equal(spikes.detach(), torch.tensor([[[0.0]], [[1.0]], [[0.0]]]))
    assert torch.allclose(neuron.voltage_trace[:, 0, 0], torch.tensor([0.5, 1.05, 0.0]))
    assert torch.allclose(neuron.state_pre_real_trace[:, 0, 0], torch.tensor([0.0, 0.5, 0.0]))
    spikes.sum().backward()
    assert torch.isfinite(inputs.grad).all()


def test_recurrent_qif_uses_previous_spike() -> None:
    cfg = _qif_config()
    model = build_model(
        {
            "architecture": "rsnn",
            "timesteps": 3,
            "input_features": 1,
            "hidden_layers": [1],
            "use_batchnorm": False,
            "bias": False,
            "recurrent_bias": False,
            "neuron": cfg,
        },
        input_channels=1,
        num_classes=2,
    )
    assert isinstance(model, RSNNSpikeNet)
    layer = model.layers[0]
    nn.init.ones_(layer.linear.weight)
    nn.init.ones_(layer.recurrent.weight)

    spikes = layer(torch.tensor([[[1.1]], [[0.0]], [[0.0]]]))

    assert torch.equal(spikes.detach(), torch.ones_like(spikes))
    assert isinstance(layer.neuron, RecurrentSpikeCell)


@pytest.mark.parametrize(
    ("filename", "model_type"),
    [
        ("cifar10_qif.yaml", VGGSpikeNet),
        ("cifar10dvs_qif.yaml", VGGSpikeNet),
        ("shd_qif_mlp.yaml", MLPSpikeNet),
        ("shd_qif_rsnn.yaml", RSNNSpikeNet),
    ],
)
def test_qif_configs_build(filename: str, model_type: type[nn.Module]) -> None:
    config_path = Path(__file__).parents[1] / "config" / filename
    config = yaml.safe_load(config_path.read_text())
    dataset = config["dataset"]
    input_channels = 2 if dataset["name"] == "cifar10_dvs" else int(dataset.get("input_features", 3))
    num_classes = 20 if dataset["name"] == "shd" else 10

    model = build_model(config["model"], input_channels=input_channels, num_classes=num_classes)

    assert isinstance(model, model_type)
    assert config["model"]["neuron"]["type"] == "qif"
