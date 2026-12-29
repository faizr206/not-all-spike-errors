import csv
import gzip
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import build_model
from src.neurons import (
    BalancedResonateFireSpike,
    LIFSpike,
    NeuronConfig,
    QuadraticIntegrateFireSpike,
    RecurrentSpikeCell,
    ResonateFireSpike,
)
from src.retiming_activity import RetimingActivityConfig, RetimingActivityRecorder
from src.retiming_attack import evaluate_spike_retiming_attack


@pytest.mark.parametrize(
    ("module", "has_phase", "has_adaptation"),
    [
        (LIFSpike(NeuronConfig(kind="lif", leak=0.5)), False, False),
        (QuadraticIntegrateFireSpike(NeuronConfig(kind="qif")), False, False),
        (ResonateFireSpike(NeuronConfig(kind="rf", rf_decay=0.9, rf_frequency=0.25)), True, False),
        (BalancedResonateFireSpike(NeuronConfig(kind="brf", brf_train_omega=False, brf_train_b_offset=False)), True, True),
    ],
)
def test_feedforward_neurons_record_pre_and_post_state(module, has_phase, has_adaptation) -> None:
    module.record_voltage = True
    x = torch.tensor([[[0.5, 0.0]], [[0.0, 0.25]], [[0.1, 0.0]]])

    module(x)

    assert module.state_pre_real_trace.shape == x.shape
    assert module.state_post_real_trace.shape == x.shape
    assert torch.equal(module.voltage_trace, module.state_post_real_trace)
    assert torch.count_nonzero(module.state_pre_real_trace[0]) == 0
    assert (module.state_pre_imag_trace is not None) is has_phase
    assert (module.state_post_imag_trace is not None) is has_phase
    assert (module.adaptation_trace is not None) is has_adaptation


@pytest.mark.parametrize("kind", ["lif", "qif", "rf", "brf"])
def test_recurrent_neurons_record_every_kind(kind: str) -> None:
    cfg = NeuronConfig(kind=kind, brf_train_omega=False, brf_train_b_offset=False)
    module = RecurrentSpikeCell(cfg, parameter_shape=2)
    recurrent = nn.Linear(2, 2, bias=False)
    nn.init.zeros_(recurrent.weight)
    module.record_voltage = True

    module(torch.ones(3, 1, 2) * 0.2, recurrent)

    assert module.state_pre_real_trace.shape == (3, 1, 2)
    assert module.state_post_real_trace.shape == (3, 1, 2)
    if kind in {"lif", "qif"}:
        assert module.state_pre_imag_trace is None
    else:
        assert module.state_pre_imag_trace.shape == (3, 1, 2)


def _activity_model(kind: str) -> nn.Module:
    return build_model(
        {
            "architecture": "mlp",
            "timesteps": 4,
            "input_features": 3,
            "hidden_layers": [4],
            "use_batchnorm": False,
            "bias": False,
            "neuron": {
                "type": kind,
                "threshold": 10.0,
                "rf_frequency": 0.25,
                "brf_train_omega": False,
                "brf_train_b_offset": False,
            },
        },
        input_channels=3,
        num_classes=2,
    )


@pytest.mark.parametrize(
    ("kind", "metric"),
    [("lif", "threshold_margin"), ("qif", "threshold_margin"), ("rf", "phase"), ("brf", "phase")],
)
def test_activity_recorder_writes_data_and_plots(tmp_path, kind: str, metric: str) -> None:
    model = _activity_model(kind)
    config = RetimingActivityConfig(
        output_dir=tmp_path,
        successful_samples=1,
        neurons=2,
        phase_bins=6,
        bootstrap_samples=10,
    )
    recorder = RetimingActivityRecorder(model, config, {"neuron_type": kind})
    clean = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    adversarial = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    displacement = torch.zeros(4, 1, 3, dtype=torch.int16)
    displacement[0, 0, 0] = 1

    recorder.record(1, clean, adversarial, displacement, label=0, clean_pred=0, adv_pred=1, success=True)
    recorder.finalize(1)

    assert recorder.is_complete(1)
    metadata = (tmp_path / "metadata.json").read_text()
    assert '"complete": true' in metadata
    with (tmp_path / "arrival_histograms.csv").open(newline="") as handle:
        histogram_rows = list(csv.DictReader(handle))
    assert histogram_rows
    assert {row["metric"] for row in histogram_rows} == {metric}
    with gzip.open(tmp_path / "successful_traces.csv.gz", "rt", newline="") as handle:
        trace_rows = list(csv.DictReader(handle))
    assert trace_rows
    if kind in {"lif", "qif"}:
        assert all(row["adv_pre_phase"] == "" for row in trace_rows)
    else:
        phases = [float(row["adv_pre_phase"]) for row in trace_rows]
        assert all(-math.pi <= phase <= math.pi for phase in phases)
    assert (tmp_path / f"success_by_{metric}_hidden0.png").exists()
    assert (tmp_path / "successful_sample001_hidden0.png").exists()


def test_attack_evaluation_integrates_activity_and_resume(tmp_path) -> None:
    model = _activity_model("lif")
    nn.init.zeros_(model.head.weight)
    nn.init.zeros_(model.head.bias)
    inputs = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    loader = DataLoader(TensorDataset(inputs, torch.tensor([0])), batch_size=1)
    activity_root = tmp_path / "activity"
    activity = RetimingActivityConfig(
        output_dir=activity_root,
        successful_samples=1,
        neurons=1,
        phase_bins=6,
        bootstrap_samples=5,
    )

    first = evaluate_spike_retiming_attack(
        model,
        loader,
        torch.device("cpu"),
        tmp_path,
        budget_type="binf",
        budget_value=1,
        steps=1,
        max_attacked=1,
        resume=False,
        activity_config=activity,
    )
    second = evaluate_spike_retiming_attack(
        model,
        loader,
        torch.device("cpu"),
        tmp_path,
        budget_type="binf",
        budget_value=1,
        steps=1,
        max_attacked=1,
        resume=True,
        activity_config=activity,
    )

    assert first == second
    activity_dirs = list(activity_root.iterdir())
    assert len(activity_dirs) == 1
    assert '"complete": true' in (activity_dirs[0] / "metadata.json").read_text()
