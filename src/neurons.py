from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from spikingjelly.activation_based import surrogate


QIF_KINDS = {
    "qif",
    "quadratic_if",
    "quadratic-integrate-fire",
    "quadratic_integrate_fire",
    "quadratic-integrate-and-fire",
    "quadratic_integrate_and_fire",
}


def _gaussian(x: torch.Tensor, mu: float = 0.0, sigma: float = 0.5) -> torch.Tensor:
    return torch.exp(-torch.square(x - mu) / (2.0 * sigma * sigma)) / (sigma * math.sqrt(2.0 * math.pi))


def _atan_surrogate_derivative(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return (alpha / 2.0) / (1.0 + torch.square(math.pi * alpha * x / 2.0))


def _double_gaussian_derivative(x: torch.Tensor) -> torch.Tensor:
    p = 0.15
    scale = 6.0
    width = 0.5
    gamma = 0.5
    return ((1.0 + p) * _gaussian(x, sigma=width) - 2.0 * p * _gaussian(x, sigma=scale * width)) * gamma


class _StepDoubleGaussianGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return (x > 0).to(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output * _double_gaussian_derivative(x)


class RateBPStateMixin:
    ratebp_enabled: bool
    ratebp_spike_mean: torch.Tensor | None
    ratebp_eligibility: torch.Tensor | None

    def _init_ratebp_state(self) -> None:
        self.ratebp_enabled = False
        self.ratebp_spike_mean = None
        self.ratebp_eligibility = None

    def set_ratebp(self, enabled: bool) -> None:
        self.ratebp_enabled = enabled

    def _store_ratebp_state(self, spikes: list[torch.Tensor], eligibility: list[torch.Tensor]) -> None:
        if not self.ratebp_enabled or not spikes:
            return
        self.ratebp_spike_mean = torch.stack(spikes, dim=0).mean(dim=0)
        if eligibility:
            self.ratebp_eligibility = torch.stack(eligibility, dim=0).mean(dim=0)
        else:
            self.ratebp_eligibility = torch.ones_like(self.ratebp_spike_mean)

    def rate_forward(self, x_rate: torch.Tensor) -> torch.Tensor:
        if self.ratebp_spike_mean is None or self.ratebp_eligibility is None:
            return x_rate
        eligibility = self.ratebp_eligibility.to(dtype=x_rate.dtype, device=x_rate.device)
        return x_rate * eligibility


@dataclass(frozen=True)
class NeuronConfig:
    kind: str = "lif"
    threshold: float = 1.0
    reset: str = "hard"
    leak: float = 1.0
    detach_reset: bool = False
    surrogate_alpha: float = 2.0
    qif_rest: float = 0.0
    qif_critical: float = 1.0
    qif_tau: float = 1.0
    qif_dt: float = 1.0
    qif_input_scale: float = 1.0
    qif_reset_voltage: float = 0.0
    rf_decay: float = 0.92
    rf_frequency: float = 0.25
    rf_reset_imag: float = 0.0
    brf_omega: float = 10.0
    brf_b_offset: float = 1.0
    brf_dt: float = 0.01
    brf_ref_decay: float = 0.9
    brf_input_scale: float = 1.0
    brf_train_omega: bool = True
    brf_train_b_offset: bool = True
    train_leak: bool = False
    brf_omega_min: float | None = None
    brf_omega_max: float | None = None
    brf_b_offset_min: float | None = None
    brf_b_offset_max: float | None = None


def _optional_float(cfg: dict, key: str) -> float | None:
    value = cfg.get(key)
    return None if value is None else float(value)


def _config_from_dict(cfg: dict) -> NeuronConfig:
    return NeuronConfig(
        kind=str(cfg.get("type", cfg.get("kind", "lif"))).lower(),
        threshold=float(cfg.get("threshold", 1.0)),
        reset=str(cfg.get("reset", "hard")).lower(),
        leak=float(cfg.get("leak", 1.0)),
        detach_reset=bool(cfg.get("detach_reset", False)),
        surrogate_alpha=float(cfg.get("surrogate_alpha", 2.0)),
        qif_rest=float(cfg.get("qif_rest", cfg.get("rest", 0.0))),
        qif_critical=float(cfg.get("qif_critical", cfg.get("critical", 1.0))),
        qif_tau=float(cfg.get("qif_tau", cfg.get("tau", 1.0))),
        qif_dt=float(cfg.get("qif_dt", cfg.get("dt", 1.0))),
        qif_input_scale=float(cfg.get("qif_input_scale", cfg.get("input_scale", 1.0))),
        qif_reset_voltage=float(cfg.get("qif_reset_voltage", cfg.get("reset_voltage", 0.0))),
        rf_decay=float(cfg.get("rf_decay", 0.92)),
        rf_frequency=float(cfg.get("rf_frequency", 0.25)),
        rf_reset_imag=float(cfg.get("rf_reset_imag", 0.0)),
        brf_omega=float(cfg.get("brf_omega", cfg.get("omega", 10.0))),
        brf_b_offset=float(cfg.get("brf_b_offset", cfg.get("b_offset", 1.0))),
        brf_dt=float(cfg.get("brf_dt", cfg.get("dt", 0.01))),
        brf_ref_decay=float(cfg.get("brf_ref_decay", cfg.get("ref_decay", 0.9))),
        brf_input_scale=float(cfg.get("brf_input_scale", cfg.get("input_scale", 1.0))),
        brf_train_omega=bool(cfg.get("brf_train_omega", cfg.get("train_omega", True))),
        brf_train_b_offset=bool(cfg.get("brf_train_b_offset", cfg.get("train_b_offset", True))),
        train_leak=bool(cfg.get("train_leak", False)),
        brf_omega_min=_optional_float(cfg, "brf_omega_min"),
        brf_omega_max=_optional_float(cfg, "brf_omega_max"),
        brf_b_offset_min=_optional_float(cfg, "brf_b_offset_min"),
        brf_b_offset_max=_optional_float(cfg, "brf_b_offset_max"),
    )


def build_neuron(cfg: dict, parameter_shape: int | Sequence[int] | None = None) -> nn.Module:
    nc = _config_from_dict(cfg)
    if nc.kind == "lif":
        return LIFSpike(nc, parameter_shape=parameter_shape)
    if nc.kind in QIF_KINDS:
        return QuadraticIntegrateFireSpike(nc)
    if nc.kind in {"rf", "resonate_fire", "resonate-and-fire"}:
        return ResonateFireSpike(nc)
    if nc.kind in {"brf", "balanced_rf", "balanced-resonate-fire", "balanced_resonate_fire"}:
        return BalancedResonateFireSpike(nc, parameter_shape=parameter_shape)
    raise ValueError(f"Unsupported neuron type: {nc.kind}")


def build_recurrent_neuron(cfg: dict, parameter_shape: int | Sequence[int] | None = None) -> nn.Module:
    return RecurrentSpikeCell(_config_from_dict(cfg), parameter_shape=parameter_shape)


def _shape_tuple(parameter_shape: int | Sequence[int] | None) -> tuple[int, ...]:
    if parameter_shape is None:
        return ()
    if isinstance(parameter_shape, int):
        return (parameter_shape,)
    return tuple(int(v) for v in parameter_shape)


def _brf_parameter_values(
    cfg: NeuronConfig,
    name: str,
    default: float,
    low: float | None,
    high: float | None,
    parameter_shape: int | Sequence[int] | None,
) -> torch.Tensor:
    shape = _shape_tuple(parameter_shape) if low is not None and high is not None else ()
    if low is not None and high is not None:
        return torch.empty(shape, dtype=torch.float32).uniform_(float(low), float(high))
    return torch.full(shape, float(default), dtype=torch.float32)


def _init_activity_traces(module: nn.Module) -> None:
    module.record_voltage = False
    module.input_trace = None
    module.voltage_trace = None
    module.spike_trace = None
    module.state_pre_real_trace = None
    module.state_pre_imag_trace = None
    module.state_post_real_trace = None
    module.state_post_imag_trace = None
    module.adaptation_trace = None


def _stack_trace(values: list[torch.Tensor]) -> torch.Tensor | None:
    return torch.stack(values, dim=0) if values else None


def _store_activity_traces(
    module: nn.Module,
    inputs: list[torch.Tensor],
    pre_real: list[torch.Tensor],
    post_real: list[torch.Tensor],
    spikes: list[torch.Tensor],
    *,
    pre_imag: list[torch.Tensor] | None = None,
    post_imag: list[torch.Tensor] | None = None,
    adaptation: list[torch.Tensor] | None = None,
) -> None:
    module.input_trace = _stack_trace(inputs)
    module.voltage_trace = _stack_trace(post_real)
    module.spike_trace = _stack_trace(spikes)
    module.state_pre_real_trace = _stack_trace(pre_real)
    module.state_pre_imag_trace = _stack_trace(pre_imag or [])
    module.state_post_real_trace = module.voltage_trace
    module.state_post_imag_trace = _stack_trace(post_imag or [])
    module.adaptation_trace = _stack_trace(adaptation or [])


class LIFSpike(RateBPStateMixin, nn.Module):
    """Original-style discrete LIF spike layer for multi-step tensors.

    With ``train_leak`` the per-neuron leak is a learnable parameter
    (sigmoid-parameterized to stay in (0, 1), initialized at ``cfg.leak``);
    otherwise the leak is the fixed config constant.
    """

    def __init__(self, cfg: NeuronConfig, parameter_shape: int | Sequence[int] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.spike_fn = surrogate.ATan(alpha=cfg.surrogate_alpha)
        _init_activity_traces(self)
        self._init_ratebp_state()
        self.leak_param: nn.Parameter | None = None
        if cfg.train_leak:
            init = min(max(float(cfg.leak), 0.01), 0.99)
            raw_init = math.log(init / (1.0 - init))
            shape = _shape_tuple(parameter_shape)
            self.leak_param = nn.Parameter(torch.full(shape, raw_init, dtype=torch.float32))

    @property
    def leak(self) -> float | torch.Tensor:
        if self.leak_param is None:
            return self.cfg.leak
        return torch.sigmoid(self.leak_param)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq shape: [T, B, ...]
        leak = self.leak
        v = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_voltages = []
        voltages = []
        recorded_spikes = []
        eligibility = []
        elig_factor: torch.Tensor | float = 1.0
        for x_t in x_seq:
            if self.record_voltage:
                pre_voltages.append(v.detach().cpu())
            v = leak * v + x_t
            if self.record_voltage:
                inputs.append(x_t.detach().cpu())
                voltages.append(v.detach().cpu())
            pre_spike = v - self.cfg.threshold
            v_before_reset = v
            spike = self.spike_fn(pre_spike)
            if self.ratebp_enabled:
                sg = _atan_surrogate_derivative(pre_spike, self.cfg.surrogate_alpha)
                eligibility.append(elig_factor * sg)
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            reset_spike = spike.detach() if self.cfg.detach_reset else spike
            if self.cfg.reset == "soft":
                v = v - reset_spike * self.cfg.threshold
                if self.ratebp_enabled:
                    if self.cfg.detach_reset:
                        elig_factor = 1.0 + elig_factor * leak
                    else:
                        elig_factor = 1.0 + elig_factor * (leak - leak * sg)
            elif self.cfg.reset == "hard":
                v = v * (1.0 - reset_spike)
                if self.ratebp_enabled:
                    elig_factor = 1.0 + elig_factor * (
                        leak * (1.0 - spike) - leak * v_before_reset * sg
                    )
            else:
                raise ValueError(f"Unsupported reset type: {self.cfg.reset}")
            spikes.append(spike)
        _store_activity_traces(self, inputs, pre_voltages, voltages, recorded_spikes)
        self._store_ratebp_state(spikes, eligibility)
        return torch.stack(spikes, dim=0)


class QuadraticIntegrateFireSpike(RateBPStateMixin, nn.Module):
    """Euler-discretized quadratic integrate-and-fire layer.

    The membrane follows ``tau * dv/dt = (v-rest) * (v-critical) + input``.
    Spikes use the configured surrogate gradient and reset to
    ``qif_reset_voltage`` for a hard reset.
    """

    def __init__(self, cfg: NeuronConfig, parameter_shape: int | Sequence[int] | None = None) -> None:
        super().__init__()
        if cfg.qif_tau <= 0:
            raise ValueError("qif_tau must be positive")
        if cfg.qif_dt <= 0:
            raise ValueError("qif_dt must be positive")
        self.cfg = cfg
        self.spike_fn = surrogate.ATan(alpha=cfg.surrogate_alpha)
        _init_activity_traces(self)
        self._init_ratebp_state()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        v = torch.full_like(x_seq[0], self.cfg.qif_rest)
        spikes = []
        inputs = []
        pre_voltages = []
        voltages = []
        recorded_spikes = []
        eligibility = []
        state_eligibility: torch.Tensor | float = 0.0
        step = self.cfg.qif_dt / self.cfg.qif_tau
        for x_t in x_seq:
            v_prev = v
            if self.record_voltage:
                pre_voltages.append(v_prev.detach().cpu())
            current = x_t * self.cfg.qif_input_scale
            v = v_prev + step * (
                (v_prev - self.cfg.qif_rest) * (v_prev - self.cfg.qif_critical) + current
            )
            if self.record_voltage:
                inputs.append(current.detach().cpu())
                voltages.append(v.detach().cpu())
            pre_spike = v - self.cfg.threshold
            spike = self.spike_fn(pre_spike)
            if self.ratebp_enabled:
                state_jacobian = 1.0 + step * (
                    2.0 * v_prev - self.cfg.qif_rest - self.cfg.qif_critical
                )
                state_eligibility = (
                    state_jacobian * state_eligibility + step * self.cfg.qif_input_scale
                )
                sg = _atan_surrogate_derivative(pre_spike, self.cfg.surrogate_alpha)
                eligibility.append(state_eligibility * sg)
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            reset_spike = spike.detach() if self.cfg.detach_reset else spike
            reset_delta = self.cfg.threshold - self.cfg.qif_reset_voltage
            if self.cfg.reset == "soft":
                v = v - reset_spike * reset_delta
                if self.ratebp_enabled and not self.cfg.detach_reset:
                    state_eligibility = state_eligibility * (1.0 - reset_delta * sg)
            elif self.cfg.reset == "hard":
                v_before_reset = v
                v = v * (1.0 - reset_spike) + self.cfg.qif_reset_voltage * reset_spike
                if self.ratebp_enabled:
                    if self.cfg.detach_reset:
                        state_eligibility = state_eligibility * (1.0 - spike)
                    else:
                        state_eligibility = state_eligibility * (
                            1.0 - spike - (v_before_reset - self.cfg.qif_reset_voltage) * sg
                        )
            else:
                raise ValueError(f"Unsupported reset type: {self.cfg.reset}")
            spikes.append(spike)
        _store_activity_traces(self, inputs, pre_voltages, voltages, recorded_spikes)
        self._store_ratebp_state(spikes, eligibility)
        return torch.stack(spikes, dim=0)


class ResonateFireSpike(nn.Module):
    """Izhikevich-style resonate-and-fire layer for multi-step tensors.

    The state is a damped complex oscillator represented by real and imaginary
    tensors. A spike is emitted when the real component crosses the threshold.
    """

    def __init__(self, cfg: NeuronConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spike_fn = surrogate.ATan(alpha=cfg.surrogate_alpha)
        _init_activity_traces(self)
        omega = 2.0 * math.pi * cfg.rf_frequency
        self.register_buffer("rot_cos", torch.tensor(math.cos(omega), dtype=torch.float32))
        self.register_buffer("rot_sin", torch.tensor(math.sin(omega), dtype=torch.float32))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        v = torch.zeros_like(x_seq[0])
        u = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_real = []
        pre_imag = []
        voltages = []
        imag_voltages = []
        recorded_spikes = []
        for x_t in x_seq:
            v_prev = v
            u_prev = u
            if self.record_voltage:
                pre_real.append(v_prev.detach().cpu())
                pre_imag.append(u_prev.detach().cpu())
            v = self.cfg.rf_decay * (v_prev * self.rot_cos - u_prev * self.rot_sin) + x_t
            u = self.cfg.rf_decay * (v_prev * self.rot_sin + u_prev * self.rot_cos)
            if self.record_voltage:
                inputs.append(x_t.detach().cpu())
                voltages.append(v.detach().cpu())
                imag_voltages.append(u.detach().cpu())
            spike = self.spike_fn(v - self.cfg.threshold)
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            reset_spike = spike.detach() if self.cfg.detach_reset else spike
            if self.cfg.reset == "soft":
                v = v - reset_spike * self.cfg.threshold
                u = u - reset_spike * self.cfg.rf_reset_imag
            elif self.cfg.reset == "hard":
                v = v * (1.0 - reset_spike)
                u = self.cfg.rf_reset_imag * reset_spike + u * (1.0 - reset_spike)
            else:
                raise ValueError(f"Unsupported reset type: {self.cfg.reset}")
            spikes.append(spike)
        _store_activity_traces(
            self,
            inputs,
            pre_real,
            voltages,
            recorded_spikes,
            pre_imag=pre_imag,
            post_imag=imag_voltages,
        )
        return torch.stack(spikes, dim=0)


class BalancedResonateFireSpike(RateBPStateMixin, nn.Module):
    """Balanced resonate-and-fire spike layer.

    This follows the BRF repository's BRFCell core update: a real/imaginary
    RF state, refractory threshold adaptation, smooth reset through q-dependent
    damping, and the divergence boundary p(omega).
    """

    def __init__(self, cfg: NeuronConfig, parameter_shape: int | Sequence[int] | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        _init_activity_traces(self)
        self._init_ratebp_state()
        omega = _brf_parameter_values(
            cfg,
            name="omega",
            default=cfg.brf_omega,
            low=cfg.brf_omega_min,
            high=cfg.brf_omega_max,
            parameter_shape=parameter_shape,
        )
        b_offset = _brf_parameter_values(
            cfg,
            name="b_offset",
            default=cfg.brf_b_offset,
            low=cfg.brf_b_offset_min,
            high=cfg.brf_b_offset_max,
            parameter_shape=parameter_shape,
        )
        if cfg.brf_train_omega:
            self.omega = nn.Parameter(omega)
        else:
            self.register_buffer("omega", omega)
        if cfg.brf_train_b_offset:
            self.b_offset = nn.Parameter(b_offset)
        else:
            self.register_buffer("b_offset", b_offset)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        u = torch.zeros_like(x_seq[0])
        v = torch.zeros_like(x_seq[0])
        q = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_real = []
        pre_imag = []
        voltages = []
        imag_voltages = []
        adaptations = []
        recorded_spikes = []
        eligibility = []
        dt = self.cfg.brf_dt
        for x_t in x_seq:
            if self.record_voltage:
                pre_real.append(u.detach().cpu())
                pre_imag.append(v.detach().cpu())
                adaptations.append(q.detach().cpu())
            omega = torch.abs(self.omega).to(dtype=x_t.dtype, device=x_t.device)
            b_offset = torch.abs(self.b_offset).to(dtype=x_t.dtype, device=x_t.device)
            stable_term = 1.0 - torch.square(dt * omega)
            p_omega = (-1.0 + torch.sqrt(torch.clamp(stable_term, min=1e-6))) / dt
            b = p_omega - b_offset - q

            u_next = u + b * u * dt - omega * v * dt + x_t * self.cfg.brf_input_scale * dt
            v = v + omega * u * dt + b * v * dt
            u = u_next
            if self.record_voltage:
                inputs.append(x_t.detach().cpu())
                voltages.append(u.detach().cpu())
                imag_voltages.append(v.detach().cpu())
            pre_spike = u - self.cfg.threshold - q
            spike = _StepDoubleGaussianGrad.apply(pre_spike)
            if self.ratebp_enabled:
                eligibility.append(_double_gaussian_derivative(pre_spike))
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            ref_spike = spike.detach() if self.cfg.detach_reset else spike
            q = q * self.cfg.brf_ref_decay + ref_spike
            spikes.append(spike)
        _store_activity_traces(
            self,
            inputs,
            pre_real,
            voltages,
            recorded_spikes,
            pre_imag=pre_imag,
            post_imag=imag_voltages,
            adaptation=adaptations,
        )
        self._store_ratebp_state(spikes, eligibility)
        return torch.stack(spikes, dim=0)

    def rate_forward(self, x_rate: torch.Tensor) -> torch.Tensor:
        if self.ratebp_spike_mean is None or self.ratebp_eligibility is None:
            return x_rate
        omega = torch.abs(self.omega).to(dtype=x_rate.dtype, device=x_rate.device)
        b_offset = torch.abs(self.b_offset).to(dtype=x_rate.dtype, device=x_rate.device)
        stable_term = 1.0 - torch.square(self.cfg.brf_dt * omega)
        p_omega = (-1.0 + torch.sqrt(torch.clamp(stable_term, min=1e-6))) / self.cfg.brf_dt
        damping = torch.abs(p_omega - b_offset).clamp_min(1e-3)
        drive = x_rate * self.cfg.brf_input_scale / damping
        return torch.sigmoid(self.cfg.surrogate_alpha * (drive - self.cfg.threshold))


class RecurrentSpikeCell(RateBPStateMixin, nn.Module):
    """Multi-step spiking cell with recurrent input from previous output spikes."""

    def __init__(self, cfg: NeuronConfig, parameter_shape: int | Sequence[int] | None = None) -> None:
        super().__init__()
        if cfg.kind in QIF_KINDS:
            if cfg.qif_tau <= 0:
                raise ValueError("qif_tau must be positive")
            if cfg.qif_dt <= 0:
                raise ValueError("qif_dt must be positive")
        self.cfg = cfg
        _init_activity_traces(self)
        self._init_ratebp_state()
        if cfg.kind in {"lif", "rf", "resonate_fire", "resonate-and-fire"} | QIF_KINDS:
            self.spike_fn = surrogate.ATan(alpha=cfg.surrogate_alpha)
        if cfg.kind in {"rf", "resonate_fire", "resonate-and-fire"}:
            omega = 2.0 * math.pi * cfg.rf_frequency
            self.register_buffer("rot_cos", torch.tensor(math.cos(omega), dtype=torch.float32))
            self.register_buffer("rot_sin", torch.tensor(math.sin(omega), dtype=torch.float32))
        if cfg.kind in {"brf", "balanced_rf", "balanced-resonate-fire", "balanced_resonate_fire"}:
            omega = _brf_parameter_values(
                cfg,
                name="omega",
                default=cfg.brf_omega,
                low=cfg.brf_omega_min,
                high=cfg.brf_omega_max,
                parameter_shape=parameter_shape,
            )
            b_offset = _brf_parameter_values(
                cfg,
                name="b_offset",
                default=cfg.brf_b_offset,
                low=cfg.brf_b_offset_min,
                high=cfg.brf_b_offset_max,
                parameter_shape=parameter_shape,
            )
            if cfg.brf_train_omega:
                self.omega = nn.Parameter(omega)
            else:
                self.register_buffer("omega", omega)
            if cfg.brf_train_b_offset:
                self.b_offset = nn.Parameter(b_offset)
            else:
                self.register_buffer("b_offset", b_offset)

    def forward(self, x_seq: torch.Tensor, recurrent: nn.Module) -> torch.Tensor:
        kind = self.cfg.kind
        if kind == "lif":
            return self._forward_lif(x_seq, recurrent)
        if kind in QIF_KINDS:
            return self._forward_qif(x_seq, recurrent)
        if kind in {"rf", "resonate_fire", "resonate-and-fire"}:
            return self._forward_rf(x_seq, recurrent)
        if kind in {"brf", "balanced_rf", "balanced-resonate-fire", "balanced_resonate_fire"}:
            return self._forward_brf(x_seq, recurrent)
        raise ValueError(f"Unsupported recurrent neuron type: {kind}")

    def rate_forward(self, x_rate: torch.Tensor) -> torch.Tensor:
        if self.cfg.kind not in {"brf", "balanced_rf", "balanced-resonate-fire", "balanced_resonate_fire"}:
            return RateBPStateMixin.rate_forward(self, x_rate)
        if self.ratebp_spike_mean is None or self.ratebp_eligibility is None:
            return x_rate
        omega = torch.abs(self.omega).to(dtype=x_rate.dtype, device=x_rate.device)
        b_offset = torch.abs(self.b_offset).to(dtype=x_rate.dtype, device=x_rate.device)
        stable_term = 1.0 - torch.square(self.cfg.brf_dt * omega)
        p_omega = (-1.0 + torch.sqrt(torch.clamp(stable_term, min=1e-6))) / self.cfg.brf_dt
        damping = torch.abs(p_omega - b_offset).clamp_min(1e-3)
        drive = x_rate * self.cfg.brf_input_scale / damping
        return torch.sigmoid(self.cfg.surrogate_alpha * (drive - self.cfg.threshold))

    def _forward_lif(self, x_seq: torch.Tensor, recurrent: nn.Module) -> torch.Tensor:
        v = torch.zeros_like(x_seq[0])
        prev_spike = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_voltages = []
        voltages = []
        recorded_spikes = []
        eligibility = []
        elig_factor: torch.Tensor | float = 1.0
        for x_t in x_seq:
            current = x_t + recurrent(prev_spike)
            if self.record_voltage:
                pre_voltages.append(v.detach().cpu())
            v = self.cfg.leak * v + current
            if self.record_voltage:
                inputs.append(current.detach().cpu())
                voltages.append(v.detach().cpu())
            pre_spike = v - self.cfg.threshold
            v_before_reset = v
            spike = self.spike_fn(pre_spike)
            if self.ratebp_enabled:
                sg = _atan_surrogate_derivative(pre_spike, self.cfg.surrogate_alpha)
                eligibility.append(elig_factor * sg)
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            reset_spike = spike.detach() if self.cfg.detach_reset else spike
            if self.cfg.reset == "soft":
                v = v - reset_spike * self.cfg.threshold
                if self.ratebp_enabled:
                    if self.cfg.detach_reset:
                        elig_factor = 1.0 + elig_factor * self.cfg.leak
                    else:
                        elig_factor = 1.0 + elig_factor * (self.cfg.leak - self.cfg.leak * sg)
            elif self.cfg.reset == "hard":
                v = v * (1.0 - reset_spike)
                if self.ratebp_enabled:
                    elig_factor = 1.0 + elig_factor * (
                        self.cfg.leak * (1.0 - spike) - self.cfg.leak * v_before_reset * sg
                    )
            else:
                raise ValueError(f"Unsupported reset type: {self.cfg.reset}")
            spikes.append(spike)
            prev_spike = spike
        _store_activity_traces(self, inputs, pre_voltages, voltages, recorded_spikes)
        self._store_ratebp_state(spikes, eligibility)
        return torch.stack(spikes, dim=0)

    def _forward_rf(self, x_seq: torch.Tensor, recurrent: nn.Module) -> torch.Tensor:
        v = torch.zeros_like(x_seq[0])
        u = torch.zeros_like(x_seq[0])
        prev_spike = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_real = []
        pre_imag = []
        voltages = []
        imag_voltages = []
        recorded_spikes = []
        for x_t in x_seq:
            current = x_t + recurrent(prev_spike)
            v_prev = v
            u_prev = u
            if self.record_voltage:
                pre_real.append(v_prev.detach().cpu())
                pre_imag.append(u_prev.detach().cpu())
            v = self.cfg.rf_decay * (v_prev * self.rot_cos - u_prev * self.rot_sin) + current
            u = self.cfg.rf_decay * (v_prev * self.rot_sin + u_prev * self.rot_cos)
            if self.record_voltage:
                inputs.append(current.detach().cpu())
                voltages.append(v.detach().cpu())
                imag_voltages.append(u.detach().cpu())
            spike = self.spike_fn(v - self.cfg.threshold)
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            reset_spike = spike.detach() if self.cfg.detach_reset else spike
            if self.cfg.reset == "soft":
                v = v - reset_spike * self.cfg.threshold
                u = u - reset_spike * self.cfg.rf_reset_imag
            elif self.cfg.reset == "hard":
                v = v * (1.0 - reset_spike)
                u = self.cfg.rf_reset_imag * reset_spike + u * (1.0 - reset_spike)
            else:
                raise ValueError(f"Unsupported reset type: {self.cfg.reset}")
            spikes.append(spike)
            prev_spike = spike
        _store_activity_traces(
            self,
            inputs,
            pre_real,
            voltages,
            recorded_spikes,
            pre_imag=pre_imag,
            post_imag=imag_voltages,
        )
        return torch.stack(spikes, dim=0)

    def _forward_qif(self, x_seq: torch.Tensor, recurrent: nn.Module) -> torch.Tensor:
        v = torch.full_like(x_seq[0], self.cfg.qif_rest)
        prev_spike = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_voltages = []
        voltages = []
        recorded_spikes = []
        eligibility = []
        state_eligibility: torch.Tensor | float = 0.0
        step = self.cfg.qif_dt / self.cfg.qif_tau
        for x_t in x_seq:
            current = x_t + recurrent(prev_spike)
            v_prev = v
            if self.record_voltage:
                pre_voltages.append(v_prev.detach().cpu())
            scaled_current = current * self.cfg.qif_input_scale
            v = v_prev + step * (
                (v_prev - self.cfg.qif_rest) * (v_prev - self.cfg.qif_critical) + scaled_current
            )
            if self.record_voltage:
                inputs.append(scaled_current.detach().cpu())
                voltages.append(v.detach().cpu())
            pre_spike = v - self.cfg.threshold
            spike = self.spike_fn(pre_spike)
            if self.ratebp_enabled:
                state_jacobian = 1.0 + step * (
                    2.0 * v_prev - self.cfg.qif_rest - self.cfg.qif_critical
                )
                state_eligibility = (
                    state_jacobian * state_eligibility + step * self.cfg.qif_input_scale
                )
                sg = _atan_surrogate_derivative(pre_spike, self.cfg.surrogate_alpha)
                eligibility.append(state_eligibility * sg)
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            reset_spike = spike.detach() if self.cfg.detach_reset else spike
            reset_delta = self.cfg.threshold - self.cfg.qif_reset_voltage
            if self.cfg.reset == "soft":
                v = v - reset_spike * reset_delta
                if self.ratebp_enabled and not self.cfg.detach_reset:
                    state_eligibility = state_eligibility * (1.0 - reset_delta * sg)
            elif self.cfg.reset == "hard":
                v_before_reset = v
                v = v * (1.0 - reset_spike) + self.cfg.qif_reset_voltage * reset_spike
                if self.ratebp_enabled:
                    if self.cfg.detach_reset:
                        state_eligibility = state_eligibility * (1.0 - spike)
                    else:
                        state_eligibility = state_eligibility * (
                            1.0 - spike - (v_before_reset - self.cfg.qif_reset_voltage) * sg
                        )
            else:
                raise ValueError(f"Unsupported reset type: {self.cfg.reset}")
            spikes.append(spike)
            prev_spike = spike
        _store_activity_traces(self, inputs, pre_voltages, voltages, recorded_spikes)
        self._store_ratebp_state(spikes, eligibility)
        return torch.stack(spikes, dim=0)

    def _forward_brf(self, x_seq: torch.Tensor, recurrent: nn.Module) -> torch.Tensor:
        u = torch.zeros_like(x_seq[0])
        v = torch.zeros_like(x_seq[0])
        q = torch.zeros_like(x_seq[0])
        prev_spike = torch.zeros_like(x_seq[0])
        spikes = []
        inputs = []
        pre_real = []
        pre_imag = []
        voltages = []
        imag_voltages = []
        adaptations = []
        recorded_spikes = []
        eligibility = []
        dt = self.cfg.brf_dt
        for x_t in x_seq:
            current = x_t + recurrent(prev_spike)
            if self.record_voltage:
                pre_real.append(u.detach().cpu())
                pre_imag.append(v.detach().cpu())
                adaptations.append(q.detach().cpu())
            omega = torch.abs(self.omega).to(dtype=x_t.dtype, device=x_t.device)
            b_offset = torch.abs(self.b_offset).to(dtype=x_t.dtype, device=x_t.device)
            stable_term = 1.0 - torch.square(dt * omega)
            p_omega = (-1.0 + torch.sqrt(torch.clamp(stable_term, min=1e-6))) / dt
            b = p_omega - b_offset - q

            u_next = u + b * u * dt - omega * v * dt + current * self.cfg.brf_input_scale * dt
            v = v + omega * u * dt + b * v * dt
            u = u_next
            if self.record_voltage:
                inputs.append(current.detach().cpu())
                voltages.append(u.detach().cpu())
                imag_voltages.append(v.detach().cpu())
            pre_spike = u - self.cfg.threshold - q
            spike = _StepDoubleGaussianGrad.apply(pre_spike)
            if self.ratebp_enabled:
                eligibility.append(_double_gaussian_derivative(pre_spike))
            if self.record_voltage:
                recorded_spikes.append(spike.detach().cpu())
            ref_spike = spike.detach() if self.cfg.detach_reset else spike
            q = q * self.cfg.brf_ref_decay + ref_spike
            spikes.append(spike)
            prev_spike = spike
        _store_activity_traces(
            self,
            inputs,
            pre_real,
            voltages,
            recorded_spikes,
            pre_imag=pre_imag,
            post_imag=imag_voltages,
            adaptation=adaptations,
        )
        self._store_ratebp_state(spikes, eligibility)
        return torch.stack(spikes, dim=0)
