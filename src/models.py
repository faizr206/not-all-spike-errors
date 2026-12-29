from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .neurons import build_neuron, build_recurrent_neuron
from .perturbation import TemporalPerturbation, perturb_spikes


@dataclass
class ForwardStats:
    layer_rates: dict[str, float]
    layer_perturbed_rates: dict[str, float]
    layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    example_clean: torch.Tensor | None = None
    example_shuffled: torch.Tensor | None = None


def _maybe_perturb_spikes(
    model: nn.Module,
    layer_name: str,
    spikes: torch.Tensor,
    rates: dict[str, float],
    perturbed_rates: dict[str, float],
    capture_example: bool,
    layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    rates[layer_name] = spikes.detach().mean().item()
    perturbed = spikes
    spec = getattr(model, "spike_perturbation", None)
    if (
        spec is not None
        and (spec.layer is None or spec.layer == layer_name)
        and spec.exclude_layer != layer_name
    ):
        perturbed = perturb_spikes(spikes, spec)
    perturbed_rates[layer_name] = perturbed.detach().mean().item()
    if capture_example:
        layer_examples[layer_name] = (spikes.detach().cpu(), perturbed.detach().cpu())
    return perturbed


def _apply_rate_batchnorm(bn: nn.Module, y: torch.Tensor) -> torch.Tensor:
    if isinstance(bn, nn.BatchNorm1d):
        return F.batch_norm(y, None, None, bn.weight, bn.bias, True, bn.momentum or 0.1, bn.eps)
    if isinstance(bn, nn.BatchNorm2d):
        return F.batch_norm(y, None, None, bn.weight, bn.bias, True, bn.momentum or 0.1, bn.eps)
    return bn(y)


def _set_ratebp(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if hasattr(module, "set_ratebp"):
            module.set_ratebp(enabled)


class SeqConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, neuron_cfg: dict[str, Any], use_batchnorm: bool, bias: bool) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch) if use_batchnorm else nn.Identity()
        self.neuron = build_neuron(neuron_cfg, parameter_shape=(out_ch, 1, 1))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        t_steps, batch = x_seq.shape[:2]
        y = x_seq.flatten(0, 1)
        y = self.bn(self.conv(y))
        y = y.reshape(t_steps, batch, *y.shape[1:])
        return self.neuron(y)

    def rate_forward(self, x_rate: torch.Tensor) -> torch.Tensor:
        y = _apply_rate_batchnorm(self.bn, self.conv(x_rate))
        return self.neuron.rate_forward(y)


class SeqLinearBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        neuron_cfg: dict[str, Any],
        use_batchnorm: bool,
        bias: bool,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.bn = nn.BatchNorm1d(out_features) if use_batchnorm else nn.Identity()
        self.neuron = build_neuron(neuron_cfg, parameter_shape=out_features)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        t_steps, batch = x_seq.shape[:2]
        y = self.linear(x_seq.flatten(0, 1))
        y = self.bn(y)
        y = y.reshape(t_steps, batch, -1)
        return self.neuron(y)

    def rate_forward(self, x_rate: torch.Tensor) -> torch.Tensor:
        y = _apply_rate_batchnorm(self.bn, self.linear(x_rate))
        return self.neuron.rate_forward(y)


class SeqRecurrentLinearBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        neuron_cfg: dict[str, Any],
        use_batchnorm: bool,
        bias: bool,
        recurrent_bias: bool,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.bn = nn.BatchNorm1d(out_features) if use_batchnorm else nn.Identity()
        self.recurrent = nn.Linear(out_features, out_features, bias=recurrent_bias)
        self.neuron = build_recurrent_neuron(neuron_cfg, parameter_shape=out_features)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        t_steps, batch = x_seq.shape[:2]
        y = self.linear(x_seq.flatten(0, 1))
        y = self.bn(y)
        y = y.reshape(t_steps, batch, -1)
        return self.neuron(y, self.recurrent)

    def rate_forward(self, x_rate: torch.Tensor) -> torch.Tensor:
        recurrent_rate = self.neuron.ratebp_spike_mean
        if recurrent_rate is None:
            recurrent_rate = torch.zeros(
                x_rate.shape[0],
                self.recurrent.in_features,
                dtype=x_rate.dtype,
                device=x_rate.device,
            )
        recurrent_rate = recurrent_rate.to(dtype=x_rate.dtype, device=x_rate.device)
        y = self.linear(x_rate) + self.recurrent(recurrent_rate.detach())
        y = _apply_rate_batchnorm(self.bn, y)
        return self.neuron.rate_forward(y)


class LIReadout(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_classes, bias=bool(cfg.get("bias", False)))
        nn.init.xavier_uniform_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)
        tau = torch.empty(num_classes)
        nn.init.normal_(tau, mean=float(cfg.get("tau_mem_mean", 20.0)), std=float(cfg.get("tau_mem_std", 5.0)))
        if bool(cfg.get("train_tau_mem", True)):
            self.tau_mem = nn.Parameter(tau)
        else:
            self.register_buffer("tau_mem", tau)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        # spikes shape: [T, B, H]
        batch = spikes.shape[1]
        voltage = spikes.new_zeros(batch, self.linear.out_features)
        outputs = []
        tau = self.tau_mem.abs().clamp_min(1e-3)
        alpha = torch.exp(-1.0 / tau).view(1, -1)
        for spikes_t in spikes:
            current = self.linear(spikes_t)
            voltage = alpha * voltage + (1.0 - alpha) * current
            outputs.append(voltage)
        return torch.stack(outputs, dim=0)


def _make_head(hidden_size: int, num_classes: int, cfg: dict[str, Any]) -> nn.Module:
    output_cfg = dict(cfg.get("output", {}))
    output_type = str(output_cfg.get("type", "linear")).lower()
    if output_type in {"linear", "linear_logits"}:
        return nn.Linear(hidden_size, num_classes)
    if output_type in {"leaky_integrator", "li", "li_readout"}:
        return LIReadout(hidden_size, num_classes, output_cfg)
    raise ValueError(f"Unsupported output type: {output_type}")


def _head_sequence(head: nn.Module, y: torch.Tensor) -> torch.Tensor:
    if isinstance(head, LIReadout):
        return head(y)
    t_steps, batch = y.shape[:2]
    return head(y.flatten(0, 1)).reshape(t_steps, batch, -1)


def _head_rate(head: nn.Module, y: torch.Tensor) -> torch.Tensor:
    if isinstance(head, LIReadout):
        current = head.linear(y)
        tau = head.tau_mem.abs().clamp_min(1e-3)
        alpha = torch.exp(-1.0 / tau).view(1, -1)
        return (1.0 - alpha) * current
    return head(y)


def _init_linear_weights(model: nn.Module, cfg: dict[str, Any], default: str = "default") -> None:
    init = str(cfg.get("weight_init", default)).lower()
    if init not in {"xavier_uniform", "xavier"}:
        return
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    # Optional global gain on top of the init scheme. Deeper LIF stacks shrink
    # firing rates multiplicatively at the default scale (voltage std grows
    # like sqrt(input rate) under threshold 1.0), so depth >= 4 can start with
    # entirely silent layers; a gain > 1 keeps every layer above threshold.
    gain = float(cfg.get("weight_init_gain", 1.0))
    if gain != 1.0:
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, nn.Linear):
                    module.weight.mul_(gain)


class VGGSpikeNet(nn.Module):
    """Compact VGG-style SNN that supports CIFAR-10 and CIFAR10-DVS."""

    def __init__(self, cfg: dict[str, Any], input_channels: int, num_classes: int = 10) -> None:
        super().__init__()
        self.t_steps = int(cfg.get("timesteps", 8))
        self.encoder = str(cfg.get("encoder", "constant")).lower()
        self.shuffle_spikes = False
        self.spike_perturbation: TemporalPerturbation | None = None
        channels = list(cfg.get("channels", [64, 128, 256, 256]))
        hidden = int(cfg.get("hidden", 512))
        neuron_cfg = dict(cfg.get("neuron", {"type": "lif"}))
        use_batchnorm = bool(cfg.get("use_batchnorm", True))
        bias = bool(cfg.get("bias", False))

        layers: list[nn.Module] = []
        in_ch = input_channels
        for idx, out_ch in enumerate(channels):
            layers.append(SeqConvBlock(in_ch, int(out_ch), neuron_cfg, use_batchnorm=use_batchnorm, bias=bias))
            in_ch = int(out_ch)
            if idx in set(cfg.get("pool_after", [0, 1, 3])):
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.ModuleList(layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = SeqLinearBlock(in_ch, hidden, neuron_cfg, use_batchnorm=use_batchnorm, bias=bias)
        self.head = _make_head(hidden, num_classes, cfg)
        _init_linear_weights(self, cfg)
        # Optional gain on the default conv init. Without batch normalization the
        # default kaiming-uniform scale can leave deep LIF conv layers silent at
        # initialization (same failure as the depth-4 MLP); absent key = no change.
        conv_gain = float(cfg.get("conv_weight_init_gain", 1.0))
        if conv_gain != 1.0:
            with torch.no_grad():
                for module in self.modules():
                    if isinstance(module, nn.Conv2d):
                        module.weight.mul_(conv_gain)

    def set_shuffle(self, enabled: bool) -> None:
        self.shuffle_spikes = enabled
        self.spike_perturbation = TemporalPerturbation("full_shuffle") if enabled else None

    def set_perturbation(self, spec: TemporalPerturbation | None) -> None:
        self.spike_perturbation = spec
        self.shuffle_spikes = spec is not None and spec.name == "full_shuffle"

    def _encode_static(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0, 1)
        if self.encoder == "poisson":
            return (torch.rand((self.t_steps, *x.shape), device=x.device) < x.unsqueeze(0)).to(x.dtype)
        if self.encoder == "constant":
            return x.unsqueeze(0).repeat(self.t_steps, 1, 1, 1, 1)
        raise ValueError(f"Unsupported encoder: {self.encoder}")

    def _as_time_major(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return self._encode_static(x)
        if x.ndim == 5:
            if x.shape[0] == self.t_steps:
                return x
            if x.shape[1] == self.t_steps:
                return x.transpose(0, 1).contiguous()
        raise ValueError(f"Expected [B,C,H,W] or [B,T,C,H,W]/[T,B,C,H,W], got {tuple(x.shape)}")

    def _maybe_shuffle(
        self,
        layer_name: str,
        spikes: torch.Tensor,
        rates: dict[str, float],
        perturbed_rates: dict[str, float],
        capture_example: bool,
        layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        return _maybe_perturb_spikes(
            self, layer_name, spikes, rates, perturbed_rates, capture_example, layer_examples
        )

    def forward(
        self,
        x: torch.Tensor,
        return_stats: bool = False,
        capture_example: bool = False,
        return_sequence: bool = False,
    ):
        rates: dict[str, float] = {}
        perturbed_rates: dict[str, float] = {}
        layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        y = self._as_time_major(x)
        spike_idx = 0
        for layer in self.features:
            if isinstance(layer, nn.MaxPool2d):
                t_steps, batch = y.shape[:2]
                pooled = layer(y.flatten(0, 1))
                y = pooled.reshape(t_steps, batch, *pooled.shape[1:])
            else:
                y = layer(y)
                y = self._maybe_shuffle(
                    f"conv{spike_idx}", y, rates, perturbed_rates, capture_example, layer_examples
                )
                spike_idx += 1
        t_steps, batch = y.shape[:2]
        y = self.avgpool(y.flatten(0, 1)).reshape(t_steps, batch, -1)
        y = self.classifier(y)
        y = self._maybe_shuffle(
            "classifier", y, rates, perturbed_rates, capture_example, layer_examples
        )
        logits_seq = _head_sequence(self.head, y)
        logits = logits_seq.mean(dim=0)
        output = logits_seq if return_sequence else logits
        if return_stats:
            first_example = next(iter(layer_examples.values()), (None, None))
            return output, ForwardStats(
                rates, perturbed_rates, layer_examples or None, first_example[0], first_example[1]
            )
        return output

class MLPSpikeNet(nn.Module):
    """Temporal MLP SNN for vector event features such as SHD [T, 700]."""

    def __init__(self, cfg: dict[str, Any], input_features: int, num_classes: int = 20) -> None:
        super().__init__()
        self.t_steps = int(cfg.get("timesteps", 100))
        self.shuffle_spikes = False
        self.spike_perturbation: TemporalPerturbation | None = None
        hidden_layers = list(cfg.get("hidden_layers", [512, 512]))
        neuron_cfg = dict(cfg.get("neuron", {"type": "lif"}))
        use_batchnorm = bool(cfg.get("use_batchnorm", True))
        bias = bool(cfg.get("bias", False))
        layers: list[nn.Module] = []
        in_features = int(cfg.get("input_features", input_features))
        for hidden in hidden_layers:
            layers.append(
                SeqLinearBlock(in_features, int(hidden), neuron_cfg, use_batchnorm=use_batchnorm, bias=bias)
            )
            in_features = int(hidden)
        self.layers = nn.ModuleList(layers)
        self.head = _make_head(in_features, num_classes, cfg)
        _init_linear_weights(self, cfg)

    def set_shuffle(self, enabled: bool) -> None:
        self.shuffle_spikes = enabled
        self.spike_perturbation = TemporalPerturbation("full_shuffle") if enabled else None

    def set_perturbation(self, spec: TemporalPerturbation | None) -> None:
        self.spike_perturbation = spec
        self.shuffle_spikes = spec is not None and spec.name == "full_shuffle"

    def _as_time_major(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected SHD tensor [B,T,F] or [T,B,F], got {tuple(x.shape)}")
        # DataLoader batches are batch-major [B, T, F]; check the time axis at
        # position 1 first so batch_size == timesteps cannot be misread as
        # time-major input (e.g. HAR with T=128 and batch 128).
        if x.shape[1] == self.t_steps:
            return x.transpose(0, 1).contiguous()
        if x.shape[0] == self.t_steps:
            return x
        raise ValueError(f"Could not infer time dimension from shape {tuple(x.shape)} and T={self.t_steps}")

    def _maybe_shuffle(
        self,
        layer_name: str,
        spikes: torch.Tensor,
        rates: dict[str, float],
        perturbed_rates: dict[str, float],
        capture_example: bool,
        layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        return _maybe_perturb_spikes(
            self, layer_name, spikes, rates, perturbed_rates, capture_example, layer_examples
        )

    def forward(
        self,
        x: torch.Tensor,
        return_stats: bool = False,
        capture_example: bool = False,
        return_sequence: bool = False,
    ):
        rates: dict[str, float] = {}
        perturbed_rates: dict[str, float] = {}
        layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        y = self._as_time_major(x)
        for idx, layer in enumerate(self.layers):
            y = layer(y)
            y = self._maybe_shuffle(
                f"hidden{idx}", y, rates, perturbed_rates, capture_example, layer_examples
            )
        logits_seq = _head_sequence(self.head, y)
        logits = logits_seq.mean(dim=0)
        output = logits_seq if return_sequence else logits
        if return_stats:
            first_example = next(iter(layer_examples.values()), (None, None))
            return output, ForwardStats(
                rates, perturbed_rates, layer_examples or None, first_example[0], first_example[1]
            )
        return output

    def forward_ratebp(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _set_ratebp(self, True)
        try:
            with torch.no_grad():
                spike_logits = self(x, return_sequence=False)
            y = self._as_time_major(x).mean(dim=0)
            for layer in self.layers:
                y = layer.rate_forward(y)
            rate_logits = _head_rate(self.head, y)
            return rate_logits, spike_logits.detach()
        finally:
            _set_ratebp(self, False)


class RSNNSpikeNet(nn.Module):
    """Recurrent SNN for vector event features such as SHD [T, 700]."""

    def __init__(self, cfg: dict[str, Any], input_features: int, num_classes: int = 20) -> None:
        super().__init__()
        self.t_steps = int(cfg.get("timesteps", 100))
        self.shuffle_spikes = False
        self.spike_perturbation: TemporalPerturbation | None = None
        hidden_layers = list(cfg.get("hidden_layers", [512]))
        neuron_cfg = dict(cfg.get("neuron", {"type": "lif"}))
        use_batchnorm = bool(cfg.get("use_batchnorm", True))
        bias = bool(cfg.get("bias", False))
        recurrent_bias = bool(cfg.get("recurrent_bias", False))
        layers: list[nn.Module] = []
        in_features = int(cfg.get("input_features", input_features))
        for hidden in hidden_layers:
            layers.append(
                SeqRecurrentLinearBlock(
                    in_features,
                    int(hidden),
                    neuron_cfg,
                    use_batchnorm=use_batchnorm,
                    bias=bias,
                    recurrent_bias=recurrent_bias,
                )
            )
            in_features = int(hidden)
        self.layers = nn.ModuleList(layers)
        self.head = _make_head(in_features, num_classes, cfg)
        _init_linear_weights(self, cfg, default="xavier_uniform")

    def set_shuffle(self, enabled: bool) -> None:
        self.shuffle_spikes = enabled
        self.spike_perturbation = TemporalPerturbation("full_shuffle") if enabled else None

    def set_perturbation(self, spec: TemporalPerturbation | None) -> None:
        self.spike_perturbation = spec
        self.shuffle_spikes = spec is not None and spec.name == "full_shuffle"

    def _as_time_major(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected SHD tensor [B,T,F] or [T,B,F], got {tuple(x.shape)}")
        # DataLoader batches are batch-major [B, T, F]; check the time axis at
        # position 1 first so batch_size == timesteps cannot be misread as
        # time-major input (e.g. HAR with T=128 and batch 128).
        if x.shape[1] == self.t_steps:
            return x.transpose(0, 1).contiguous()
        if x.shape[0] == self.t_steps:
            return x
        raise ValueError(f"Could not infer time dimension from shape {tuple(x.shape)} and T={self.t_steps}")

    def _maybe_shuffle(
        self,
        layer_name: str,
        spikes: torch.Tensor,
        rates: dict[str, float],
        perturbed_rates: dict[str, float],
        capture_example: bool,
        layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        return _maybe_perturb_spikes(
            self, layer_name, spikes, rates, perturbed_rates, capture_example, layer_examples
        )

    def forward(
        self,
        x: torch.Tensor,
        return_stats: bool = False,
        capture_example: bool = False,
        return_sequence: bool = False,
    ):
        rates: dict[str, float] = {}
        perturbed_rates: dict[str, float] = {}
        layer_examples: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        y = self._as_time_major(x)
        for idx, layer in enumerate(self.layers):
            y = layer(y)
            y = self._maybe_shuffle(
                f"hidden{idx}", y, rates, perturbed_rates, capture_example, layer_examples
            )
        logits_seq = _head_sequence(self.head, y)
        logits = logits_seq.mean(dim=0)
        output = logits_seq if return_sequence else logits
        if return_stats:
            first_example = next(iter(layer_examples.values()), (None, None))
            return output, ForwardStats(
                rates, perturbed_rates, layer_examples or None, first_example[0], first_example[1]
            )
        return output

    def forward_ratebp(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _set_ratebp(self, True)
        try:
            with torch.no_grad():
                spike_logits = self(x, return_sequence=False)
            y = self._as_time_major(x).mean(dim=0)
            for layer in self.layers:
                y = layer.rate_forward(y)
            rate_logits = _head_rate(self.head, y)
            return rate_logits, spike_logits.detach()
        finally:
            _set_ratebp(self, False)


def build_model(cfg: dict[str, Any], input_channels: int, num_classes: int = 10) -> nn.Module:
    architecture = str(cfg.get("architecture", "vgg")).lower()
    if architecture in {"mlp", "shd_mlp", "temporal_mlp"}:
        return MLPSpikeNet(cfg, input_features=input_channels, num_classes=num_classes)
    if architecture in {"rsnn", "shd_rsnn", "recurrent_snn"}:
        return RSNNSpikeNet(cfg, input_features=input_channels, num_classes=num_classes)
    if architecture == "vgg":
        return VGGSpikeNet(cfg, input_channels=input_channels, num_classes=num_classes)
    raise ValueError(f"Unsupported model architecture: {architecture}")
