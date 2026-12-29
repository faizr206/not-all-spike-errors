from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .retiming_activity import RetimingActivityConfig, RetimingActivityRecorder


RetimingRow = dict[str, float | int | str]
IMPLEMENTATION_TAG = "official"


@dataclass(frozen=True)
class RetimingAttackResult:
    clean_accuracy: float
    attacked: int
    success: int
    fooling_rate: float
    adversarial_accuracy: float
    mean_frame_l0: float
    mean_moved_spikes: float
    mean_l1_shift: float
    budget_type: str
    budget_value: int
    max_shift: int
    steps: int


BudgetType = Literal["binf", "b1", "b0"]


class SpikeRetimingAttack(nn.Module):
    """PGD spike-retiming attack on encoded temporal spike tensors.

    The attack follows the after-encoder timing attack idea from
    Spike-Retiming-Attacks: optimize a categorical shift distribution over
    per-event destination times, then project back to valid event tensors by
    moving each source event to one target time at most.
    """

    def __init__(
        self,
        model: nn.Module,
        budget_type: BudgetType = "binf",
        budget_value: int = 1,
        max_shift: int | None = None,
        steps: int | None = None,
        alpha_phi: float = 1.0,
        temperature: float = 1.0,
        lambda_occupancy: float = 20.0,
        lambda_budget: float | None = None,
        random_start: bool = False,
        targeted: bool = False,
        target_label: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.budget_type = _normalize_budget_type(budget_type)
        self.budget_value = int(budget_value)
        self.max_shift = None if max_shift is None else int(max_shift)
        self.steps = int(steps if steps is not None else (20 if self.budget_type == "binf" else 40))
        self.alpha_phi = float(alpha_phi)
        self.temperature = float(temperature)
        self.lambda_occupancy = float(lambda_occupancy)
        self.lambda_budget = float(
            lambda_budget if lambda_budget is not None else (10.0 if self.budget_type == "b1" else 5.0)
        )
        self.random_start = bool(random_start)
        self.targeted = bool(targeted)
        self.target_label = target_label
        self.loss_fn = nn.CrossEntropyLoss()
        if self.budget_value < 0:
            raise ValueError("budget_value must be non-negative")
        if self.max_shift is not None and self.max_shift < 0:
            raise ValueError("max_shift must be non-negative")

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_time_major = _as_time_major(x, getattr(self.model, "t_steps", x.shape[1])).detach()
        labels = labels.detach()
        t_steps = x_time_major.shape[0]
        max_shift = self._max_shift(t_steps)
        choices = 2 * max_shift + 1 if self.budget_type == "binf" else t_steps
        phi = torch.zeros(*x_time_major.shape, choices, dtype=x_time_major.dtype, device=x_time_major.device)
        if self.budget_type == "binf" and max_shift > 0:
            phi[..., max_shift - 1 : max_shift + 2] = 4.0
        if self.random_start:
            phi += 0.01 * torch.randn_like(phi)
        phi.requires_grad_(True)
        src_mask = (x_time_major != 0).unsqueeze(-1)
        phi.register_hook(lambda grad: grad * src_mask.to(grad.dtype))

        optimization_steps = self.steps * 2 if self.targeted and self.budget_type == "binf" else self.steps
        for _ in range(optimization_steps):
            neg_inf = torch.finfo(phi.dtype).min
            phi_masked = torch.where(src_mask, phi, torch.as_tensor(neg_inf, dtype=phi.dtype, device=phi.device))
            pi = F.softmax(phi_masked / self.temperature, dim=-1)
            x_soft = _soft_shift_offsets(x_time_major, pi, max_shift) if self.budget_type == "binf" else _soft_shift_target(x_time_major, pi)
            with torch.no_grad():
                if self.budget_type == "binf":
                    x_hard, _ = _project_offsets_relaxed(x_time_major, pi, max_shift)
                else:
                    x_hard, _ = _project_global_budget(x_time_major, pi, self.budget_type, self.budget_value)
            x_pil = x_hard + (x_soft - x_soft.detach())
            logits = self.model(x_pil)
            ce = self._attack_loss(logits, labels)
            occupancy = _occupancy_penalty(x_time_major, pi, max_shift if self.budget_type == "binf" else None)
            budget_penalty = _budget_penalty_target(x_time_major, pi, self.budget_type, self.budget_value)
            loss = ce - self.lambda_occupancy * occupancy - self.lambda_budget * budget_penalty
            grad = torch.autograd.grad(loss, phi, retain_graph=False, create_graph=False)[0]
            with torch.no_grad():
                phi += self.alpha_phi * grad.sign()
                phi.clamp_(-10.0, 10.0)
                phi.requires_grad_(True)

        with torch.no_grad():
            neg_inf = torch.finfo(phi.dtype).min
            phi_masked = torch.where(src_mask, phi, torch.as_tensor(neg_inf, dtype=phi.dtype, device=phi.device))
            pi = F.softmax(phi_masked / self.temperature, dim=-1)
            if self.budget_type == "binf":
                projector = _project_offsets_relaxed if self.targeted else _project_offsets_strict
                adv_time_major, displacement = projector(x_time_major, pi, max_shift)
            else:
                adv_time_major, displacement = _project_global_budget(
                    x_time_major, pi, self.budget_type, self.budget_value
                )
        return _restore_layout(adv_time_major, x), displacement

    def _max_shift(self, t_steps: int) -> int:
        if self.budget_type == "binf":
            limit = self.budget_value
        else:
            # The reference L1/L0 attacks consider every destination timestep.
            limit = t_steps - 1
        return max(0, min(int(limit), t_steps - 1))

    def _attack_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.targeted:
            if self.target_label is None:
                raise ValueError("target_label is required for targeted retiming attacks")
            target = torch.full_like(labels, int(self.target_label))
            return -self.loss_fn(logits, target)
        return self.loss_fn(logits, labels)


def evaluate_spike_retiming_attack(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    *,
    budget_type: BudgetType = "binf",
    budget_value: int = 1,
    max_shift: int | None = None,
    steps: int | None = None,
    alpha_phi: float = 1.0,
    temperature: float = 1.0,
    lambda_occupancy: float = 20.0,
    lambda_budget: float | None = None,
    max_attacked: int = 100,
    random_start: bool = False,
    targeted: bool = False,
    target_label: int | None = None,
    resume: bool = True,
    activity_config: RetimingActivityConfig | None = None,
) -> RetimingAttackResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if hasattr(model, "set_shuffle"):
        model.set_shuffle(False)

    clean_total, clean_correct = _clean_accuracy_counts(model, loader, device)
    attacked = 0
    success = 0
    adv_correct = 0
    frame_l0_values: list[float] = []
    moved_spike_values: list[float] = []
    l1_shift_values: list[float] = []
    rows: list[RetimingRow] = []
    budget_type = _normalize_budget_type(budget_type)
    if budget_type == "binf":
        max_shift = int(budget_value)
    else:
        max_shift = int(getattr(model, "t_steps", 1)) - 1
    resolved_steps = int(steps if steps is not None else (20 if budget_type == "binf" else 40))
    stem = _result_stem(budget_type, int(budget_value), int(max_shift), resolved_steps, max_attacked)
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"
    activity: RetimingActivityRecorder | None = None
    if activity_config is not None:
        activity = RetimingActivityRecorder(
            model,
            replace(activity_config, output_dir=activity_config.output_dir / stem),
            {
                "attack_stem": stem,
                "budget_type": budget_type,
                "budget_value": int(budget_value),
                "max_shift": int(max_shift),
                "steps": resolved_steps,
                "neuron_type": _model_neuron_type(model),
            },
        )

    if resume:
        saved_rows = _read_rows(csv_path)
        if saved_rows:
            rows = saved_rows[:max_attacked]
            attacked = len(rows)
            success = sum(int(row.get("success", 0)) for row in rows)
            adv_correct = sum(int(row.get("adv_pred", -1)) == int(row.get("label", -2)) for row in rows)
            frame_l0_values = [float(row.get("frame_l0", 0.0)) for row in rows]
            moved_spike_values = [float(row.get("moved_spikes", 0.0)) for row in rows]
            l1_shift_values = [float(row.get("l1_shift", 0.0)) for row in rows]
            saved_result = _read_result(json_path)
            if (
                saved_result is not None
                and saved_result.attacked >= max_attacked
                and (activity is None or activity.is_complete(saved_result.attacked))
            ):
                return saved_result
            tqdm.write(f"resuming retiming attack from {attacked}/{max_attacked} saved samples")

    attack = SpikeRetimingAttack(
        model,
        budget_type=budget_type,
        budget_value=budget_value,
        max_shift=max_shift,
        steps=steps,
        alpha_phi=alpha_phi,
        temperature=temperature,
        lambda_occupancy=lambda_occupancy,
        lambda_budget=lambda_budget,
        random_start=random_start,
        targeted=targeted,
        target_label=target_label,
    )

    saved_attacked = attacked
    eligible_seen = 0
    pbar = tqdm(loader, desc="spike retiming attack", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.no_grad():
            clean_pred = model(x).argmax(dim=1)

        correct_indices = (clean_pred == y).nonzero(as_tuple=False).flatten()
        if targeted:
            if target_label is None:
                raise ValueError("target_label is required for targeted retiming attacks")
            correct_indices = correct_indices[y[correct_indices] != int(target_label)]
        for idx in correct_indices.tolist():
            eligible_seen += 1
            if eligible_seen <= saved_attacked:
                if activity is not None and (activity.needs_sample(eligible_seen) or random_start):
                    sample = x[idx : idx + 1]
                    label = y[idx : idx + 1]
                    adv, displacement = attack(sample, label)
                    with torch.no_grad():
                        replay_adv_id = int(model(adv).argmax(dim=1).item())
                    saved_row = rows[eligible_seen - 1]
                    activity.record(
                        eligible_seen,
                        sample,
                        adv,
                        displacement,
                        label=int(label.item()),
                        clean_pred=int(clean_pred[idx].item()),
                        adv_pred=replay_adv_id,
                        success=bool(int(saved_row.get("success", 0))),
                    )
                continue
            if attacked >= max_attacked:
                break
            sample = x[idx : idx + 1]
            label = y[idx : idx + 1]
            clean_id = int(clean_pred[idx].item())
            adv, displacement = attack(sample, label)
            with torch.no_grad():
                adv_logits = model(adv)
                adv_pred = adv_logits.argmax(dim=1)
            adv_id = int(adv_pred.item())
            if targeted:
                target_id = int(target_label if target_label is not None else label.item())
                is_success = adv_id == target_id
            else:
                target_id = -1
                is_success = adv_id != int(label.item())
            attacked += 1
            success += int(is_success)
            adv_correct += int(adv_id == int(label.item()))
            frame_l0 = float((adv != sample).sum().item())
            moved_spikes = float((displacement != 0).sum().item())
            l1_shift = float(displacement.abs().sum().item())
            frame_l0_values.append(frame_l0)
            moved_spike_values.append(moved_spikes)
            l1_shift_values.append(l1_shift)
            rows.append(
                {
                    "sample": attacked,
                    "budget_type": budget_type,
                    "budget_value": int(budget_value),
                    "max_shift": int(max_shift),
                    "label": int(label.item()),
                    "clean_pred": clean_id,
                    "adv_pred": adv_id,
                    "target_label": target_id,
                    "success": int(is_success),
                    "frame_l0": frame_l0,
                    "moved_spikes": moved_spikes,
                    "l1_shift": l1_shift,
                }
            )
            if activity is not None:
                activity.record(
                    attacked,
                    sample,
                    adv,
                    displacement,
                    label=int(label.item()),
                    clean_pred=clean_id,
                    adv_pred=adv_id,
                    success=is_success,
                )
            result = _build_result(
                clean_correct=clean_correct,
                clean_total=clean_total,
                attacked=attacked,
                success=success,
                adv_correct=adv_correct,
                frame_l0_values=frame_l0_values,
                moved_spike_values=moved_spike_values,
                l1_shift_values=l1_shift_values,
                budget_type=budget_type,
                budget_value=int(budget_value),
                max_shift=int(max_shift),
                steps=resolved_steps,
            )
            _write_rows(csv_path, rows)
            _write_result(json_path, result)
            pbar.set_postfix(attacked=attacked, fooling_rate=success / max(attacked, 1))
        if attacked >= max_attacked and (activity is None or activity.is_complete(attacked)):
            break

    result = _build_result(
        clean_correct=clean_correct,
        clean_total=clean_total,
        attacked=attacked,
        success=success,
        adv_correct=adv_correct,
        frame_l0_values=frame_l0_values,
        moved_spike_values=moved_spike_values,
        l1_shift_values=l1_shift_values,
        budget_type=budget_type,
        budget_value=int(budget_value),
        max_shift=int(max_shift),
        steps=resolved_steps,
    )
    _write_rows(csv_path, rows)
    _write_result(json_path, result)
    if activity is not None:
        activity.finalize(attacked)
    return result


def _normalize_budget_type(budget_type: str) -> BudgetType:
    normalized = budget_type.lower().replace("∞", "inf")
    if normalized in {"binf", "b_inf", "b-infinity", "b_infinity"}:
        return "binf"
    if normalized in {"b1", "l1"}:
        return "b1"
    if normalized in {"b0", "l0"}:
        return "b0"
    raise ValueError(f"Unknown retiming budget_type {budget_type!r}; expected binf, b1, or b0")


def _result_stem(budget_type: str, budget_value: int, max_shift: int, steps: int, max_attacked: int) -> str:
    return f"spike_retiming_attack_{IMPLEMENTATION_TAG}_{budget_type}{budget_value}_D{max_shift}_steps{steps}_n{max_attacked}"


def _clean_accuracy_counts(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[int, int]:
    total = 0
    correct = 0
    for x, y in tqdm(loader, desc="clean accuracy", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.no_grad():
            prediction = model(x).argmax(dim=1)
        total += y.numel()
        correct += int((prediction == y).sum().item())
    return total, correct


def _model_neuron_type(model: nn.Module) -> str:
    for module in model.modules():
        cfg = getattr(module, "cfg", None)
        if cfg is not None and hasattr(cfg, "kind"):
            return str(cfg.kind)
    return "unknown"


def _build_result(
    *,
    clean_correct: int,
    clean_total: int,
    attacked: int,
    success: int,
    adv_correct: int,
    frame_l0_values: list[float],
    moved_spike_values: list[float],
    l1_shift_values: list[float],
    budget_type: str,
    budget_value: int,
    max_shift: int,
    steps: int,
) -> RetimingAttackResult:
    return RetimingAttackResult(
        clean_accuracy=clean_correct / max(clean_total, 1),
        attacked=attacked,
        success=success,
        fooling_rate=success / max(attacked, 1),
        adversarial_accuracy=adv_correct / max(attacked, 1),
        mean_frame_l0=float(sum(frame_l0_values) / max(len(frame_l0_values), 1)),
        mean_moved_spikes=float(sum(moved_spike_values) / max(len(moved_spike_values), 1)),
        mean_l1_shift=float(sum(l1_shift_values) / max(len(l1_shift_values), 1)),
        budget_type=budget_type,
        budget_value=int(budget_value),
        max_shift=int(max_shift),
        steps=steps,
    )


def _read_result(path: Path) -> RetimingAttackResult | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    fields = RetimingAttackResult.__dataclass_fields__
    if not all(field in data for field in fields):
        return None
    return RetimingAttackResult(**{field: data[field] for field in fields})


def _write_result(path: Path, result: RetimingAttackResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(result.__dict__, f, indent=2)
        f.write("\n")
    tmp_path.replace(path)


def _read_rows(path: Path) -> list[RetimingRow]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _as_time_major(x: torch.Tensor, t_steps: int) -> torch.Tensor:
    if x.ndim < 3:
        raise ValueError(f"Expected temporal tensor [B,T,...] or [T,B,...], got {tuple(x.shape)}")
    if x.shape[0] == t_steps:
        return x
    if x.shape[1] == t_steps:
        return x.transpose(0, 1).contiguous()
    raise ValueError(f"Could not infer time dimension from shape {tuple(x.shape)} and T={t_steps}")


def _restore_layout(x_time_major: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if reference.shape == x_time_major.shape:
        return x_time_major
    return x_time_major.transpose(0, 1).contiguous()


def _soft_shift_target(x: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    return torch.einsum("s...,s...t->t...", x, pi)


def _soft_shift_offsets(x: torch.Tensor, pi: torch.Tensor, max_shift: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for k, shift in enumerate(range(-max_shift, max_shift + 1)):
        mass = pi[..., k] * x
        rolled = torch.roll(mass, shifts=shift, dims=0)
        if shift > 0:
            rolled[:shift] = 0
        elif shift < 0:
            rolled[shift:] = 0
        out += rolled
    return out


def _occupancy_penalty(x: torch.Tensor, pi: torch.Tensor, max_shift: int | None) -> torch.Tensor:
    src = (x > 0).to(x.dtype)
    if max_shift is None:
        occupancy = _soft_shift_target(src, pi)
    else:
        occupancy = _soft_shift_offsets(src, pi, max_shift)
    overflow = (occupancy - 1.0).clamp_min(0.0)
    return (overflow * overflow).mean()


def _budget_penalty_target(
    x: torch.Tensor,
    pi: torch.Tensor,
    budget_type: BudgetType,
    budget_value: int,
) -> torch.Tensor:
    if budget_type == "binf":
        return x.new_zeros(())
    t_steps = x.shape[0]
    src = (x > 0).to(x.dtype)
    src_t = torch.arange(t_steps, dtype=x.dtype, device=x.device).view(t_steps, 1)
    dst_t = torch.arange(t_steps, dtype=x.dtype, device=x.device).view(1, t_steps)
    if budget_type == "b1":
        cost_shape = (t_steps, *([1] * (x.ndim - 1)), t_steps)
        cost = (dst_t - src_t).abs().view(cost_shape)
        expected_by_batch = (src.unsqueeze(-1) * pi * cost).sum(
            dim=tuple(dim for dim in range(pi.ndim) if dim != 1)
        )
    else:
        stay_prob = pi.diagonal(dim1=0, dim2=-1).movedim(-1, 0)
        expected_by_batch = (src * (1.0 - stay_prob)).sum(
            dim=tuple(dim for dim in range(x.ndim) if dim != 1)
        )
    scale = max(float(budget_value), 1.0)
    return (expected_by_batch - float(budget_value)).clamp_min(0.0).mean() / scale


@torch.no_grad()
def _project_global_budget(
    x: torch.Tensor, pi: torch.Tensor, budget_type: BudgetType, budget_value: int
) -> tuple[torch.Tensor, torch.Tensor]:
    t_steps = x.shape[0]
    flat = x.reshape(t_steps, -1)
    pi_flat = pi.reshape(t_steps, -1, t_steps)
    active = (flat != 0).any(dim=0).nonzero(as_tuple=False).flatten()
    if active.numel() == 0 or budget_value <= 0:
        return x.clone(), torch.zeros_like(x, dtype=torch.int16)

    values = flat[:, active]
    probabilities = pi_flat[:, active]
    has_src = values > 0
    source_pairs = torch.nonzero(has_src, as_tuple=False)
    source_t = source_pairs[:, 0].unsqueeze(1).expand(-1, t_steps)
    line = source_pairs[:, 1].unsqueeze(1).expand(-1, t_steps)
    target_t = torch.arange(t_steps, device=x.device).unsqueeze(0).expand_as(source_t)
    moving = target_t != source_t
    source_t = source_t[moving]
    line = line[moving]
    target_t = target_t[moving]
    distance = (target_t - source_t).abs()
    scores = probabilities[source_t, line, target_t]
    key = scores + scores.new_tensor(1e-6) * (t_steps - 1 - distance).to(scores.dtype)
    order = torch.argsort(key, descending=True)
    source_t, line, target_t, distance = (
        source_t[order], line[order], target_t[order], distance[order]
    )

    adv = torch.zeros_like(values)
    displacement = torch.zeros_like(values, dtype=torch.int16)
    occupied = torch.zeros(values.shape[1], t_steps, dtype=torch.bool, device=x.device)
    reserved = has_src.transpose(0, 1).clone()
    moved = torch.zeros_like(reserved)
    remaining = int(max(0, budget_value))
    for candidate in range(source_t.numel()):
        if remaining <= 0:
            break
        src = int(source_t[candidate])
        col = int(line[candidate])
        dst = int(target_t[candidate])
        cost = int(distance[candidate]) if budget_type == "b1" else 1
        if moved[col, src] or occupied[col, dst] or reserved[col, dst]:
            continue
        # This early stop is intentional and matches the reference L1 projector.
        if cost > remaining:
            break
        adv[dst, col] = values[src, col]
        occupied[col, dst] = True
        reserved[col, src] = False
        moved[col, src] = True
        displacement[src, col] = dst - src
        remaining -= cost

    stay_src, stay_line = torch.nonzero(has_src & ~moved.transpose(0, 1), as_tuple=True)
    adv[stay_src, stay_line] = values[stay_src, stay_line]
    out = torch.zeros_like(flat)
    disp_out = torch.zeros_like(flat, dtype=torch.int16)
    out[:, active] = adv
    disp_out[:, active] = displacement
    return out.reshape_as(x), disp_out.reshape_as(x)


@torch.no_grad()
def _project_offsets_relaxed(
    x: torch.Tensor, pi: torch.Tensor, max_shift: int
) -> tuple[torch.Tensor, torch.Tensor]:
    t_steps = x.shape[0]
    flat = x.reshape(t_steps, -1)
    pi_flat = pi.reshape(t_steps, -1, 2 * max_shift + 1)
    active = (flat != 0).any(dim=0).nonzero(as_tuple=False).flatten()
    if active.numel() == 0:
        return torch.zeros_like(x), torch.zeros_like(x, dtype=torch.int16)
    values, probabilities = flat[:, active], pi_flat[:, active]
    source = values > 0
    best_probability, best_k = probabilities.max(dim=-1)
    best_score = torch.full_like(values, torch.finfo(values.dtype).min)
    best_value = torch.zeros_like(values)
    selected_k = torch.zeros_like(best_k)
    for k, shift in enumerate(range(-max_shift, max_shift + 1)):
        chosen = (best_k == k) & source
        score = torch.where(chosen, best_probability, 0.0)
        value = torch.where(chosen, values, 0.0)
        score = torch.roll(score, shift, 0)
        value = torch.roll(value, shift, 0)
        if shift > 0:
            score[:shift] = 0; value[:shift] = 0
        elif shift < 0:
            score[shift:] = 0; value[shift:] = 0
        if shift != 0:
            score = score * (~source)
            value = value * (~source)
        take = score > best_score
        best_score = torch.where(take, score, best_score)
        best_value = torch.where(take, value, best_value)
        selected_k = torch.where(take, k, selected_k)

    used_source = torch.zeros_like(source)
    displacement = torch.zeros_like(values, dtype=torch.int16)
    for k, shift in enumerate(range(-max_shift, max_shift + 1)):
        selected_target = (selected_k == k) & (best_score > 0)
        selected_source = torch.roll(selected_target, -shift, 0)
        if shift > 0:
            selected_source[-shift:] = False
        elif shift < 0:
            selected_source[:-shift] = False
        selected_source &= (best_k == k) & source
        used_source |= selected_source
        displacement[selected_source] = shift
    adv = best_value + torch.where(~used_source, values, 0.0)
    out = torch.zeros_like(flat)
    disp_out = torch.zeros_like(flat, dtype=torch.int16)
    out[:, active], disp_out[:, active] = adv, displacement
    return out.reshape_as(x), disp_out.reshape_as(x)


@torch.no_grad()
def _project_offsets_strict(
    x: torch.Tensor, pi: torch.Tensor, max_shift: int
) -> tuple[torch.Tensor, torch.Tensor]:
    t_steps = x.shape[0]
    flat = x.reshape(t_steps, -1)
    pi_flat = pi.reshape(t_steps, -1, 2 * max_shift + 1)
    active = (flat != 0).any(dim=0).nonzero(as_tuple=False).flatten()
    if active.numel() == 0:
        return torch.zeros_like(x), torch.zeros_like(x, dtype=torch.int16)
    values, probabilities = flat[:, active], pi_flat[:, active]
    source = values > 0
    unplaced = source.clone()
    reserved = source.clone()
    occupied = torch.zeros_like(source)
    adv = torch.zeros_like(values)
    displacement = torch.zeros_like(values, dtype=torch.int16)
    neg_inf = torch.finfo(values.dtype).min
    while unplaced.any():
        best_score = torch.full_like(values, neg_inf)
        best_k = torch.zeros_like(values, dtype=torch.long)
        for k, shift in enumerate(range(-max_shift, max_shift + 1)):
            allowed_target = (~occupied) & ((~reserved) | (shift == 0))
            allowed_source = torch.roll(allowed_target, -shift, 0)
            if shift > 0:
                allowed_source[-shift:] = False
            elif shift < 0:
                allowed_source[:-shift] = False
            allowed_source &= unplaced
            score = torch.where(allowed_source, probabilities[..., k], neg_inf)
            take = score > best_score
            best_score = torch.where(take, score, best_score)
            best_k = torch.where(take, k, best_k)
        if (best_score == neg_inf).all():
            adv += values * unplaced.to(values.dtype)
            break
        selected = torch.where(unplaced, best_score, neg_inf).reshape(-1).argmax()
        src = int(selected // values.shape[1])
        col = int(selected % values.shape[1])
        shift = int(best_k[src, col]) - max_shift
        dst = src + shift
        if not (0 <= dst < t_steps and not occupied[dst, col] and (not reserved[dst, col] or shift == 0)):
            dst = src
            for radius in range(1, max_shift + 1):
                options = (src - radius, src + radius)
                found = next((candidate for candidate in options if 0 <= candidate < t_steps and not occupied[candidate, col] and not reserved[candidate, col]), None)
                if found is not None:
                    dst = found
                    break
        adv[dst, col] = values[src, col]
        occupied[dst, col] = True
        reserved[src, col] = False
        unplaced[src, col] = False
        displacement[src, col] = dst - src
    out = torch.zeros_like(flat)
    disp_out = torch.zeros_like(flat, dtype=torch.int16)
    out[:, active], disp_out[:, active] = adv, displacement
    return out.reshape_as(x), disp_out.reshape_as(x)


def _write_rows(path: Path, rows: list[RetimingRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    if not rows:
        tmp_path.write_text("", encoding="utf-8")
        tmp_path.replace(path)
        return
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)
