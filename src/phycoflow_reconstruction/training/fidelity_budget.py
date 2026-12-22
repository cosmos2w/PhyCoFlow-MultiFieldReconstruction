"""Pooled endpoint fidelity budgets and external policy update math."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .gradient_balance import _assign_flat_gradient, _flat_gradient
from .gradients import stable_clip_grad_norm_
from .multitask import OuterAggregator, batched_family_gradients


def field_error_sums(prediction: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Pool masked squared errors and counts over all leading dimensions, in field order."""
    if not all(isinstance(value, Tensor) for value in (prediction, target, mask)):
        raise TypeError("prediction, target, and mask must be tensors")
    if prediction.ndim < 2 or prediction.shape[-1] < 1:
        raise ValueError("prediction must have sample/query dimensions and a nonempty field dimension")
    if any(not (value.is_floating_point() or value.is_complex()) for value in (prediction, target)):
        raise TypeError("prediction and target must have floating or complex dtypes")
    if prediction.device != target.device or mask.device != prediction.device:
        raise ValueError("prediction, target, and mask must share a device")
    try:
        target = torch.broadcast_to(target, prediction.shape)
    except RuntimeError as error:
        raise ValueError("target must broadcast to prediction shape") from error

    if mask.ndim == prediction.ndim and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    try:
        mask = torch.broadcast_to(mask, prediction.shape[:-1]).unsqueeze(-1)
    except RuntimeError:
        try:
            mask = torch.broadcast_to(mask, prediction.shape)
        except RuntimeError as error:
            raise ValueError("mask must broadcast to query positions or prediction fields") from error
    if mask.is_complex():
        raise TypeError("mask must be real-valued")
    if mask.is_floating_point() and not bool(torch.isfinite(mask.detach()).all()):
        raise FloatingPointError("mask contains non-finite values")
    if mask.dtype != torch.bool and bool(((mask != 0) & (mask != 1)).any()):
        raise ValueError("mask must contain only boolean or zero/one values")

    valid = torch.broadcast_to(mask.to(dtype=torch.bool), prediction.shape)
    # Mask before nonlinear arithmetic so invalid padding cannot produce a
    # zero-times-NaN derivative during the model backward.
    difference = torch.where(valid, prediction - target.detach(), torch.zeros_like(prediction))
    error = difference.abs().square() if difference.is_complex() else difference.square()
    dimensions = tuple(range(prediction.ndim - 1))
    return (
        error.to(torch.float64).sum(dim=dimensions),
        valid.to(torch.float64).sum(dim=dimensions),
    )


def field_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Return pooled masked MSE per field; inputs are already in model units."""
    sums, counts = field_error_sums(prediction, target, mask)
    if bool((counts <= 0).any()):
        raise ValueError("every field must have at least one valid endpoint reference")
    risks = sums / counts
    if not bool(torch.isfinite(risks.detach()).all()):
        raise FloatingPointError("field endpoint risk is non-finite")
    return risks


def reduce_primary(primary: Tensor | Mapping[str, Tensor]) -> Tensor:
    """Explicitly sum the scalarized family mapping for an external policy."""
    values = list(primary.values()) if isinstance(primary, Mapping) else [primary]
    if not values:
        raise ValueError("primary objective must not be empty")
    for value in values:
        if not isinstance(value, Tensor) or value.numel() != 1 or not value.is_floating_point():
            raise TypeError("primary objectives must be real scalar tensors")
    if not _all_finite(values):
        raise FloatingPointError("primary objective is non-finite")
    result = sum((value.reshape(()) for value in values), values[0].new_zeros(()))
    return result


def extended_log_barrier(violation: Tensor, t: float) -> Tensor:
    """Finite extended-log-barrier value with a safe logarithm on inactive branches."""
    if not math.isfinite(float(t)) or t <= 0 or not violation.is_floating_point():
        raise ValueError("barrier requires a real tensor and finite t > 0")
    boundary = -1.0 / (float(t) * float(t))
    logarithmic = violation <= boundary
    argument = torch.where(logarithmic, -violation, torch.ones_like(violation))
    log_value = -torch.log(argument) / t
    linear_value = t * violation + (2.0 * math.log(t) + 1.0) / t
    return torch.where(logarithmic, log_value, linear_value)


def extended_log_barrier_derivative(violation: Tensor, t: float) -> Tensor:
    """Derivative of the extended-log-barrier with respect to each violation."""
    boundary = -1.0 / (float(t) * float(t))
    logarithmic = violation <= boundary
    safe_violation = torch.where(logarithmic, violation, -torch.ones_like(violation))
    return torch.where(logarithmic, -1.0 / (t * safe_violation), torch.full_like(violation, t))


def barrier_schedule(
    completed_updates: int,
    *,
    t_initial: float = 1.0,
    growth_factor: float = 1.1,
    update_interval: int = 100,
    t_max: float = 100.0,
) -> float:
    """Capped update-based continuation schedule, safe even for huge update counts."""
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (completed_updates, update_interval)):
        raise TypeError("completed_updates and update_interval must be integers")
    if completed_updates < 0 or update_interval < 1 or growth_factor < 1:
        raise ValueError("invalid barrier schedule settings")
    if not all(math.isfinite(float(value)) for value in (t_initial, growth_factor, t_max)):
        raise ValueError("barrier schedule settings must be finite")
    if t_initial <= 0 or t_max < t_initial:
        raise ValueError("barrier schedule requires 0 < t_initial <= t_max")
    intervals = completed_updates // update_interval
    if t_initial == t_max or growth_factor == 1:
        return min(t_initial, t_max)
    log_initial, log_growth, log_max = math.log(t_initial), math.log(growth_factor), math.log(t_max)
    if intervals >= (log_max - log_initial) / log_growth:
        return t_max
    return math.exp(log_initial + intervals * log_growth)


@dataclass(frozen=True)
class FidelityBudget:
    """Fixed SOURCE risks, per-field limits, and objective scale needed for recovery."""

    field_names: tuple[str, ...]
    reference_risks: tuple[float, ...]
    denominators: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    relative_increase: float | tuple[float, ...]
    absolute_allowance: float | tuple[float, ...]
    denominator_floor: float | tuple[float, ...]
    denominator_floor_activated: tuple[bool, ...]
    c0: float
    objective_scale: float
    objective_floor_activated: bool
    field_units_squared: tuple[str, ...] | None = None

    @classmethod
    def from_reference(
        cls,
        field_names: Sequence[str],
        reference_risks: Tensor | Sequence[float],
        c0: Tensor | float,
        *,
        relative_increase: float | Sequence[float] = 0.05,
        absolute_allowance: float | Sequence[float] = 0.0,
        denominator_floor: float | Sequence[float] = 1.0e-8,
        field_units_squared: Sequence[str] | None = None,
    ) -> FidelityBudget:
        names = tuple(field_names)
        values = torch.as_tensor(reference_risks, dtype=torch.float64).detach().cpu().reshape(-1)
        c0_value = float(c0.detach().cpu()) if isinstance(c0, Tensor) else float(c0)
        if not names or len(set(names)) != len(names) or values.numel() != len(names):
            raise ValueError("field names and reference risks must have matching nonempty order")
        if any(not isinstance(name, str) or not name for name in names) or not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
            raise ValueError("reference risks and field names must be valid")
        def parameter(value, *, positive=False):
            vector = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
            scalar = vector.ndim == 0
            if scalar:
                vector = vector.repeat(len(names))
            if (vector.ndim != 1 or vector.numel() != len(names)
                    or not bool(torch.isfinite(vector).all())
                    or bool((vector <= 0 if positive else vector < 0).any())):
                raise ValueError("budget settings must be finite scalar or ordered per-field values")
            ordered = tuple(float(item) for item in vector)
            return (ordered[0] if scalar else ordered), ordered

        epsilon, epsilons = parameter(relative_increase)
        delta, deltas = parameter(absolute_allowance)
        floor, floors = parameter(denominator_floor, positive=True)
        units = None if field_units_squared is None else tuple(field_units_squared)
        if units is not None and (len(units) != len(names) or any(not isinstance(unit, str) or not unit for unit in units)):
            raise ValueError("field_units_squared must contain one nonempty unit per ordered field")
        if not math.isfinite(c0_value) or c0_value < 0:
            raise ValueError("budget settings and C0 must be finite and non-negative; floor must be positive")
        references = tuple(float(value) for value in values)
        denominators = tuple(max(value, field_floor) for value, field_floor in zip(references, floors))
        # The scaling floor never appears in the accepted upper bound.
        bounds = tuple((1.0 + eps) * value + allowance for value, eps, allowance in zip(references, epsilons, deltas))
        if not all(math.isfinite(value) for value in (*denominators, *bounds)):
            raise ValueError("derived fidelity bounds must be finite")
        return cls(
            names,
            references,
            denominators,
            bounds,
            epsilon,
            delta,
            floor,
            tuple(value < field_floor for value, field_floor in zip(references, floors)),
            c0_value,
            max(c0_value, 1.0e-8),
            c0_value < 1.0e-8,
            units,
        )

    def violations(self, risks: Tensor) -> Tensor:
        if risks.numel() != len(self.field_names) or not risks.is_floating_point() or risks.is_complex():
            raise ValueError("risks must be a real floating vector matching field_names")
        risks = risks.reshape(-1).to(dtype=torch.float64)
        if not bool(torch.isfinite(risks.detach()).all()):
            raise FloatingPointError("field endpoint risk is non-finite")
        if bool((risks.detach() < 0).any()):
            raise ValueError("field endpoint risks must be non-negative")
        return (risks - risks.new_tensor(self.upper_bounds)) / risks.new_tensor(self.denominators)

    def state_dict(self) -> dict[str, Any]:
        state = {
            "version": 1,
            "field_names": list(self.field_names),
            "reference_risks": list(self.reference_risks),
            "denominators": list(self.denominators),
            "upper_bounds": list(self.upper_bounds),
            "relative_increase": list(self.relative_increase) if isinstance(self.relative_increase, tuple) else self.relative_increase,
            "absolute_allowance": list(self.absolute_allowance) if isinstance(self.absolute_allowance, tuple) else self.absolute_allowance,
            "denominator_floor": list(self.denominator_floor) if isinstance(self.denominator_floor, tuple) else self.denominator_floor,
            "denominator_floor_activated": list(self.denominator_floor_activated),
            "c0": self.c0,
            "objective_scale": self.objective_scale,
            "objective_floor_activated": self.objective_floor_activated,
        }
        if self.field_units_squared is not None:
            state["field_units_squared"] = list(self.field_units_squared)
        return state

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> FidelityBudget:
        if state.get("version") != 1:
            raise ValueError("unsupported fidelity budget checkpoint state")
        reference = cls.from_reference(
            state["field_names"], state["reference_risks"], state["c0"],
            relative_increase=state["relative_increase"],
            absolute_allowance=state["absolute_allowance"],
            denominator_floor=state["denominator_floor"],
            field_units_squared=state.get("field_units_squared"),
        )
        if reference.state_dict() != dict(state):
            raise ValueError("fidelity budget checkpoint contains inconsistent derived values")
        return reference


@dataclass(frozen=True)
class MeanRiskDifferenceBudget:
    """Signed mean-risk constraint with independently declared risk scales."""

    field_names: tuple[str, ...]
    reference_risks: tuple[float, ...]
    absolute_allowance: tuple[float, ...]
    risk_scales: tuple[float, ...]
    objective_scale: float

    @classmethod
    def from_reference(cls, field_names, reference_risks, absolute_allowance, risk_scales, objective_scale=1.0):
        names = tuple(field_names)
        vectors = [torch.as_tensor(x, dtype=torch.float64).reshape(-1) for x in (reference_risks, absolute_allowance, risk_scales)]
        if not names or len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("unique nonempty field names required")
        if any(v.numel() != len(names) or not bool(torch.isfinite(v).all()) for v in vectors):
            raise ValueError("finite reference, allowance and scale per field required")
        if bool((vectors[1] < 0).any()) or bool((vectors[2] <= 0).any()):
            raise ValueError("allowances must be nonnegative and risk scales positive")
        if not math.isfinite(float(objective_scale)) or float(objective_scale) <= 0:
            raise ValueError("objective scale must be positive and finite")
        return cls(names, *(tuple(float(x) for x in v) for v in vectors), float(objective_scale))

    @property
    def upper_bounds(self):
        return tuple(a + b for a, b in zip(self.reference_risks, self.absolute_allowance))

    @property
    def denominator_floor_activated(self):
        return (False,) * len(self.field_names)

    @property
    def objective_floor_activated(self):
        return False

    def violations(self, risks: Tensor) -> Tensor:
        if not risks.is_floating_point() or risks.is_complex() or risks.numel() != len(self.field_names):
            raise ValueError("signed risks must match field names")
        risks = risks.reshape(-1).to(torch.float64)
        if not bool(torch.isfinite(risks.detach()).all()):
            raise FloatingPointError("signed mean risk is non-finite")
        return (risks - risks.new_tensor(self.reference_risks) - risks.new_tensor(self.absolute_allowance)) / risks.new_tensor(self.risk_scales)

    def state_dict(self) -> dict[str, Any]:
        return {"version": 1, "kind": "mean_risk_difference", "field_names": list(self.field_names), "reference_risks": list(self.reference_risks), "absolute_allowance": list(self.absolute_allowance), "risk_scales": list(self.risk_scales), "objective_scale": self.objective_scale}

    @classmethod
    def from_state_dict(cls, state):
        if state.get("version") != 1 or state.get("kind") != "mean_risk_difference":
            raise ValueError("invalid mean-risk budget checkpoint")
        value = cls.from_reference(state["field_names"], state["reference_risks"], state["absolute_allowance"], state["risk_scales"], state["objective_scale"])
        if value.state_dict() != dict(state):
            raise ValueError("inconsistent mean-risk budget checkpoint")
        return value


def _budget_from_state(state):
    if state.get("kind") == "mean_risk_difference":
        return MeanRiskDifferenceBudget.from_state_dict(state)
    return FidelityBudget.from_state_dict(state)


class ExternalPolicy:
    """Build one external objective and apply one model backward/optimizer step."""

    def __init__(
        self, settings: Mapping[str, Any], reference: FidelityBudget | Mapping[str, Any], device: torch.device | str,
        *, model_lr_warmup_epochs: float | None = None,
    ) -> None:
        self.settings = dict(settings)
        self.method = self.settings["method"]
        if self.method not in {"lagrangian", "rectify", "extended_log_barrier"}:
            raise ValueError("unknown external policy method")
        self.reference = reference if isinstance(reference, (FidelityBudget, MeanRiskDifferenceBudget)) else _budget_from_state(reference)
        self.device = torch.device(device)
        self.completed_updates = 0
        if self.settings.get("vector_reduction", "sum") != "sum" or self.settings.get("objective_scale", "source_mean") != "source_mean":
            raise ValueError("external policy requires vector_reduction=sum and objective_scale=source_mean")
        self._multiplier = self._constraint = self._dual_optimizer = None
        self._constraint_state_type = None
        self._barrier_settings = None
        self._penalty_interval_updates = 1
        self._pi = None
        self._pi_z = None
        self._control_schedule = None
        lagrangian = self.settings.get("lagrangian", {})
        self.paired_source_control = lagrangian.get("control_reference") == "paired_source"
        self._pi_filter_kind = (
            "normalized_paired_source_risk_drift_v1" if self.paired_source_control
            else "normalized_measured_risk_drift_v1"
        )
        schedule = lagrangian.get("control_schedule") if isinstance(lagrangian, Mapping) else None
        if self.paired_source_control and (
            self.method != "lagrangian"
            or not isinstance(self.reference, FidelityBudget)
            or lagrangian.get("epoch_calibrated_pi") is None
        ):
            raise ValueError("paired SOURCE feedback requires a member-MSE budget and epoch-calibrated PI")
        allowance_fraction = lagrangian.get("control_allowance_fraction", 1.0)
        if ("control_allowance_fraction" in lagrangian and not self.paired_source_control
                or isinstance(allowance_fraction, bool) or not isinstance(allowance_fraction, (int, float))
                or not 0.0 < allowance_fraction <= 1.0):
            raise ValueError("control_allowance_fraction must be in (0, 1] and requires paired SOURCE feedback")
        self._control_allowance_fraction = float(allowance_fraction)
        field_fractions = lagrangian.get("field_control_allowance_fractions", {})
        if (not isinstance(field_fractions, Mapping)
                or (field_fractions and not self.paired_source_control)
                or set(field_fractions) - set(self.reference.field_names)
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not 0.0 < value <= 1.0 for value in field_fractions.values())):
            raise ValueError("field_control_allowance_fractions requires paired SOURCE and known fractions in (0, 1]")
        self._field_control_allowance_fractions = (
            tuple(float(field_fractions.get(field, allowance_fraction)) for field in self.reference.field_names)
            if field_fractions else None
        )
        if (isinstance(lagrangian, Mapping) and "control_release_epochs" in lagrangian
                and schedule != "epoch_smoothstep"):
            raise ValueError("control_release_epochs requires fidelity control_schedule=epoch_smoothstep")
        if schedule is not None:
            if self.method != "lagrangian" or schedule not in ("lr_warmup_smoothstep", "epoch_smoothstep"):
                raise ValueError("unsupported fidelity control schedule")
            if not isinstance(self.reference, FidelityBudget) or lagrangian.get("epoch_calibrated_pi") is None:
                raise ValueError("fidelity control schedule requires a member-MSE budget and epoch-calibrated PI")
            if schedule == "lr_warmup_smoothstep":
                horizon = model_lr_warmup_epochs
                key = "warmup_epochs"
                message = "fidelity control schedule requires positive resolved LR warmup epochs"
            else:
                horizon = lagrangian.get("control_release_epochs")
                key = "release_epochs"
                message = "epoch_smoothstep requires positive finite control_release_epochs"
            if isinstance(horizon, bool) or not isinstance(horizon, (int, float)):
                raise ValueError(message)
            try:
                horizon = float(horizon)
            except OverflowError as error:
                raise ValueError(message) from error
            if not math.isfinite(horizon) or horizon <= 0:
                raise ValueError(message)
            self._control_schedule = {"kind": schedule, key: horizon}
        self._pi_uses_measured_drift = self._control_schedule is not None or self.paired_source_control
        if self.method == "lagrangian":
            self._init_lagrangian()
        elif self.method == "extended_log_barrier":
            self._barrier_settings = {
                "t_initial": float(self.settings.get("extended_log_barrier", {}).get("t_initial", 1.0)),
                "growth_factor": float(self.settings.get("extended_log_barrier", {}).get("growth_factor", 1.1)),
                "update_interval": int(self.settings.get("extended_log_barrier", {}).get("update_interval", 100)),
                "t_max": float(self.settings.get("extended_log_barrier", {}).get("t_max", 100.0)),
            }
            barrier_schedule(0, **self._barrier_settings)

    def _init_lagrangian(self) -> None:
        try:
            from cooper.constraints import Constraint, ConstraintState
            from cooper.formulations import Lagrangian
            from cooper.multipliers import DenseMultiplier
            from cooper.utils import ConstraintType
        except ImportError as error:
            raise ImportError("lagrangian policy requires cooper-optim==1.0.1; install posttrain_constraints") from error
        dual_lr = float(self.settings.get("lagrangian", {}).get("dual_lr", 0.01))
        if not math.isfinite(dual_lr) or dual_lr <= 0:
            raise ValueError("lagrangian dual_lr must be finite and positive")
        settings = self.settings.get("lagrangian", {})
        interval = settings.get("penalty_interval_updates", 1)
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("lagrangian penalty_interval_updates must be a positive integer")
        self._penalty_interval_updates = interval
        pi = settings.get("epoch_calibrated_pi")
        if pi is not None:
            required = {"gamma", "tau_epochs", "horizon_epochs", "steps_per_epoch"}
            if not isinstance(pi, Mapping) or not required <= set(pi) or set(pi) - required - {"field_gain_multipliers"}:
                raise ValueError("epoch_calibrated_pi requires gamma, tau_epochs, horizon_epochs and steps_per_epoch")
            gamma, tau, horizon = (float(pi[k]) for k in ("gamma", "tau_epochs", "horizon_epochs"))
            steps = pi["steps_per_epoch"]
            if not all(math.isfinite(x) for x in (gamma, tau, horizon)) or gamma < 0 or tau <= 0 or horizon <= 0 or isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or interval != 1:
                raise ValueError("invalid epoch_calibrated_pi parameters or penalty interval")
            self._pi = dict(pi)
            field_gains = pi.get("field_gain_multipliers", {})
            if not isinstance(field_gains, Mapping) or set(field_gains) - set(self.reference.field_names):
                raise ValueError("PI field gain multipliers must name fields in the fidelity reference")
            if any(
                isinstance(gain, bool) or not isinstance(gain, (int, float))
                or not math.isfinite(gain) or gain <= 0 for gain in field_gains.values()
            ):
                raise ValueError("PI field gain multipliers must be positive finite numbers")
            self._pi_field_gains = (
                torch.tensor(
                    [field_gains.get(field, 1.0) for field in self.reference.field_names],
                    dtype=torch.float64, device=self.device,
                )
                if field_gains else None
            )
            source = torch.tensor(self.reference.reference_risks, dtype=torch.float64, device=self.device)
            self._pi_z = (torch.zeros_like(source) if self._pi_uses_measured_drift
                          else self.reference.violations(source).detach())
        zeros = torch.zeros(len(self.reference.field_names), dtype=torch.float64, device=self.device)
        self._multiplier = DenseMultiplier(
            num_constraints=len(self.reference.field_names), init=zeros, device=self.device, dtype=torch.float64
        )
        self._constraint = Constraint(
            ConstraintType.INEQUALITY, formulation_type=Lagrangian, multiplier=self._multiplier
        )
        self._constraint.name = "field_fidelity"
        self._dual_optimizer = torch.optim.SGD([self._multiplier.weight], lr=dual_lr, maximize=True)
        self._constraint_state_type = ConstraintState

    def update(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        primary: Tensor | Mapping[str, Tensor],
        risks: Tensor,
        grad_clip: float | None,
    ) -> dict[str, Any]:
        primary_value = reduce_primary(primary)
        violations = self.reference.violations(risks)
        control_violations, measured_drift, control_diagnostics = self._control_values(risks, violations)
        if primary_value.device != violations.device:
            raise ValueError("primary objective and risks must share a device")
        scaled_primary = primary_value / self.reference.objective_scale
        diagnostics: dict[str, Any] = {}
        if self.method == "lagrangian":
            diagnostics = self._penalty_diagnostics()
            diagnostics["multipliers_before"] = self._multipliers()
            objective = scaled_primary
            if diagnostics["fidelity_penalty_active"]:
                objective = self._lagrangian_objective(scaled_primary, control_violations)
        elif self.method == "rectify":
            objective, diagnostics = self._rectify_objective(scaled_primary, violations)
        else:
            objective, diagnostics = self._barrier_objective(scaled_primary, violations)
        if not objective.requires_grad or not bool(torch.isfinite(objective.detach()).all()):
            raise FloatingPointError("external objective is non-finite or has no model gradient")

        parameters = _model_optimizer_parameters(model, optimizer)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        for parameter in parameters:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        if not _all_finite(parameter.grad for parameter in parameters):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("model gradient is non-finite; refusing update")
        clip = None if grad_clip is None or float(grad_clip) == 0 else float(grad_clip)
        if clip is not None and (not math.isfinite(clip) or clip < 0):
            raise ValueError("grad_clip must be finite and non-negative")
        norm = stable_clip_grad_norm_(parameters, clip) if clip is not None else _grad_norm(parameters)
        norm_value = float(norm.detach().cpu())
        if not math.isfinite(norm_value):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("model gradient norm is non-finite; refusing update")
        clip_coefficient = min(1.0, clip / (norm_value + 1.0e-6)) if clip else 1.0

        if self.method == "lagrangian" and self._pi is None:
            self._prepare_dual_gradient(violations)
        optimizer.step()
        if not _all_finite(parameters):
            raise FloatingPointError("model optimizer produced non-finite parameters")
        if self.method == "lagrangian":
            self._commit_feedback(control_violations, dual_prepared=self._pi is None, measured_drift=measured_drift)
            diagnostics["multipliers_after"] = self._multipliers()
        self.completed_updates += 1
        diagnostics.update(
            policy=self.method,
            optimized_scalar=float(objective.detach().cpu()),
            primary_scalar=float(primary_value.detach().cpu()),
            scaled_primary_scalar=float(scaled_primary.detach().cpu()),
            field_risk=dict(zip(self.reference.field_names, (float(x) for x in risks.detach().cpu().reshape(-1)))),
            field_reference_risk=dict(zip(self.reference.field_names, self.reference.reference_risks)),
            field_upper_bound=dict(zip(self.reference.field_names, self.reference.upper_bounds)),
            field_violation=dict(zip(self.reference.field_names, (float(x) for x in violations.detach().cpu()))),
            denominator_floor_activated=dict(zip(self.reference.field_names, self.reference.denominator_floor_activated)),
            objective_floor_activated=self.reference.objective_floor_activated,
            model_grad_norm=norm_value,
            gradient_clip_coefficient=clip_coefficient,
            completed_updates=self.completed_updates,
            update_accepted=True,
        )
        diagnostics.update(control_diagnostics)
        return diagnostics

    def update_with_coherence_aggregation(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        family_losses: Mapping[str, Tensor],
        risks: Tensor,
        grad_clip: float | None,
        aggregator: OuterAggregator,
        endpoint_boundary=None,
        *,
        paired_source_risks: Tensor | None = None,
        member_dispersion_penalty: Tensor | None = None,
        paired_data_mse_weight: float | None = None,
    ) -> dict[str, Any]:
        """Apply internal ConFIG over ordered families with one external budget policy.

        ``family_losses`` contains the already calibrated A/B/T scalar objectives from
        one shared reconstruction graph. Their sum is reported as scientific coherence,
        while the optimizer receives the ConFIG parameter direction and constraint
        gradients. This path intentionally has no optimized scalar.
        """
        if not isinstance(family_losses, Mapping) or len(family_losses) != 3:
            raise ValueError("internal ConFIG requires exactly three ordered family losses")
        family_names = tuple(family_losses)
        if any(not isinstance(name, str) or not name for name in family_names):
            raise ValueError("coherence family names must be non-empty strings")
        if not isinstance(aggregator, OuterAggregator) or aggregator.method != "torchjd_config":
            raise ValueError("coherence aggregation requires OuterAggregator(method='torchjd_config')")
        if member_dispersion_penalty is not None and (
            aggregator.family_vjp != "joint_selected_family_field" or self.method != "lagrangian"
        ):
            raise ValueError("member dispersion requires the joint selected Lagrangian route")
        if paired_data_mse_weight is not None and (
            not math.isfinite(paired_data_mse_weight)
            or paired_data_mse_weight <= 0
            or aggregator.family_vjp != "factored"
            or not self.paired_source_control
            or getattr(self, "periodic_config", None) is not None
        ):
            raise ValueError("paired data MSE requires a positive weight and fresh factored paired SOURCE control")

        ordered_losses = {name: family_losses[name] for name in family_names}
        coherence_value = reduce_primary(ordered_losses)
        if not bool(torch.isfinite(coherence_value.detach()).all()):
            raise FloatingPointError("scientific coherence sum is non-finite")
        violations = self.reference.violations(risks)
        control_violations, measured_drift, control_diagnostics = self._control_values(
            risks, violations, paired_source_risks=paired_source_risks
        )
        parameters = _model_optimizer_parameters(model, optimizer)
        model_device = parameters[0].device
        if any(parameter.device != model_device for parameter in parameters):
            raise ValueError("internal ConFIG requires trainable parameters on one device")
        if coherence_value.device != model_device or risks.device != model_device:
            raise ValueError("coherence losses, risks, and model parameters must share a device")

        optimizer.zero_grad(set_to_none=True)
        phase = "improve"
        constraint_gradient_evaluations = 0
        family_gradient_evaluations = 0
        policy_diagnostics: dict[str, Any] = {}
        constraint_gradient: Tensor | None = None
        barrier_t: float | None = None

        if self.method == "rectify":
            maximum, maximum_index = torch.max(violations.detach(), dim=0)
            if float(maximum) > 0.0:
                phase = "repair"
                repair_index = int(maximum_index)
                if not violations[repair_index].requires_grad:
                    raise FloatingPointError("selected CRPO constraint has no model gradient")
                constraint_gradient = _flat_gradient(violations[repair_index], parameters)
                constraint_gradient_evaluations = 1
                policy_diagnostics = {
                    "phase": phase,
                    "repair_field": self.reference.field_names[repair_index],
                }

        config_direction: Tensor | None = None
        aggregation_diagnostics: dict[str, Any] | None = None
        if phase != "repair":
            missing = [
                name for name, value in ordered_losses.items()
                if not isinstance(value, Tensor) or value.numel() != 1 or not value.is_floating_point()
            ]
            if missing:
                raise TypeError(f"coherence family losses must be real scalars: {missing}")
            for name, loss in ordered_losses.items():
                # reduce_primary already validated every family before backward.
                if not loss.requires_grad:
                    raise FloatingPointError(f"ConFIG family {name!r} has no model gradient")
            if aggregator.family_vjp == "joint_selected_family_field":
                if endpoint_boundary is None or self.method != "lagrangian":
                    raise ValueError("joint selected VJP requires endpoint boundary and lagrangian policy")
                if getattr(self, "periodic_config", None) is not None:
                    raise ValueError("joint selected VJP requires fresh ConFIG")
                # Prepare only Cooper's detached-multiplier primal scalar.
                # Neither dual gradients nor PI state advance before acceptance.
                policy_diagnostics.update(self._penalty_diagnostics())
                policy_diagnostics["multipliers_before"] = self._multipliers()
                contribution = None
                if policy_diagnostics["fidelity_penalty_active"] and any(
                    value != 0.0 for value in policy_diagnostics["multipliers_before"]
                ):
                    contribution = self._lagrangian_objective(
                        coherence_value.new_zeros(()), control_violations
                    )
                if member_dispersion_penalty is not None:
                    contribution = (
                        member_dispersion_penalty if contribution is None
                        else contribution + member_dispersion_penalty
                    )
                gradient_matrix, constraint_gradient = endpoint_boundary.joint_selected_family_field_rows(
                    list(ordered_losses.values()), parameters, field_loss=contribution,
                )
                constraint_gradient_evaluations = int(contribution is not None)
            elif aggregator.family_vjp == "factored":
                if endpoint_boundary is None or self.method != "lagrangian":
                    raise ValueError("factored VJP requires endpoint boundary and lagrangian policy")
                gradient_matrix = endpoint_boundary.rows(
                    list(ordered_losses.values()), parameters, chunk_size=aggregator.vjp_chunk_size)
            elif aggregator.family_vjp == "batched":
                gradient_matrix = batched_family_gradients(list(ordered_losses.values()), parameters)
            else:
                gradient_matrix = torch.stack([
                    _flat_gradient(loss.reshape(()), parameters) for loss in ordered_losses.values()
                ])
            family_gradient_evaluations = len(ordered_losses)
            if not bool(torch.isfinite(gradient_matrix).all()):
                raise FloatingPointError("ConFIG family gradient matrix is non-finite")
            matrix64 = gradient_matrix.detach().to(torch.float64)
            family_norms = torch.linalg.vector_norm(matrix64, dim=1)
            zero_flags = family_norms == 0
            if bool(zero_flags.any()):
                zero_names = [name for name, zero in zip(family_names, zero_flags.tolist()) if zero]
                raise FloatingPointError(f"ConFIG family gradient is zero for {zero_names}; refusing update")
            gram = matrix64 @ matrix64.T
            matrix_rank = int(torch.linalg.matrix_rank(gram).detach().cpu())
            # TorchJD ConFIG computes pinv(units) with PyTorch's default
            # rtol=max(m,n)*eps. At the full model width, FP32 can truncate
            # valid task modes, so keep this tiny-row linear algebra in FP64.
            config_direction, aggregation_diagnostics = aggregator._aggregate(
                matrix64, row_norms=family_norms, row_gram=gram
            )
            periodic = getattr(self, "periodic_config", None)
            if periodic is not None:
                from .periodic_config import extract_config_coefficients

                recovered = extract_config_coefficients(matrix64, oracle_direction=config_direction)
                if recovered.relative_reconstruction_error > 1.0e-6:
                    raise FloatingPointError("periodic ConFIG coefficient reconstruction failed oracle tolerance")
                periodic.refresh(
                    family_names, recovered.coefficients,
                    force=getattr(self, "force_periodic_refresh", False),
                )
                aggregation_diagnostics["coefficient_reconstruction"] = recovered.diagnostics
            config_norm = aggregation_diagnostics["direction_norm"]
            if not math.isfinite(config_norm) or config_norm == 0.0:
                raise FloatingPointError("TorchJD ConFIG returned a zero or non-finite direction")
            aggregation_diagnostics.update(
                method=aggregator.method,
                family_vjp=aggregator.family_vjp,
                family_order=list(family_names),
                gradient_matrix_shape=list(gradient_matrix.shape),
                source_gradient_dtype=str(gradient_matrix.dtype),
                aggregation_dtype=str(matrix64.dtype),
                matrix_rank=matrix_rank,
                matrix_rank_deficient=matrix_rank < len(family_names),
                zero_gradient_flags=dict(zip(family_names, (bool(value) for value in zero_flags.cpu()))),
                gradient_norms_by_family=dict(zip(family_names, aggregation_diagnostics["gradient_norms"])),
                directional_products_by_family=dict(
                    zip(family_names, aggregation_diagnostics["directional_products"])
                ),
            )
            pairwise = aggregation_diagnostics["pairwise_gradient_cosines"]
            aggregation_diagnostics["pairwise_gradient_cosines_by_family"] = {
                name: dict(zip(family_names, row)) for name, row in zip(family_names, pairwise)
            }
            config_direction = config_direction / self.reference.objective_scale

            if self.method == "lagrangian":
                if aggregator.family_vjp != "joint_selected_family_field":
                    policy_diagnostics.update(self._penalty_diagnostics())
                    policy_diagnostics["multipliers_before"] = self._multipliers()
                    if policy_diagnostics["fidelity_penalty_active"] and any(
                        value != 0.0 for value in policy_diagnostics["multipliers_before"]
                    ):
                        contribution = self._lagrangian_objective(
                            coherence_value.new_zeros(()), control_violations
                        )
                        constraint_gradient = (
                            endpoint_boundary.rows([contribution], parameters, chunk_size=1,
                                                   include_complement=True)[0]
                            if aggregator.family_vjp == "factored" else _flat_gradient(contribution, parameters)
                        )
                        constraint_gradient_evaluations = 1
            elif self.method == "extended_log_barrier":
                barrier_t = barrier_schedule(self.completed_updates, **self._barrier_settings)
                barrier_values = extended_log_barrier(violations, barrier_t)
                constraint_gradient = _flat_gradient(barrier_values.sum(), parameters)
                constraint_gradient_evaluations = 1
                barrier_weights = extended_log_barrier_derivative(violations.detach(), barrier_t)
                policy_diagnostics.update(
                    barrier_t=barrier_t,
                    barrier_derivative_weights=dict(
                        zip(self.reference.field_names, (float(value) for value in barrier_weights.cpu()))
                    ),
                )
            else:
                policy_diagnostics["phase"] = "improve"

        if config_direction is None:
            if constraint_gradient is None:
                raise RuntimeError("external policy failed to construct an update direction")
            direction = constraint_gradient
            constraint_norm = torch.linalg.vector_norm(direction.detach().to(torch.float64))
            config_direction_norm = constraint_norm.new_zeros(())
        else:
            config_direction_norm = torch.linalg.vector_norm(config_direction.detach().to(torch.float64))
            if constraint_gradient is None:
                constraint_gradient = torch.zeros_like(config_direction)
            constraint_norm = torch.linalg.vector_norm(constraint_gradient.detach().to(torch.float64))
            direction = config_direction + constraint_gradient

        data_diagnostics: dict[str, Any] = {}
        if paired_data_mse_weight is not None:
            unit = sum(self.reference.denominators) / len(self.reference.denominators)
            data_loss = risks.mean() * (paired_data_mse_weight / unit)
            data_gradient = endpoint_boundary.rows(
                [data_loss], parameters, chunk_size=1, include_complement=True
            )[0]
            direction = direction + data_gradient
            data_diagnostics = {
                "paired_data_mse_weight": paired_data_mse_weight,
                "paired_data_mse_unit": unit,
                "paired_data_grad_norm": float(torch.linalg.vector_norm(data_gradient.double()).cpu()),
            }

        direction_norm = torch.linalg.vector_norm(direction.detach().to(torch.float64))
        # Keep all direction checks before assignment/clipping/model action,
        # while copying their flags and already-computed norms together.
        observed = torch.stack((
            config_direction_norm, constraint_norm, direction_norm,
            torch.isfinite(constraint_gradient).all().to(torch.float64),
            torch.isfinite(direction).all().to(torch.float64),
        )).cpu().tolist()
        config_norm_value, constraint_norm_value, direction_norm_value = observed[:3]
        if not observed[3]:
            raise FloatingPointError("external constraint gradient is non-finite")
        if not observed[4]:
            raise FloatingPointError("composed model direction is non-finite; refusing update")
        if not math.isfinite(direction_norm_value) or direction_norm_value == 0.0:
            raise FloatingPointError("composed model direction is zero or non-finite; refusing update")

        _assign_flat_gradient(parameters, direction)
        if not _all_finite(parameter.grad for parameter in parameters):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("model gradient is non-finite; refusing update")
        clip = None if grad_clip is None or float(grad_clip) == 0 else float(grad_clip)
        if clip is not None and (not math.isfinite(clip) or clip < 0):
            raise ValueError("grad_clip must be finite and non-negative")
        norm = stable_clip_grad_norm_(parameters, clip) if clip is not None else _grad_norm(parameters)
        norm_value = float(norm.detach().cpu())
        if not math.isfinite(norm_value):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("model gradient norm is non-finite; refusing update")
        clip_coefficient = min(1.0, clip / (norm_value + 1.0e-6)) if clip else 1.0

        # The Round 6 action audit reuses existing family/combined-field VJPs.
        # No individual field gradients or finite rollout are added to training.
        action_before = _flat_parameters(parameters) if self._pi is not None else None
        optimizer.step()
        if not _all_finite(parameters):
            raise FloatingPointError("model optimizer produced non-finite parameters")
        if action_before is not None:
            displacement = _flat_parameters(parameters) - action_before
            products = {
                "fresh_config": matrix64 @ config_direction,
                "composed": matrix64 @ direction,
                "clipped": matrix64 @ (clip_coefficient * direction),
                "actual_displacement": matrix64 @ displacement,
            }
            policy_diagnostics["action_family_products"] = {
                stage: dict(zip(family_names, values.detach().cpu().tolist()))
                for stage, values in products.items()
            }
            policy_diagnostics["action_constraint_product"] = float(
                torch.dot(constraint_gradient.to(torch.float64), displacement).detach().cpu())
            policy_diagnostics["action_displacement_norm"] = float(
                torch.linalg.vector_norm(displacement).detach().cpu())
        if self.method == "lagrangian":
            # Cooper's dual term detaches violations; prepare it only after the model
            # update has succeeded so dual state cannot advance on a rejected step.
            self._commit_feedback(control_violations, measured_drift=measured_drift)
            policy_diagnostics["multipliers_after"] = self._multipliers()

        self.completed_updates += 1
        observed = torch.cat((
            risks.detach().reshape(-1).to(torch.float64), violations.detach(),
            coherence_value.detach().reshape(1).to(torch.float64),
            risks.detach().mean().reshape(1).to(torch.float64),
        )).cpu().tolist()
        fields = len(self.reference.field_names)
        field_risk = dict(zip(self.reference.field_names, observed[:fields]))
        field_violation = dict(zip(self.reference.field_names, observed[fields : 2 * fields]))
        diagnostics: dict[str, Any] = {
            **data_diagnostics,
            "optimization_route": "external_policy",
            "policy": self.method,
            "phase": phase,
            "update_mode": f"coherence_config_{self.method}_{phase}",
            "coherence_value": observed[-2],
            "scientific_coherence": observed[-2],
            "endpoint_data_loss": observed[-1],
            "coherence_scale": self.reference.objective_scale,
            "coherence_aggregation": aggregation_diagnostics,
            "coherence_direction_norm": config_norm_value,
            "constraint_gradient_norm": constraint_norm_value,
            "combined_direction_norm": direction_norm_value,
            "family_gradient_evaluations": family_gradient_evaluations,
            "constraint_gradient_evaluations": constraint_gradient_evaluations,
            "gradient_traversal_counts": {
                "family": family_gradient_evaluations,
                "constraint": constraint_gradient_evaluations,
            },
            "family_order": list(family_names),
            "field_risk": field_risk,
            "field_reference_risk": dict(zip(self.reference.field_names, self.reference.reference_risks)),
            "field_upper_bound": dict(zip(self.reference.field_names, self.reference.upper_bounds)),
            "field_violation": field_violation,
            "denominator_floor_activated": dict(
                zip(self.reference.field_names, self.reference.denominator_floor_activated)
            ),
            "objective_floor_activated": self.reference.objective_floor_activated,
            "model_grad_norm": norm_value,
            "gradient_clip_coefficient": clip_coefficient,
            "completed_updates": self.completed_updates,
            "policy_state": {
                "completed_updates": self.completed_updates,
                "multipliers": policy_diagnostics.get("multipliers_after"),
                "barrier_t": barrier_t,
            },
            "update_accepted": True,
            "rectify_repair": self.method == "rectify" and phase == "repair",
            "repair_field": policy_diagnostics.get("repair_field"),
        }
        if self.method == "rectify":
            repair_field = policy_diagnostics.get("repair_field")
            diagnostics.update(
                {f"rectify_repair_field/{name}": name == repair_field for name in self.reference.field_names}
            )
        diagnostics.update(policy_diagnostics)
        diagnostics.update(control_diagnostics)
        if getattr(self, "periodic_config", None) is not None:
            self.periodic_config.advance()
        return diagnostics

    def _control_values(
        self, risks: Tensor, final_violations: Tensor, *, paired_source_risks: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        """Return the control excess and detached measured risk drift.

        ``completed_updates`` is the absolute number of successful actions, so
        it also defines the pre-action fractional reporting age after recovery.
        The frozen final violation remains the public field-violation record.
        """
        if self.paired_source_control != (paired_source_risks is not None):
            raise ValueError("paired SOURCE risks must agree with the saved controller mode")
        if not self._pi_uses_measured_drift:
            return final_violations, None, {}
        epoch = self.completed_updates / self._pi["steps_per_epoch"]
        release = 1.0
        if self._control_schedule is not None:
            horizon_key = (
                "warmup_epochs" if self._control_schedule["kind"] == "lr_warmup_smoothstep" else "release_epochs"
            )
            position = min(1.0, max(0.0, epoch / self._control_schedule[horizon_key]))
            release = position * position * (3.0 - 2.0 * position)
        fraction = release * self._control_allowance_fraction
        source = final_violations.new_tensor(self.reference.reference_risks)
        denominator = final_violations.new_tensor(self.reference.denominators)
        controller_source = source
        if paired_source_risks is not None:
            controller_source = paired_source_risks.detach().to(source).reshape(-1)
            if controller_source.shape != source.shape or not bool(
                (torch.isfinite(controller_source) & (controller_source >= 0)).all()
            ):
                raise ValueError("paired SOURCE requires one finite nonnegative MSE per field")
        if fraction == 1.0 and paired_source_risks is None:
            control_bound = final_violations.new_tensor(self.reference.upper_bounds)
            control_violations = final_violations
        else:
            relative = final_violations.new_tensor(self.reference.relative_increase)
            allowance = final_violations.new_tensor(self.reference.absolute_allowance)
            field_fraction = fraction
            if self._field_control_allowance_fractions is not None:
                field_fraction = release * relative.new_tensor(self._field_control_allowance_fractions)
            control_bound = (1.0 + field_fraction * relative) * controller_source + allowance
            control_violations = (risks.reshape(-1).to(torch.float64) - control_bound) / denominator
        measured_drift = (risks.detach().reshape(-1).to(torch.float64) - source) / denominator
        values = torch.cat((control_bound.detach(), control_violations.detach(), measured_drift)).cpu().tolist()
        count = len(self.reference.field_names)
        diagnostics = {
            "fidelity_control_epoch": epoch,
            "fidelity_control_fraction": fraction,
            "field_control_upper_bound": dict(zip(self.reference.field_names, values[:count])),
            "field_control_violation": dict(zip(self.reference.field_names, values[count:2 * count])),
            "field_measured_risk_drift": dict(zip(self.reference.field_names, values[2 * count:])),
        }
        if paired_source_risks is not None:
            measured_drift = (risks.detach().reshape(-1).to(torch.float64) - controller_source) / denominator
            diagnostics["field_paired_source_risk"] = dict(zip(self.reference.field_names, controller_source.cpu().tolist()))
            diagnostics["field_paired_risk_drift"] = dict(zip(self.reference.field_names, measured_drift.cpu().tolist()))
        return control_violations, measured_drift, diagnostics

    def _penalty_diagnostics(self) -> dict[str, Any]:
        # Default 1 retains every-update penalties. Deriving the next position
        # from the restored count avoids restarting the cadence after resume.
        active = (self.completed_updates + 1) % self._penalty_interval_updates == 0
        return {
            "fidelity_penalty_active": active,
            "fidelity_penalty_interval_updates": self._penalty_interval_updates,
        }

    def _lagrangian_objective(self, primary: Tensor, violations: Tensor) -> Tensor:
        state = self._constraint_state_type(violation=violations, strict_violation=violations.detach())
        # Cooper's primal contribution detaches multiplier state; the dual contribution
        # detaches violations, so neither graph crosses into the other variable set.
        contribution = self._constraint.compute_contribution_to_lagrangian(state, "primal")
        return primary + contribution.lagrangian_contribution

    def _prepare_dual_gradient(self, violations: Tensor) -> None:
        self._dual_optimizer.zero_grad(set_to_none=True)
        state = self._constraint_state_type(violation=violations, strict_violation=violations.detach())
        contribution = self._constraint.compute_contribution_to_lagrangian(state, "dual")
        contribution.lagrangian_contribution.backward()
        gradient = self._multiplier.weight.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError("Cooper dual gradient is missing or non-finite")

    def _commit_feedback(self, violations: Tensor, *, dual_prepared: bool = False,
                         measured_drift: Tensor | None = None) -> None:
        if self._pi is None:
            if not dual_prepared:
                self._prepare_dual_gradient(violations.detach())
            self._dual_optimizer.step()
            self._multiplier.post_step_()
            return
        error = violations.detach().to(device=self.device, dtype=torch.float64)
        if self._pi_uses_measured_drift:
            if measured_drift is None:
                raise ValueError("PI drift feedback requires measured SOURCE-relative risk drift")
            filtered_input = measured_drift.detach().to(device=self.device, dtype=torch.float64)
        else:
            filtered_input = error
        delta = 1.0 / self._pi["steps_per_epoch"]
        nu = math.exp(-delta / self._pi["tau_epochs"])
        new_z = nu * self._pi_z + (1.0 - nu) * filtered_input
        integral_gain = self._pi["gamma"] * 0.0012
        if self._pi_field_gains is not None:
            integral_gain = integral_gain * self._pi_field_gains
        increment = integral_gain * delta * error + self._pi["horizon_epochs"] * integral_gain * (new_z - self._pi_z)
        new_multiplier = torch.clamp(self._multiplier.weight.detach() + increment, min=0.0)
        if not _all_finite((new_z, new_multiplier)):
            raise FloatingPointError("PI feedback became non-finite; recover from checkpoint")
        with torch.no_grad():
            self._multiplier.weight.copy_(new_multiplier)
        self._pi_z = new_z

    def _rectify_objective(self, primary: Tensor, violations: Tensor) -> tuple[Tensor, dict[str, Any]]:
        maximum, index = torch.max(violations.detach(), dim=0)
        if float(maximum) <= 0:
            return primary, {"phase": "improve", "repair_field": None}
        return violations[index], {"phase": "repair", "repair_field": self.reference.field_names[int(index)]}

    def _barrier_objective(self, primary: Tensor, violations: Tensor) -> tuple[Tensor, dict[str, Any]]:
        t = barrier_schedule(self.completed_updates, **self._barrier_settings)
        values = extended_log_barrier(violations, t)
        weights = extended_log_barrier_derivative(violations.detach(), t)
        return primary + values.sum(), {
            "barrier_t": t,
            "barrier_derivative_weights": dict(zip(self.reference.field_names, (float(x) for x in weights.cpu()))),
        }

    def _multipliers(self) -> list[float] | None:
        return None if self._multiplier is None else [float(x) for x in self._multiplier().detach().cpu()]

    def state_dict(self) -> dict[str, Any]:
        state = {
            "version": 1,
            "method": self.method,
            "settings": self.settings,
            "reference": self.reference.state_dict(),
            "multipliers": self._multipliers(),
            "dual_optimizer": None if self._dual_optimizer is None else self._dual_optimizer.state_dict(),
            "completed_updates": self.completed_updates,
        }
        if getattr(self, "periodic_config", None) is not None:
            state["periodic_config"] = self.periodic_config.state_dict()
        if self._pi is not None:
            state["epoch_calibrated_pi"] = {"field_names": list(self.reference.field_names), "z": self._pi_z.cpu().tolist(), "epoch": self.completed_updates / self._pi["steps_per_epoch"]}
            if self._pi_uses_measured_drift:
                state["epoch_calibrated_pi"].update(
                    filter_kind=self._pi_filter_kind,
                    dtype="float64",
                )
                if self._control_schedule is not None:
                    state["epoch_calibrated_pi"]["control_schedule"] = dict(self._control_schedule)
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("version") != 1 or state.get("method") != self.method or state.get("settings") != self.settings:
            raise ValueError("external policy checkpoint does not match active settings")
        reference = _budget_from_state(state["reference"])
        if type(reference) is not type(self.reference) or reference.field_names != self.reference.field_names:
            raise ValueError("external policy checkpoint risk contract or field order differs")
        self.reference = reference
        updates = state["completed_updates"]
        if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
            raise ValueError("invalid completed update count")
        self.completed_updates = updates
        pi_state = state.get("epoch_calibrated_pi")
        if (pi_state is not None) != (self._pi is not None):
            raise ValueError("PI controller state/configuration mismatch")
        if self._pi is not None:
            if self._pi_uses_measured_drift:
                if (pi_state.get("filter_kind") != self._pi_filter_kind
                        or pi_state.get("dtype") != "float64"
                        or pi_state.get("control_schedule") != self._control_schedule):
                    mode = "scheduled PI" if self._control_schedule is not None else "paired SOURCE PI"
                    raise ValueError(f"{mode} filter type or control schedule differs from checkpoint")
            elif any(key in pi_state for key in ("filter_kind", "dtype", "control_schedule")):
                raise ValueError("drift-filter PI state cannot be loaded by this controller")
            if pi_state.get("field_names") != list(self.reference.field_names) or pi_state.get("epoch") != updates / self._pi["steps_per_epoch"]:
                raise ValueError("PI field order or epoch clock mismatch")
            z = torch.as_tensor(pi_state.get("z"), dtype=torch.float64, device=self.device)
            if z.shape != (len(self.reference.field_names),) or not bool(torch.isfinite(z).all()):
                raise ValueError("invalid PI smoothing state")
            self._pi_z = z
        periodic = getattr(self, "periodic_config", None)
        if (periodic is not None) != ("periodic_config" in state):
            raise ValueError("periodic ConFIG recovery state/configuration mismatch")
        if periodic is not None:
            periodic.load_state_dict(state["periodic_config"])
        if self.method == "lagrangian":
            values = torch.as_tensor(state["multipliers"], dtype=torch.float64, device=self.device)
            if values.numel() != len(self.reference.field_names) or not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
                raise ValueError("invalid Lagrangian multipliers")
            with torch.no_grad():
                self._multiplier.weight.copy_(values.reshape(-1))
            self._dual_optimizer.load_state_dict(state["dual_optimizer"])


def _flat_parameters(parameters: Sequence[nn.Parameter]) -> Tensor:
    return torch.cat([
        (torch.view_as_real(p.detach()) if p.is_complex() else p.detach()).reshape(-1)
        for p in parameters
    ]).to(torch.float64)


def _all_finite(values: Iterable[Tensor]) -> bool:
    """Check every tensor, with one host decision per device rather than tensor."""
    flags_by_device: dict[torch.device, list[Tensor]] = {}
    for value in values:
        flags_by_device.setdefault(value.device, []).append(torch.isfinite(value.detach()).all())
    return all(bool(torch.stack(flags).all()) for flags in flags_by_device.values())


def _model_optimizer_parameters(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[nn.Parameter]:
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"] if p.requires_grad}
    if not parameters or any(id(p) not in optimized for p in parameters):
        raise ValueError("existing optimizer must own every trainable model parameter")
    return parameters


def _grad_norm(parameters: Sequence[nn.Parameter]) -> Tensor:
    device = parameters[0].device
    total = torch.zeros((), dtype=torch.float64, device=device)
    for parameter in parameters:
        total += parameter.grad.detach().abs().to(torch.float64).square().sum()
    return total.sqrt()
