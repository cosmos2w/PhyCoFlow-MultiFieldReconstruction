"""Family scalarization and aggregation of hierarchical or joint objective gradients."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from .gradient_balance import (
    _assign_flat_gradient,
    _flat_gradient,
    _trainable_parameters,
)
from .gradients import stable_clip_grad_norm_


def _setting(
    settings: Mapping[str, Any] | None,
    *,
    default: str,
    supported: set[str],
) -> tuple[str, Mapping[str, Any]]:
    if settings is None:
        settings = {}
    if not isinstance(settings, Mapping):
        raise TypeError("multitask settings must be a mapping")
    method = str(settings.get("method", default)).lower()
    if method not in supported:
        raise ValueError(f"unsupported multitask method {method!r}; expected one of {sorted(supported)}")
    options = settings.get(method, {})
    if not isinstance(options, Mapping):
        raise TypeError(f"settings for {method!r} must be a mapping")
    return method, options


def _finite_number(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a finite scalar") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


class FamilyScalarizer:
    """Calibrate families, then scalarize or keep them separate with method ``none``."""

    _METHODS: ClassVar[set[str]] = {"none", "fixed_sum", "stch", "dwa"}

    def __init__(self, settings: Mapping[str, Any] | None = None) -> None:
        self.method, options = _setting(settings, default="fixed_sum", supported=self._METHODS)
        self._torchjd_scalarizer = None
        self._mu: float | None = None
        self._temperature = 2.0
        self._family_names: tuple[str, ...] | None = None
        self._previous_averages: list[list[float]] = []
        self._epoch_sum: list[float] | None = None
        self._epoch_batches = 0
        self._epochs_completed = 0

        if self.method == "stch":
            self._mu = _finite_number(options.get("mu", 0.1), name="stch.mu")
            if self._mu <= 0:
                raise ValueError("stch.mu must be strictly positive")
            try:
                from torchjd.scalarization import STCH
            except ImportError as error:
                raise ImportError(
                    "family scalarization method='stch' requires TorchJD 0.17.1; "
                    "install phycoflow-reconstruction[multitask]"
                ) from error
            self._torchjd_scalarizer = STCH(mu=self._mu, weights=None, reference=None)
        elif self.method == "dwa":
            self._temperature = _finite_number(
                options.get("temperature", 2.0), name="dwa.temperature"
            )
            if self._temperature <= 0:
                raise ValueError("dwa.temperature must be strictly positive")

    def __call__(
        self,
        raw_losses: Mapping[str, Tensor],
        *,
        scales: Mapping[str, float],
        weights: Mapping[str, float],
    ) -> tuple[Tensor | dict[str, Tensor], dict[str, Any]]:
        if not isinstance(raw_losses, Mapping):
            raise TypeError("raw_losses must be an ordered mapping")
        if not raw_losses:
            raise ValueError("raw_losses must be a non-empty ordered mapping")
        names = tuple(raw_losses)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("family names must be non-empty strings")
        if set(scales) != set(names) or set(weights) != set(names):
            raise ValueError("scales and weights must have exactly the raw-loss family keys")
        if self._family_names is not None and names != self._family_names:
            raise ValueError("family names or order changed for this scalarizer")
        self._family_names = names

        calibrated_values: list[Tensor] = []
        raw_diagnostics: dict[str, float] = {}
        calibrated_diagnostics: dict[str, float] = {}
        diagnostic_values = []
        for name, loss in raw_losses.items():
            if not isinstance(loss, Tensor) or loss.numel() != 1 or not loss.is_floating_point():
                raise TypeError(f"family loss {name!r} must be a real scalar tensor")
            if not loss.requires_grad:
                raise ValueError(f"family loss {name!r} must retain its gradient graph")
            scale = _finite_number(scales[name], name=f"scales[{name!r}]")
            weight = _finite_number(weights[name], name=f"weights[{name!r}]")
            raw = loss.reshape(())
            calibrated = raw * (scale * weight)
            calibrated_values.append(calibrated)
            diagnostic_values.extend((raw.detach(), calibrated.detach()))

        # Transfer the tiny diagnostic vector once; validation still precedes
        # scalarizer state changes and every model backward/optimizer action.
        observed = torch.stack(diagnostic_values).to(torch.float64).cpu().tolist()
        for index, name in enumerate(names):
            raw_value, calibrated_value = observed[2 * index : 2 * index + 2]
            if not math.isfinite(raw_value):
                raise FloatingPointError(f"family loss {name!r} is non-finite")
            if not math.isfinite(calibrated_value):
                raise FloatingPointError(f"calibrated family loss {name!r} is non-finite")
            raw_diagnostics[name] = raw_value
            calibrated_diagnostics[name] = calibrated_value

        diagnostics = {
            "method": self.method,
            "raw_losses": raw_diagnostics,
            "calibrated_losses": calibrated_diagnostics,
        }
        if self.method == "none":
            # A zero coefficient disables a task; a genuinely stationary active task stays.
            separate = {
                name: value
                for name, value in zip(names, calibrated_values)
                if float(scales[name]) * float(weights[name]) != 0.0
            }
            diagnostics["effective_weights"] = {
                name: float(name in separate) for name in names
            }
            return separate, diagnostics

        values = torch.stack(calibrated_values)
        effective_weights = self._effective_weights(values)
        if self.method == "fixed_sum":
            scalar = sum(calibrated_values)
        elif self.method == "stch":
            scalar = self._torchjd_scalarizer(values)
        else:
            scalar = torch.dot(effective_weights, values)
            self._accumulate_epoch(values)
        observed = torch.cat((effective_weights.detach().to(torch.float64), scalar.detach().reshape(1).to(torch.float64))).cpu().tolist()
        if not math.isfinite(observed[-1]):
            raise FloatingPointError(f"family scalarizer method {self.method!r} returned non-finite loss")

        diagnostics.update(
            effective_weights=dict(zip(names, observed[:-1])),
            scalarized_loss=observed[-1],
        )
        return scalar, diagnostics

    def _effective_weights(self, values: Tensor) -> Tensor:
        if self.method == "fixed_sum":
            return torch.ones_like(values)
        if self.method == "stch":
            # TorchJD STCH defaults to the uniform preference vector (1 / K, ...).
            return torch.softmax(values.detach() / (values.numel() * self._mu), dim=0) / values.numel()
        if len(self._previous_averages) < 2:
            return torch.ones_like(values)
        older = values.new_tensor(self._previous_averages[0])
        newer = values.new_tensor(self._previous_averages[1])
        if bool((older == 0).any()):
            raise FloatingPointError("DWA requires nonzero family means in its two completed epochs")
        rates = newer / older
        if not bool(torch.isfinite(rates).all()):
            raise FloatingPointError("DWA relative loss rates are non-finite")
        return values.numel() * torch.softmax(rates / self._temperature, dim=0)

    def _accumulate_epoch(self, values: Tensor) -> None:
        detached = values.detach().cpu().tolist()
        if self._epoch_sum is None:
            self._epoch_sum = detached
        else:
            self._epoch_sum = [total + value for total, value in zip(self._epoch_sum, detached)]
        self._epoch_batches += 1

    def step(self) -> None:
        """Finalize a DWA reporting epoch; empty epochs leave its history unchanged."""
        if self.method != "dwa" or self._epoch_batches == 0:
            return
        if self._epoch_sum is None:
            raise RuntimeError("DWA epoch state is inconsistent")
        average = [value / self._epoch_batches for value in self._epoch_sum]
        self._previous_averages = [*self._previous_averages, average][-2:]
        self._epoch_sum = None
        self._epoch_batches = 0
        self._epochs_completed += 1

    def state_dict(self) -> dict[str, Any]:
        """Return only the small DWA state needed to reproduce its next epoch weights."""
        if self.method != "dwa":
            return {}
        return {
            "version": 1,
            "method": "dwa",
            "temperature": self._temperature,
            "family_names": list(self._family_names) if self._family_names is not None else None,
            "previous_averages": [list(values) for values in self._previous_averages],
            "epoch_sum": list(self._epoch_sum) if self._epoch_sum is not None else None,
            "epoch_batches": self._epoch_batches,
            "epochs_completed": self._epochs_completed,
        }

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        if self.method != "dwa":
            if state not in (None, {}):
                raise ValueError("only DWA scalarizers accept scalarizer checkpoint state")
            return
        if not isinstance(state, Mapping):
            raise TypeError("DWA resume requires saved scalarizer state")
        if state.get("method") != "dwa" or state.get("version") != 1:
            raise ValueError("checkpoint does not contain supported DWA scalarizer state")
        temperature = _finite_number(state.get("temperature"), name="DWA state temperature")
        if temperature != self._temperature:
            raise ValueError("DWA checkpoint temperature does not match the active configuration")

        names = state.get("family_names")
        if names is not None:
            if not isinstance(names, (tuple, list)) or any(not isinstance(name, str) for name in names):
                raise ValueError("DWA checkpoint family_names must be a string sequence")
            self._family_names = tuple(names)
        previous = state.get("previous_averages", [])
        if not isinstance(previous, list) or len(previous) > 2:
            raise ValueError("DWA checkpoint must contain at most two completed epoch means")
        self._previous_averages = [
            [_finite_number(value, name="DWA history mean") for value in row]
            for row in previous
        ]
        if self._family_names is not None and any(
            len(row) != len(self._family_names) for row in self._previous_averages
        ):
            raise ValueError("DWA checkpoint history does not match its family names")

        epoch_batches = state.get("epoch_batches", 0)
        if not isinstance(epoch_batches, int) or epoch_batches < 0:
            raise ValueError("DWA checkpoint epoch_batches must be a non-negative integer")
        epoch_sum = state.get("epoch_sum")
        if epoch_batches == 0:
            if epoch_sum is not None:
                raise ValueError("DWA checkpoint has an epoch sum without any epoch batches")
            self._epoch_sum = None
        else:
            if not isinstance(epoch_sum, (tuple, list)):
                raise ValueError("DWA checkpoint is missing its partial epoch sum")
            self._epoch_sum = [
                _finite_number(value, name="DWA partial epoch sum") for value in epoch_sum
            ]
            if self._family_names is None or len(self._epoch_sum) != len(self._family_names):
                raise ValueError("DWA partial epoch sum does not match its family names")
        self._epoch_batches = epoch_batches
        epochs_completed = state.get("epochs_completed", 0)
        if not isinstance(epochs_completed, int) or epochs_completed < len(self._previous_averages):
            raise ValueError("DWA checkpoint epochs_completed is invalid")
        self._epochs_completed = epochs_completed


class OuterAggregator:
    """Select one update direction from an ordered matrix of objective gradients."""

    _METHODS: ClassVar[set[str]] = {"sum", "torchjd_config", "upgrad", "cagrad"}

    def __init__(self, settings: Mapping[str, Any] | None = None) -> None:
        self.method, options = _setting(settings, default="sum", supported=self._METHODS)
        self.family_vjp = str((settings or {}).get("family_vjp", "separate"))
        if self.family_vjp not in {"separate", "batched", "factored", "joint_selected_family_field"}:
            raise ValueError(
                "family_vjp must be 'separate', 'batched', 'factored' or 'joint_selected_family_field'"
            )
        default_chunk = 2 if self.family_vjp == "joint_selected_family_field" else 1
        self.vjp_chunk_size = int((settings or {}).get("vjp_chunk_size", default_chunk))
        if self.vjp_chunk_size not in (1, 2, 3):
            raise ValueError("vjp_chunk_size must be 1, 2 or 3")
        if self.family_vjp in {"batched", "factored", "joint_selected_family_field"} and self.method != "torchjd_config":
            raise ValueError("batched and factored family VJPs require torchjd_config")
        if self.family_vjp == "joint_selected_family_field" and self.vjp_chunk_size != 2:
            raise ValueError("joint_selected_family_field requires vjp_chunk_size=2")
        self._c = 0.5
        if self.method == "cagrad":
            self._c = _finite_number(options.get("c", 0.5), name="cagrad.c")
            if self._c < 0:
                raise ValueError("cagrad.c must be non-negative")

    def __call__(self, gradients: Tensor) -> tuple[Tensor, dict[str, Any]]:
        return self._aggregate(gradients)

    def _aggregate(
        self, gradients: Tensor, *, row_norms: Tensor | None = None, row_gram: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Any]]:
        if not isinstance(gradients, Tensor) or gradients.ndim != 2 or gradients.shape[0] == 0:
            raise ValueError("outer aggregation expects a tensor with shape [N, P], N >= 1")
        if gradients.shape[1] == 0 or not gradients.is_floating_point():
            raise ValueError("outer gradients must be non-empty real vectors")
        if not bool(torch.isfinite(gradients).all()):
            raise FloatingPointError("outer objective gradient contains non-finite values")

        if self.method == "sum":
            direction = gradients.sum(dim=0)
        elif self.method == "torchjd_config":
            try:
                from torchjd.aggregation import ConFIG
            except ImportError as error:
                raise ImportError(
                    "outer method='torchjd_config' requires TorchJD 0.17.1; "
                    "install phycoflow-reconstruction[multitask]"
                ) from error
            direction = ConFIG()(gradients)
        elif self.method == "upgrad":
            try:
                from torchjd.aggregation import UPGrad
            except ImportError as error:
                raise ImportError(
                    "outer method='upgrad' requires TorchJD and its quadprog projector extra; "
                    "install phycoflow-reconstruction[multitask]"
                ) from error
            direction = UPGrad()(gradients)
        else:
            try:
                from torchjd.aggregation import CAGrad
            except ImportError as error:
                raise ImportError(
                    "outer method='cagrad' requires TorchJD and its CAGrad extra; "
                    "install phycoflow-reconstruction[multitask]"
                ) from error
            direction = CAGrad(c=self._c)(gradients)

        if not isinstance(direction, Tensor) or direction.shape != (gradients.shape[1],):
            raise ValueError("outer aggregator returned a direction with the wrong shape")
        if not bool(torch.isfinite(direction).all()):
            raise FloatingPointError(
                f"outer method {self.method!r} returned a non-finite direction; refusing update"
            )

        return direction, _gradient_diagnostics(
            gradients, direction, method=self.method, row_norms=row_norms, row_gram=row_gram
        )


class EndpointBoundary:
    """Separate descriptor derivatives from model VJPs at live reconstruction endpoints."""

    def __init__(self) -> None:
        self.selected: list[tuple[Tensor, Tensor]] = []
        self.complement: list[tuple[Tensor, Tensor]] = []
        self.parameter_rows = None
        self.probe = None

    def defer_probe(self, losses, pending, endpoints):
        """Append calibration cotangents to the same replay as the objective."""
        self.probe = (pending, [
            torch.autograd.grad(loss, endpoints, allow_unused=True, retain_graph=True)
            if loss.requires_grad else (None,) * len(endpoints)
            for loss in losses.values()
        ])

    def leaf(self, value: Tensor, *, complement: bool = False) -> Tensor:
        if not value.requires_grad:
            raise ValueError("factored endpoint must retain its model graph")
        leaf = value.detach().requires_grad_(True)
        (self.complement if complement else self.selected).append((value, leaf))
        return leaf

    def rows(self, losses: list[Tensor], parameters: list[nn.Parameter], *,
             chunk_size: int, include_complement: bool = False) -> Tensor:
        """Reference schedule: reverse family rows, then the complete field row separately."""
        pairs = self.selected + (self.complement if include_complement else [])
        cotangents = self.cotangents(losses, include_complement=include_complement)
        scope = "round7_field_model_reverse" if include_complement else "round7_selected_model_reverse"
        return torch.cat([
            self._model_rows(cotangents[start:start + chunk_size], parameters, pairs=pairs, scope=scope)
            for start in range(0, len(losses), chunk_size)
        ], dim=0)

    def cotangents(self, losses: list[Tensor], *,
                   include_complement: bool = False) -> list[tuple[Tensor | None, ...]]:
        """Construct descriptor cotangents without traversing any live model graph."""
        pairs = self.selected + (self.complement if include_complement else [])
        if not pairs or not losses:
            raise ValueError("factored VJP requires endpoints and losses")
        leaves = [leaf for _, leaf in pairs]
        with torch.autograd.profiler.record_function("round7_descriptor_reverse"):
            return [torch.autograd.grad(loss, leaves, retain_graph=True, allow_unused=True)
                    for loss in losses]

    def joint_selected_family_field_rows(
        self, family_losses: list[Tensor], parameters: list[nn.Parameter], *,
        field_loss: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Reverse [State, Scale], then [Shape, field] on selected endpoints only.

        The field cotangent uses the existing detached-multiplier scalar. Its
        complement contribution is reversed once and added to its selected row.
        All endpoint cotangents exist before the first model reversal; ConFIG
        still receives the three complete, fresh parameter-space family rows.
        """
        if len(family_losses) != 3:
            raise ValueError("joint selected VJP requires three ordered family losses")
        family_cotangents = self.cotangents(family_losses)
        field_cotangent = None
        if field_loss is not None:
            field_cotangent, = self.cotangents([field_loss], include_complement=True)
            if not any(value is not None for value in field_cotangent):
                raise ValueError("objective does not depend on any registered endpoint")

        if self.parameter_rows is not None:
            if self.complement:
                raise ValueError("block replay requires complete physical support")
            rows = list(family_cotangents)
            if field_cotangent is not None:
                rows.append(field_cotangent)
            count = len(rows)
            if self.probe is not None:
                pending, probes = self.probe
                rows.extend(probes)
            matrix = self.parameter_rows(rows, parameters)
            if self.probe is not None:
                norms = torch.linalg.vector_norm(matrix[count:].double(), dim=1).tolist()
                pending.update(zip(pending, norms, strict=True))
            return matrix[:3], matrix[3] if field_cotangent is not None else None

        first_rows = self._model_rows(
            family_cotangents[:2], parameters, pairs=self.selected,
            scope="round11_selected_model_reverse",
        )
        second_cotangents = [family_cotangents[2]]
        if field_cotangent is not None:
            second_cotangents.append(field_cotangent[:len(self.selected)])
        second_rows = self._model_rows(
            second_cotangents, parameters, pairs=self.selected,
            scope="round11_selected_model_reverse",
        )
        family_rows = torch.cat((first_rows, second_rows[:1]), dim=0)
        if field_cotangent is None:
            return family_rows, None

        field_row = second_rows[1]
        complement_cotangent = field_cotangent[len(self.selected):]
        if any(value is not None for value in complement_cotangent):
            complement_row = self._model_rows(
                [complement_cotangent], parameters, pairs=self.complement,
                scope="round11_complement_model_reverse",
            )[0]
            field_row = field_row + complement_row
        return family_rows, field_row

    @staticmethod
    def _model_rows(
        cotangents: list[tuple[Tensor | None, ...]], parameters: list[nn.Parameter], *,
        pairs: list[tuple[Tensor, Tensor]], scope: str,
    ) -> Tensor:
        # Structural zeros stay out of model reversal: in particular, a Shape
        # row never causes complement reconstruction to enter a batched VJP.
        active = [i for i in range(len(pairs)) if any(row[i] is not None for row in cotangents)]
        if not active:
            raise ValueError("objective does not depend on any registered endpoint")
        outputs = [pairs[i][0] for i in active]
        seeds = [torch.stack([row[i] if row[i] is not None else torch.zeros_like(pairs[i][1])
                              for row in cotangents]) for i in active]
        with torch.autograd.profiler.record_function(scope):
            if len(cotangents) == 1:
                grads = torch.autograd.grad(outputs, parameters, grad_outputs=[value[0] for value in seeds],
                                            retain_graph=True, allow_unused=True)
                grads = [None if value is None else value.unsqueeze(0) for value in grads]
            else:
                grads = torch.autograd.grad(outputs, parameters, grad_outputs=seeds,
                                            is_grads_batched=True, retain_graph=True, allow_unused=True)
        parts = []
        for parameter, gradient in zip(parameters, grads):
            if gradient is None:
                gradient = torch.zeros((len(cotangents), *parameter.shape), device=parameter.device,
                                       dtype=parameter.dtype)
            if torch.is_complex(gradient):
                # A complement-only VJP can return a lazy conjugate even
                # when the combined reference VJP has already resolved it.
                gradient = torch.view_as_real(gradient.resolve_conj())
            parts.append(gradient.reshape(len(cotangents), -1))
        return torch.cat(parts, dim=1)


def batched_family_gradients(losses: list[Tensor], parameters: list[nn.Parameter]) -> Tensor:
    """Compute fresh family parameter rows with one batched autograd call."""
    values = torch.stack([loss.reshape(()) for loss in losses])
    count = len(losses)
    rows = torch.autograd.grad(
        values, parameters, grad_outputs=torch.eye(count, device=values.device, dtype=values.dtype),
        is_grads_batched=True, retain_graph=True, allow_unused=True,
    )
    parts = []
    for parameter, gradient in zip(parameters, rows):
        if gradient is None:
            gradient = torch.zeros((count, *parameter.shape), device=parameter.device, dtype=parameter.dtype)
        if torch.is_complex(gradient):
            gradient = torch.view_as_real(gradient)
        parts.append(gradient.reshape(count, -1))
    return torch.cat(parts, dim=1)


def _gradient_diagnostics(
    gradients: Tensor, direction: Tensor, *, method: str,
    row_norms: Tensor | None = None, row_gram: Tensor | None = None,
) -> dict[str, Any]:
    measured = gradients.detach().to(dtype=torch.float64)
    direction64 = direction.detach().to(dtype=torch.float64)
    norms = torch.linalg.vector_norm(measured, dim=1) if row_norms is None else row_norms
    safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
    if row_gram is None:
        units = measured / safe_norms[:, None]
        pairwise_products = units @ units.T
    else:
        # Only diagnostics use this identity. TorchJD still receives the
        # original FP64 rows and performs its original wide pseudoinverse.
        pairwise_products = row_gram / (safe_norms[:, None] * safe_norms[None, :])
    # For a joint update this summary compares the first task with the sum of the rest.
    # Individual conflicts are retained in the ordered pairwise matrix.
    remaining = measured[1:].sum(dim=0)
    denominator = norms[0] * torch.linalg.vector_norm(remaining)
    positive = denominator > 0
    cosine = torch.where(
        positive,
        torch.dot(measured[0], remaining) / torch.where(positive, denominator, torch.ones_like(denominator)),
        torch.zeros_like(denominator),
    )
    count = gradients.shape[0]
    observed = torch.cat((
        norms,
        cosine.reshape(1),
        pairwise_products.reshape(-1),
        torch.linalg.vector_norm(direction64).reshape(1),
        measured @ direction64,
    )).cpu().tolist()
    pairwise_end = count + 1 + count * count
    pairwise = observed[count + 1 : pairwise_end]
    return {
        "method": method,
        "gradient_norms": observed[:count],
        "gradient_cosine": observed[count],
        "pairwise_gradient_cosines": [pairwise[i * count : (i + 1) * count] for i in range(count)],
        "direction_norm": observed[pairwise_end],
        "directional_products": observed[pairwise_end + 1 :],
    }


def modular_objective_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loss: Tensor,
    coherence_loss: Tensor | Mapping[str, Tensor],
    *,
    aggregator: OuterAggregator,
    data_weight: float,
    coherence_weight: float,
    grad_clip: float | None,
) -> dict[str, Any]:
    """Aggregate RF with a coherence scalar or separate families, then update once."""
    data_coefficient = _finite_number(data_weight, name="data_weight")
    coherence_coefficient = _finite_number(coherence_weight, name="coherence_weight")
    joint = isinstance(coherence_loss, Mapping)
    coherence_losses = dict(coherence_loss) if joint else {"coherence": coherence_loss}
    if any(
        not isinstance(name, str) or not name or name == "data_retention"
        for name in coherence_losses
    ):
        raise ValueError("coherence objective names must be non-empty and distinct from data_retention")
    losses = {"data_retention": data_loss, **coherence_losses}
    for name, loss in losses.items():
        if not isinstance(loss, Tensor) or loss.numel() != 1 or not loss.is_floating_point():
            raise TypeError(f"{name} must be a real scalar tensor")
        if not bool(torch.isfinite(loss.detach()).all()):
            raise FloatingPointError(f"{name} is non-finite")

    parameters = _trainable_parameters(model)
    optimizer.zero_grad(set_to_none=True)
    active: dict[str, Tensor] = {}
    for name, loss in losses.items():
        coefficient = data_coefficient if name == "data_retention" else coherence_coefficient
        if coefficient != 0.0:
            active[name] = _flat_gradient(coefficient * loss, parameters)
    if not active:
        raise ValueError("modular update requires at least one active objective")
    gradients = torch.stack(list(active.values()))
    if not bool(torch.isfinite(gradients).all()):
        raise FloatingPointError("post-training objective gradient contains non-finite values")

    single_objective = len(active) == 1
    if single_objective:
        direction = gradients[0]
        aggregation_diagnostics = _gradient_diagnostics(
            gradients, direction, method="single_objective"
        )
    else:
        direction, aggregation_diagnostics = aggregator(gradients)
    if direction.shape != (gradients.shape[1],) or not bool(torch.isfinite(direction).all()):
        raise FloatingPointError("outer aggregator returned an invalid direction; refusing update")
    aggregation_diagnostics["objective_names"] = list(active)

    clipped_norm = None
    assigned_direction = direction
    if grad_clip:
        # The flat vector stores complex gradients as real/imaginary coordinates. Clipping it
        # preserves the global norm while avoiding a real cast of complex parameter gradients.
        clip_parameter = nn.Parameter(direction.detach(), requires_grad=False)
        clip_parameter.grad = direction.detach()
        clipped_norm = float(
            stable_clip_grad_norm_(clip_parameter, float(grad_clip)).detach().cpu()
        )
        assigned_direction = clip_parameter.grad
    _assign_flat_gradient(parameters, assigned_direction)
    optimizer.step()

    zero = torch.zeros_like(direction)
    data_gradient = active.get("data_retention", zero).detach().to(dtype=torch.float64)
    coherence_gradient = sum(
        (
            gradient.detach().to(dtype=torch.float64)
            for name, gradient in active.items()
            if name != "data_retention"
        ),
        torch.zeros_like(data_gradient),
    )
    data_norm = float(torch.linalg.vector_norm(data_gradient).cpu())
    coherence_norm = float(torch.linalg.vector_norm(coherence_gradient).cpu())
    denominator = data_norm * coherence_norm
    cosine = (
        float(torch.dot(data_gradient, coherence_gradient).cpu()) / denominator
        if denominator > 0 else 0.0
    )
    return {
        "update_mode": "modular_single_objective" if single_objective else "multitask_modular",
        "optimization_route": "modular",
        "aggregation_scope": "joint" if joint else "hierarchical",
        "outer_method": aggregator.method,
        "data_grad_norm": data_norm,
        "coherence_grad_norm": coherence_norm,
        "gradient_cosine": cosine,
        "gradient_conflict": cosine < 0.0,
        "combined_grad_norm": aggregation_diagnostics["direction_norm"],
        "directional_products": aggregation_diagnostics["directional_products"],
        "clip_input_norm": clipped_norm,
        "config_fallback_used": False,
        "outer_aggregation": aggregation_diagnostics,
    }
