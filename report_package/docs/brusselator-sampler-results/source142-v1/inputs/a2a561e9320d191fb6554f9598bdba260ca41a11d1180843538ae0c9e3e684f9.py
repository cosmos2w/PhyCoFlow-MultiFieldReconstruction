"""Periodic Navier--Stokes residual with explicitly assisted time derivatives."""

from __future__ import annotations

import math

import torch

from phycoflow_reconstruction.contracts import LossBundle
from phycoflow_reconstruction.physics.operators import (
    periodic_derivative,
    periodic_laplacian_2d,
    reshape_fields,
)


class KolmogorovPhysics:
    required_query_layout = "full_grid"

    def __init__(self, settings, data_spec, normalizer):
        if data_spec.field_names != ("u", "v", "p") or len(data_spec.logical_shape) != 2:
            raise ValueError("Kolmogorov physics requires full 2-D u,v,p fields")
        source = settings.get("temporal_derivative_source", "paired_finite_difference")
        if source not in {"paired_finite_difference", "DNS_instantaneous_vorticity_RHS"}:
            raise ValueError("snapshot physics requires a supported supervised temporal source")
        self.temporal_derivative_source = source
        self.data_spec, self.normalizer = data_spec, normalizer
        self.domain_length = float(settings.get("domain_length", 2 * math.pi))
        self.weights = {
            k: float(settings.get("weights", {}).get(k, 1.0))
            for k in ("momentum_u", "momentum_v", "divergence", "pressure_gauge")
        }
        if self.domain_length <= 0 or any(v < 0 for v in self.weights.values()):
            raise ValueError("domain length must be positive and weights nonnegative")

    def residuals(self, prediction, batch):
        context = batch.metadata.get("sample_context", {})
        derivative = context.get("physics", {}).get("temporal_derivative")
        conditions = context.get("conditions")
        if not isinstance(derivative, torch.Tensor) or not isinstance(conditions, torch.Tensor):
            raise TypeError("Kolmogorov residual requires temporal_derivative and conditions")
        if not bool(batch.query_valid_mask.all()):
            raise ValueError("Kolmogorov physics requires a complete valid grid")
        expected = torch.arange(prediction.shape[1], device=prediction.device)
        ids = batch.metadata.get("query_indices")
        if ids is not None and not torch.equal(ids.to(expected.device), expected.expand_as(ids)):
            raise ValueError("Kolmogorov physics requires canonical full-grid point ordering")
        fields = reshape_fields(self.normalizer.decode(prediction), self.data_spec.logical_shape)
        dt = reshape_fields(derivative.to(prediction), self.data_spec.logical_shape)
        c = conditions.to(prediction)
        if c.shape != (prediction.shape[0], 3) or bool((c[:, 0] <= 0).any()):
            raise ValueError("conditions must be [B,3]: positive Re, amplitude, wavenumber")
        u, v, p = fields.unbind(1)

        def dx(a):
            return periodic_derivative(a, axis=-1, domain_length=self.domain_length)

        def dy(a):
            return periodic_derivative(a, axis=-2, domain_length=self.domain_length)

        y = (
            torch.arange(u.shape[-2], device=u.device, dtype=u.dtype)
            * self.domain_length
            / u.shape[-2]
        )
        force = c[:, 1, None, None] * torch.sin(c[:, 2, None, None] * y[None, :, None])
        viscosity = 1 / c[:, 0, None, None]
        return {
            "momentum_u": dt[:, 0]
            + u * dx(u)
            + v * dy(u)
            + dx(p)
            - viscosity * periodic_laplacian_2d(u, self.domain_length)
            - force,
            "momentum_v": dt[:, 1]
            + u * dx(v)
            + v * dy(v)
            + dy(p)
            - viscosity * periodic_laplacian_2d(v, self.domain_length),
            "divergence": dx(u) + dy(v),
            "pressure_gauge": p.mean((-2, -1)),
        }

    def loss(self, prediction, batch):
        residuals = self.residuals(prediction, batch)
        terms = {name: value.square().mean() for name, value in residuals.items()}
        return LossBundle(
            sum(self.weights[name] * value for name, value in terms.items()),
            {f"physics_{name}": value for name, value in terms.items()},
            diagnostics={
                "temporal_derivative_source": self.temporal_derivative_source,
                "units": "physical_units",
                "boundary_operator": "periodic_spectral",
            },
        )

    @torch.no_grad()
    def evaluate(self, prediction, batch):
        result = {
            f"{name}_rms": float(value.square().mean().sqrt())
            for name, value in self.residuals(prediction, batch).items()
        }
        result["temporal_derivative_source"] = self.temporal_derivative_source
        return result


def build_physics_provider(settings, data_spec, normalizer):
    return KolmogorovPhysics(settings, data_spec, normalizer)
