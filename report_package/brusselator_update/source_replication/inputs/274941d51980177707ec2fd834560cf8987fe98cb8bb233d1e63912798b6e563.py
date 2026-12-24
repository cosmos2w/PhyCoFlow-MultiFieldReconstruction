"""Snapshot-only constraints; not a replacement for the unsteady momentum PDE.

The divergence-free Kolmogorov forcing contributes zero to pressure Poisson.
Use the same conservative divergence-of-advection diagnostic as physical_metrics.
Neither dense targets nor sample_context (including DNS derivatives) are read.
"""

from __future__ import annotations

import math

import torch

from phycoflow_reconstruction.contracts import LossBundle
from phycoflow_reconstruction.physics.operators import (
    periodic_derivative,
    periodic_laplacian_2d,
    reshape_fields,
)


class KolmogorovStaticPhysics:
    required_query_layout = "full_grid"

    def __init__(self, settings, data_spec, normalizer):
        if data_spec.field_names != ("u", "v", "p") or len(data_spec.logical_shape) != 2:
            raise ValueError("Kolmogorov static physics requires full 2-D u,v,p fields")
        self.data_spec, self.normalizer = data_spec, normalizer
        self.domain_length = float(settings.get("domain_length", 2 * math.pi))
        names = ("divergence", "pressure_poisson", "pressure_gauge")
        if set(settings.get("weights", {})) - set(names):
            raise ValueError("unknown static-constraint weight")
        self.weights = {
            k: float(settings.get("weights", {}).get(k, 1.0)) for k in names
        }
        if (
            not math.isfinite(self.domain_length)
            or self.domain_length <= 0
            or any(not math.isfinite(v) or v < 0 for v in self.weights.values())
            or not any(self.weights.values())
        ):
            raise ValueError("finite positive domain length and nonzero nonnegative weights required")

    def residuals(self, prediction, batch):
        if not bool(batch.query_valid_mask.all()):
            raise ValueError("Kolmogorov static physics requires a complete valid grid")
        expected = torch.arange(prediction.shape[1], device=prediction.device)
        ids = batch.metadata.get("query_indices")
        if ids is not None and not torch.equal(ids.to(expected.device), expected.expand_as(ids)):
            raise ValueError("Kolmogorov static physics requires canonical full-grid point ordering")
        fields = reshape_fields(self.normalizer.decode(prediction), self.data_spec.logical_shape)
        u, v, p = fields.unbind(1)

        def dx(a):
            return periodic_derivative(a, axis=-1, domain_length=self.domain_length)

        def dy(a):
            return periodic_derivative(a, axis=-2, domain_length=self.domain_length)

        ux, uy, vx, vy = dx(u), dy(u), dx(v), dy(v)
        return {
            "divergence": ux + vy,
            "pressure_poisson": periodic_laplacian_2d(p, self.domain_length)
            + dx(u * ux + v * uy)
            + dy(u * vx + v * vy),
            "pressure_gauge": p.mean((-2, -1)),
        }

    def loss(self, prediction, batch):
        terms = {k: v.square().mean() for k, v in self.residuals(prediction, batch).items()}
        return LossBundle(
            sum(self.weights[k] * v for k, v in terms.items()),
            {f"physics_{k}": v for k, v in terms.items()},
            diagnostics={
                "temporal_derivative_source": "none",
                "information_regime": "static_constraints_only",
                "units": "physical_units",
                "boundary_operator": "periodic_spectral",
            },
        )

    @torch.no_grad()
    def evaluate(self, prediction, batch):
        return {
            **{
                f"{k}_rms": float(v.square().mean().sqrt())
                for k, v in self.residuals(prediction, batch).items()
            },
            "temporal_derivative_source": "none",
        }
