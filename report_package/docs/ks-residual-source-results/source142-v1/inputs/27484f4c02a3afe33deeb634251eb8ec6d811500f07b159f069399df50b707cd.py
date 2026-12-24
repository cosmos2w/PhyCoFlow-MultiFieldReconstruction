"""Separately versioned KS diffusion around an observation-only strong control."""

import math
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn

from cases.canonical_extension.model import CanonicalDiffusion, model_inputs
from cases.canonical_extension.supplement import fourier_cubic_reconstruct


def strong_conditioning(core, batch, times):
    """Reuse the frozen regular-grid validator and Fourier/cubic control."""
    batch = model_inputs(batch)
    control = SimpleNamespace(
        case="ks", conditioning=lambda b: CanonicalDiffusion.conditioning(core, b)
    )
    values, mask, _ = control.conditioning(batch)
    context = fourier_cubic_reconstruct(control, batch, times=times)
    return values, mask, context.transpose(1, 2).reshape_as(values)


class _ResidualCore(CanonicalDiffusion):
    def __init__(self, logical_shape, *, times, **settings):
        super().__init__("ks", logical_shape, **settings)
        self.register_buffer("physical_times", torch.as_tensor(times).double().clone())

    def conditioning(self, batch):
        values, mask, context = strong_conditioning(self, batch, self.physical_times)
        # Observed interpolation residuals are exactly zero. The U-Net receives
        # the observation-derived full-field context, never the dense target.
        return torch.zeros_like(values), mask, context


class KSResidualDiffusion(nn.Module):
    """Full-field public outputs, standardized interpolation residual internally."""

    def __init__(self, logical_shape, *, times, residual_scale, **settings):
        super().__init__()
        if not math.isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError("residual scale must be finite and positive")
        self.case, self.num_fields = "ks", 1
        self.core = _ResidualCore(logical_shape, times=times, **settings)
        self.register_buffer(
            "residual_scale", torch.tensor(float(residual_scale), dtype=torch.float64)
        )

    def conditioning(self, batch):
        return strong_conditioning(self.core, batch, self.core.physical_times)

    def decode_residual(self, batch, residual):
        values, mask, context = self.conditioning(batch)
        field = context + self.residual_scale.to(residual) * residual.transpose(1, 2).reshape_as(
            values
        )
        return torch.where(mask.bool(), values, field).flatten(2).transpose(1, 2)

    def training_loss(self, batch):
        _, _, context = self.conditioning(batch)
        residual = (
            batch.target_fields - context.flatten(2).transpose(1, 2)
        ) / self.residual_scale.to(batch.target_fields)
        return self.core.training_loss(replace(model_inputs(batch), target_fields=residual))

    def differentiable_reconstruct(self, batch, *, steps=8, generator=None):
        residual = self.core.differentiable_reconstruct(
            model_inputs(batch), steps=steps, generator=generator
        )
        return self.decode_residual(batch, residual)
