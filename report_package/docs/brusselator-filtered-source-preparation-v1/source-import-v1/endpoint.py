"""Differentiable Brusselator output filtering; separate from archived controls."""

import torch

from cases.canonical_extension.model import model_inputs
from cases.kolmogorov.scale_metrics import periodic_resample


def filtered_endpoint(model, batch, prediction, *, grid=32):
    """Filter a normalized endpoint and restore sensors without detaching gradients.

    This defines only the output operator. It does not import source weights,
    change a sampler, or establish source competitiveness.
    """
    if model.case != "brusselator":
        raise ValueError("filtered endpoint is defined for Brusselator only")
    values, mask, _ = model.conditioning(model_inputs(batch))
    n = values.shape[-1]
    if type(grid) is not int or grid < 2 or grid % 2 or grid > n:
        raise ValueError("filter grid must be an even integer within the native grid")
    expected = (values.shape[0], values.shape[-2] * n, values.shape[1])
    if prediction.shape != expected:
        raise ValueError("endpoint shape differs from the full native two-field grid")
    fields = prediction.transpose(1, 2).reshape_as(values)
    filtered = periodic_resample(periodic_resample(fields, grid), n)
    result = filtered * (1 - mask) + values * mask
    if not torch.isfinite(result).all():
        raise FloatingPointError("nonfinite filtered endpoint")
    return result.flatten(2).transpose(1, 2)
