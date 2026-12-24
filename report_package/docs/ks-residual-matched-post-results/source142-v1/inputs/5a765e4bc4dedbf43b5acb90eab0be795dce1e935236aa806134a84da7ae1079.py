"""Observation-only interpolation and alias-controlled smoothing sensitivity."""

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from cases.canonical_extension.auxiliary import spatial_resample
from cases.canonical_extension.metrics import brusselator_metrics, ks_metrics
from cases.canonical_extension.model import model_inputs
from cases.kolmogorov.scale_metrics import periodic_resample


@torch.no_grad()
def fourier_cubic_reconstruct(model, batch, *, times):
    if model.case != "ks":
        raise ValueError("Fourier-space/cubic-time interpolation is the KS control only")
    values, mask, _ = model.conditioning(model_inputs(batch))
    times = torch.as_tensor(times, dtype=torch.float64).cpu().numpy()
    if (
        times.shape != (values.shape[-2],)
        or not np.isfinite(times).all()
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("finite strictly increasing physical times required")
    result = []
    for i in range(values.shape[0]):
        present = mask[i, 0].bool()
        ti = present.any(-1).nonzero().flatten()
        xi = present.any(-2).nonzero().flatten()
        if len(ti) < 4:
            raise ValueError("cubic-time control requires at least four observed times")
        sampled = values[i, 0][ti[:, None], xi[None, :]].double()
        spatial = spatial_resample(sampled, values.shape[-1]).cpu().numpy()
        spline = CubicSpline(
            times[ti.cpu().numpy()], spatial, axis=0, bc_type="not-a-knot", extrapolate=False
        )
        result.append(torch.as_tensor(spline(times), device=values.device, dtype=values.dtype))
    dense = torch.stack(result)[:, None]
    dense = dense * (1 - mask) + values * mask
    if not torch.isfinite(dense).all():
        raise FloatingPointError("nonfinite interpolation control")
    return dense.flatten(2).transpose(1, 2)


@torch.no_grad()
def smooth_reconstruct(model, batch, prediction, *, grid):
    values, mask, _ = model.conditioning(model_inputs(batch))
    fields = prediction.transpose(1, 2).reshape_as(values)
    n = values.shape[-1]
    if grid > n:
        raise ValueError("smoothing grid cannot exceed native spatial resolution")
    if model.case == "ks":
        filtered = spatial_resample(spatial_resample(fields, grid), n)
    else:
        filtered = periodic_resample(periodic_resample(fields, grid), n)
    result = filtered * (1 - mask) + values * mask
    if not torch.isfinite(result).all():
        raise FloatingPointError("nonfinite observation-preserving smoothing control")
    return result.flatten(2).transpose(1, 2)


@torch.no_grad()
def common_band_metrics(data, prediction, batch, *, grids):
    a, b = [
        data.normalizer.decode(f)
        .transpose(1, 2)
        .reshape(f.shape[0], len(data.spec.field_names), *data.logical_shape)
        .double()
        for f in (prediction, batch.target_fields)
    ]
    n = a.shape[-1]
    modes = torch.fft.fftfreq(n, d=1 / n, device=a.device, dtype=a.dtype)
    result = {}
    for grid in grids:
        if grid > n or grid < 4 or grid % 2:
            raise ValueError(
                "common spatial grid must be even, at least four and no larger than native"
            )
        if data.case == "ks":
            left, right = [spatial_resample(f[:, 0], grid) for f in (a, b)]
            values = ks_metrics(
                left,
                right,
                times=data.times,
                domain_length=data.metadata["domain_length"],
                field_scale=float(data.normalizer.scale[0]),
            )
            powers = [
                torch.fft.fft(f[:, 0], dim=-1, norm="forward").abs().square().mean(1)
                for f in (a, b)
            ]
            tail = modes.abs() >= grid / 2
            total = modes != 0
        else:
            left, right = [periodic_resample(f, grid) for f in (a, b)]
            td = (
                batch.metadata["sample_context"]["physics"]["temporal_derivative"]
                .to(a)
                .transpose(1, 2)
                .reshape_as(a)
            )
            values = brusselator_metrics(
                left,
                right,
                temporal_derivative=periodic_resample(td, grid),
                domain_length=data.metadata["domain_length"],
                field_scales=data.normalizer.scale,
            )
            powers = [torch.fft.fft2(f, norm="forward").abs().square().flatten(2) for f in (a, b)]
            tail = (
                (modes[:, None].abs() >= grid / 2) | (modes[None, :].abs() >= grid / 2)
            ).flatten()
            total = ((modes[:, None] != 0) | (modes[None, :] != 0)).flatten()
        result.update({f"common{grid}_{k}": v for k, v in values.items()})
        for prefix, power in zip(("", "target_"), powers):
            fraction = power[..., tail].sum(-1) / power[..., total].sum(-1).clamp_min(1e-12)
            result[f"{prefix}tail{grid}_power_fraction"] = (
                fraction if data.case == "ks" else fraction.mean(-1)
            )
    return result
