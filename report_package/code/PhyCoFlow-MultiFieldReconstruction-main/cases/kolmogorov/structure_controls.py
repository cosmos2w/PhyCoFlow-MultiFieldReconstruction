"""Explicit inference-only filtering and independent vorticity-feature checks."""

import math

import torch
from physical_metrics import derivative
from scale_metrics import periodic_resample


def lowpass_control(fields, *, cutoff, observations=None):
    if fields.ndim != 4 or fields.shape[-2] != fields.shape[-1]:
        raise ValueError("square [B,C,H,W] fields required")
    if cutoff is None:
        result = fields.clone()
    else:
        n = fields.shape[-1]
        if not isinstance(cutoff, int) or not 0 < cutoff <= n // 2:
            raise ValueError("cutoff must be a positive integer up to half the grid size")
        k = torch.fft.fftfreq(n, d=1 / n, device=fields.device)
        keep = (k[:, None].abs() < cutoff) & (k[None, :].abs() < cutoff)
        result = torch.fft.ifft2(torch.fft.fft2(fields) * keep).real
    if observations is not None:
        indices, field_ids, values = observations
        flat = result.flatten(2).transpose(1, 2).contiguous()
        flat[torch.arange(fields.shape[0], device=fields.device)[:, None], indices, field_ids] = (
            values.to(flat)
        )
        result = flat.transpose(1, 2).reshape_as(fields)
    return result


def structure_measures(prediction, reference, *, train_vorticity_rms):
    if not math.isfinite(train_vorticity_rms) or train_vorticity_rms <= 0:
        raise ValueError("positive training-only vorticity scale required")
    if prediction.shape != reference.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("matched [B,3,H,W] physical fields required")
    result = {}
    common = min(64, prediction.shape[-1])
    for prefix, a, b in (
        ("", prediction, reference),
        (
            f"common{common}_",
            periodic_resample(prediction, common),
            periodic_resample(reference, common),
        ),
    ):
        wa = derivative(a[:, 1], -1) - derivative(a[:, 0], -2)
        wb = derivative(b[:, 1], -1) - derivative(b[:, 0], -2)
        for multiple in (1, 2):
            errors = []
            for sign in (-1, 1):
                ma = sign * wa > multiple * train_vorticity_rms
                mb = sign * wb > multiple * train_vorticity_rms
                intersection = (ma & mb).sum((-2, -1)).to(a.dtype)
                union = (ma | mb).sum((-2, -1))
                errors.append(torch.where(union > 0, 1 - intersection / union.clamp_min(1), 0))
            result[f"{prefix}vortex_overlap_error_{multiple}sigma"] = torch.stack(errors).mean(0)
        tail = wb.abs() > 2 * train_vorticity_rms
        result[f"{prefix}reference_vorticity_tail_fraction"] = tail.to(a.dtype).mean((-2, -1))
        result[f"{prefix}vorticity_tail_contribution_relative_l2"] = (
            ((wa - wb).square() * tail).mean((-2, -1)) / wb.square().mean((-2, -1)).clamp_min(1e-12)
        ).sqrt()
    return result
