"""Full-grid turbulence diagnostics; no coherence-family estimators are used here.

Input fields are physical [B,3,H,W] on the 2pi-periodic square. Outputs retain
the sample axis so snapshots can be clustered by trajectory during inference.
"""

from __future__ import annotations

import math

import torch

from phycoflow_reconstruction.physics.operators import periodic_derivative, periodic_laplacian_2d


def derivative(a, axis):
    return periodic_derivative(a, axis=axis, domain_length=2 * math.pi)


def relative_l2(a, b):
    dims = tuple(range(1, a.ndim))
    return ((a - b).square().mean(dims) / b.square().mean(dims).clamp_min(1e-12)).sqrt()


def energy_spectrum(fields):
    """Shell SUM, not shell average; the sum equals mean kinetic energy."""
    height, width = fields.shape[-2:]
    ky = torch.fft.fftfreq(height, d=1 / height, device=fields.device, dtype=fields.dtype)
    kx = torch.fft.fftfreq(width, d=1 / width, device=fields.device, dtype=fields.dtype)
    shells = (ky[:, None].square() + kx[None, :].square()).sqrt().floor().long().flatten()
    power = 0.5 * torch.fft.fft2(fields[:, :2], norm="forward").abs().square().sum(1)
    spectrum = power.new_zeros(fields.shape[0], int(shells.max()) + 1)
    return spectrum.scatter_add(1, shells.expand(fields.shape[0], -1), power.flatten(1))


def structure_functions(fields):
    """Longitudinal second/fourth order increments, kept separate for x and y."""
    result = {}
    for name, channel, axis in (("x", 0, -1), ("y", 1, -2)):
        separations = [r for r in (1, 2, 4, 8, 16, 32) if r <= fields.shape[axis] // 4]
        increments = torch.stack(
            [fields[:, channel].roll(-r, axis) - fields[:, channel] for r in separations], 1
        )
        for order in (2, 4):
            result[f"S{order}_{name}"] = increments.pow(order).mean((-2, -1))
    return result


def characterize(fields, reynolds=40.0, amplitude=1.0, wavenumber=4):
    if fields.ndim != 4 or fields.shape[1] != 3 or not torch.isfinite(fields).all():
        raise ValueError("diagnostics require finite [B,3,H,W] physical fields")
    u, v, p = fields.unbind(1)
    ux, uy, vx, vy = derivative(u, -1), derivative(u, -2), derivative(v, -1), derivative(v, -2)
    omega = vx - uy
    divergence = ux + vy
    grad_energy = ux.square() + uy.square() + vx.square() + vy.square()
    lap_p = periodic_laplacian_2d(p, 2 * math.pi)
    div_adv = derivative(u * ux + v * uy, -1) + derivative(u * vx + v * vy, -2)
    y = torch.arange(u.shape[-2], device=u.device, dtype=u.dtype) * 2 * math.pi / u.shape[-2]
    force = amplitude * torch.sin(wavenumber * y)[:, None]
    energy = 0.5 * (u.square() + v.square()).mean((-2, -1))
    return {
        "vorticity": omega,
        "energy_spectrum": energy_spectrum(fields),
        "kinetic_energy": energy,
        "enstrophy": 0.5 * omega.square().mean((-2, -1)),
        "palinstrophy": 0.5
        * (derivative(omega, -1).square() + derivative(omega, -2).square()).mean((-2, -1)),
        "divergence_rms": divergence.square().mean((-2, -1)).sqrt(),
        "pressure_mean_abs": p.mean((-2, -1)).abs(),
        "pressure_poisson_rms": (lap_p + div_adv).square().mean((-2, -1)).sqrt(),
        "energy_injection": (u * force).mean((-2, -1)),
        "energy_dissipation": grad_energy.mean((-2, -1)) / reynolds,
        **structure_functions(fields),
    }


def compare_fields(prediction, target):
    a, b = characterize(prediction), characterize(target)
    result = {
        name: a[name] for name in ("divergence_rms", "pressure_mean_abs", "pressure_poisson_rms")
    }
    result["velocity_relative_l2"] = relative_l2(prediction[:, :2], target[:, :2])
    # Gauge-invariant pressure fidelity is separate from raw gauge error.
    pa = prediction[:, 2] - prediction[:, 2].mean((-2, -1), keepdim=True)
    pb = target[:, 2] - target[:, 2].mean((-2, -1), keepdim=True)
    result["pressure_relative_l2"] = relative_l2(pa, pb)
    result["vorticity_relative_l2"] = relative_l2(a["vorticity"], b["vorticity"])
    wa = a["vorticity"].flatten(1)
    wb = b["vorticity"].flatten(1)
    wa, wb = wa - wa.mean(1, keepdim=True), wb - wb.mean(1, keepdim=True)
    result["vorticity_correlation"] = (wa * wb).sum(1) / (
        wa.norm(dim=1) * wb.norm(dim=1)
    ).clamp_min(1e-12)
    result["energy_spectrum_relative_l1"] = (a["energy_spectrum"] - b["energy_spectrum"]).abs().sum(
        1
    ) / b["energy_spectrum"].sum(1).clamp_min(1e-12)
    for name in (
        "kinetic_energy",
        "enstrophy",
        "palinstrophy",
        "energy_injection",
        "energy_dissipation",
    ):
        result[f"{name}_absolute_error"] = (a[name] - b[name]).abs()
        result[f"{name}_relative_error"] = (a[name] - b[name]).abs() / b[name].abs().clamp_min(1e-8)
    for name in ("S2_x", "S2_y", "S4_x", "S4_y"):
        result[f"{name}_relative_l2"] = relative_l2(a[name], b[name])
    return result
