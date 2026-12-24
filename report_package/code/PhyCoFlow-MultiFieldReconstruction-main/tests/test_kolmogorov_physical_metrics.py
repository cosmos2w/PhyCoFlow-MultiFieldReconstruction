"""Check physical diagnostics against analytic Fourier fields."""

import math

import torch
from test_kolmogorov_physics import load_case_module


def test_shell_energy_obeys_parseval_and_detects_wrong_vortex_placement():
    metrics = load_case_module("physical_metrics")
    n = 32
    axis = torch.arange(n, dtype=torch.float64) * 2 * math.pi / n
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    field = torch.stack((torch.sin(y), torch.sin(x), torch.cos(x) * torch.cos(y)), 0)[None]
    spectrum = metrics.energy_spectrum(field)
    assert torch.allclose(
        spectrum.sum(-1), 0.5 * (field[:, :2] ** 2).sum(1).mean((-2, -1)), atol=1e-12
    )
    perfect = metrics.compare_fields(field, field)
    shifted = metrics.compare_fields(field.roll(4, -1), field)
    assert perfect["vorticity_relative_l2"].max() < 1e-10
    assert shifted["vorticity_relative_l2"].min() > 0.1
    assert shifted["energy_spectrum_relative_l1"].max() < 1e-10
    assert perfect["pressure_poisson_rms"].max() < 1e-10
