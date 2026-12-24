"""Complex spectral relationships distinguish equal-power but incompatible flows."""

import math
from pathlib import Path

import torch
from test_kolmogorov_physics import load_case_module


def test_fourier_phase_detects_wrong_velocity_sign_when_power_cannot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("fourier_coherence")
    axis = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    amplitudes = torch.tensor([0.8, 1.0, 1.2, 1.4], dtype=torch.float64)[:, None, None]
    u = amplitudes * torch.sin(x + y)
    reference = torch.stack((u, -u, torch.zeros_like(u)), 1)
    # Perturb the wrong sign slightly in phase: the exactly antipodal maximum
    # of normalized phase distance is itself a stationary point.
    wrong = torch.stack(
        (u, amplitudes * torch.sin(x + y + 0.3), torch.zeros_like(u)), 1
    ).requires_grad_()
    terms = module.fourier_components(wrong, reference)
    assert terms["power"] < 1e-20
    assert terms["phase"] > 1
    sum(terms.values()).backward()
    assert torch.isfinite(wrong.grad).all()
    assert wrong.grad.norm() > 0
    shifted = module.fourier_components(reference.roll(7, -1), reference)
    assert shifted["power"] < 1e-20 and shifted["phase"] < 1e-20
