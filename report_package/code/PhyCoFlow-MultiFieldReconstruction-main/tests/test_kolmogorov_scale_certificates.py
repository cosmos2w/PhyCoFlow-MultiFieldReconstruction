"""Distribution agreement certifies moments, not spatial correspondence."""

import torch
from test_kolmogorov_physics import load_case_module


def test_wasserstein_enstrophy_bound_and_translation_ambiguity():
    module = load_case_module("scale_certificates")
    torch.manual_seed(54)
    reference = torch.randn(4, 32, 32, dtype=torch.float64)
    prediction = 0.7 * reference + 0.1 * torch.randn_like(reference)
    result = module.second_moment_certificate(prediction, reference)
    assert bool((result["half_second_moment_error"] <= result["wasserstein_bound"] + 1e-12).all())
    shifted = module.second_moment_certificate(reference.roll(8, -1), reference)
    assert shifted["wasserstein_w2"].max() == 0
    assert shifted["half_second_moment_error"].max() < 1e-12
    assert ((reference.roll(8, -1) - reference) ** 2).mean() > 1
