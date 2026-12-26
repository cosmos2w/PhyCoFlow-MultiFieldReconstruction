from itertools import combinations
from math import pi, prod

import pytest
import torch

from phycoflow_reconstruction.coherence.periodic_filter import PeriodicBandDiagnostic
from phycoflow_reconstruction.coherence.periodic_support import validate_periodic_lattice
from phycoflow_reconstruction.coherence.residual_score import squared_residual_terms


def _explicit_filtered_residuals(residuals, shape, band):
    maps = residuals.transpose(-1, -2).unflatten(-1, shape)
    dims = tuple(range(-len(shape), 0))
    frequencies = [torch.fft.fftfreq(count, dtype=torch.float64) for count in shape]
    radius = sum(axis.square() for axis in torch.meshgrid(*frequencies, indexing="ij")).sqrt()
    low, high = band
    keep = (1 / high < radius) & (radius < 1 / low)
    filtered = torch.fft.ifftn(torch.fft.fftn(maps, dim=dims) * keep, dim=dims).real
    return filtered.flatten(dims[0]).transpose(-1, -2)


def _explicit_terms(residuals, mode):
    attraction = residuals.square().mean((0, 2))
    if mode == "paired":
        return {
            "score": attraction,
            "attraction": attraction,
            "separation": torch.zeros_like(attraction),
        }
    pairs = list(combinations(residuals, 2))
    separation = torch.stack([(left - right).square().mean(1) for left, right in pairs]).mean(0) / 2
    if mode == "empirical":
        separation = separation * (len(residuals) - 1) / len(residuals)
        score = residuals.mean(0).square().mean(1)
    else:
        score = torch.stack([(left * right).mean(1) for left, right in pairs]).mean(0)
    return {"score": score, "attraction": attraction, "separation": separation}


@pytest.mark.parametrize(
    "shape,mode,count",
    [
        ((8,), "paired", 1),
        ((5, 8), "conditional", 2),
        ((6, 5), "conditional", 5),
        ((4, 5, 6), "empirical", 3),
    ],
)
def test_packed_fft_matches_explicit_filter_for_values_and_gradient(shape, mode, count):
    rng = torch.Generator().manual_seed(29)
    point_count = prod(shape)
    order = torch.randperm(point_count, generator=rng)
    pitch = (0.25, 0.5, 0.75)[: len(shape)]
    axes = [3 + torch.arange(size, dtype=torch.float64) * step for size, step in zip(shape, pitch)]
    coordinates = torch.cartesian_prod(*axes).reshape(point_count, len(shape))
    periods = [size * step for size, step in zip(shape, pitch)]
    lattice = validate_periodic_lattice(coordinates[order], periods=periods, grid_shape=shape[::-1])
    band = (1.8, 6.6)
    diagnostic = PeriodicBandDiagnostic(lattice, wavelength_cells=band)
    target = torch.randn(2, point_count, 3, dtype=torch.float64, generator=rng)
    members = torch.randn(
        count, *target.shape, dtype=torch.float64, generator=rng, requires_grad=True
    )
    actual = diagnostic.components(
        members[..., order, :], target[:, order], mode=mode, field_indices=(2, 0)
    )
    filtered = _explicit_filtered_residuals((members - target)[..., (2, 0)], shape, band)
    expected = _explicit_terms(filtered, mode)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-12, rtol=1e-11)
    (actual_grad,) = torch.autograd.grad(actual["score"].sum(), members)
    (expected_grad,) = torch.autograd.grad(expected["score"].sum(), members)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-11)


def test_open_band_excludes_endpoints_and_detects_equal_power_phase_shift():
    axis = torch.arange(8, dtype=torch.float64)
    lattice = validate_periodic_lattice(axis[:, None], periods=(8,))
    diagnostic = PeriodicBandDiagnostic(lattice, wavelength_cells=(2, 4))
    excluded = 10 + (pi * axis).cos() + (pi * axis / 2).cos()
    zero = torch.zeros(1, 8, 1, dtype=axis.dtype)
    result = diagnostic.components(excluded.reshape(1, 1, 8, 1), zero, mode="paired")
    torch.testing.assert_close(
        result["score"], torch.zeros_like(result["score"]), atol=1e-27, rtol=0
    )

    target = (3 * pi * axis / 4).cos().reshape(1, 8, 1)
    shifted = -target
    torch.testing.assert_close(
        torch.fft.rfft(shifted, dim=1).abs(), torch.fft.rfft(target, dim=1).abs()
    )
    result = diagnostic.components(shifted[None], target, mode="paired")
    torch.testing.assert_close(result["score"], torch.full((1, 1), 2.0, dtype=axis.dtype))

    nyquist = PeriodicBandDiagnostic(lattice, wavelength_cells=(1.9, 2.1))
    result = nyquist.components((pi * axis).cos().reshape(1, 1, 8, 1), zero, mode="paired")
    torch.testing.assert_close(result["score"], torch.ones_like(result["score"]))
    with pytest.raises(ValueError, match="no Fourier modes"):
        PeriodicBandDiagnostic(lattice, wavelength_cells=(2.01, 2.1))


def test_conditional_residual_cross_is_signed_and_preserves_small_terms():
    residuals = torch.tensor((1e12, -1e-12), dtype=torch.float64).view(2, 1, 1, 1)
    terms = squared_residual_terms(residuals, torch.ones(1), mode="conditional")
    torch.testing.assert_close(terms["score"], residuals.new_full((1, 1), -1))
    assert terms["attraction"].item() == terms["separation"].item()
    with pytest.raises(ValueError, match="ensemble mode"):
        squared_residual_terms(residuals, torch.ones(1), mode="paired")
