"""Spatial scores against explicit filtered maps on periodic and irregular supports."""

import math

import pytest
import torch
from helpers.spectral import _config, _fitted, _geometry, _grid, _smooth_states

from phycoflow_reconstruction.coherence.spatial_scale import (
    FamilySpatialScale,
    SpatialScale,
    build_spatial_scale,
)


def _profile(fields, shape=None, **settings):
    return {
        "dataset": {"field_names": fields, "grid_shape": shape},
        "coherence": {
            "scalable_anchored_coherence": {"scale_objective": "spatial", **settings},
            "families": {"multiscale_spectrum": {"bands": {"count": 3}}},
        },
    }


def _check_derivatives(score, reference, draws):
    actual = torch.autograd.grad(score.sum(), draws)[0]
    expected = torch.autograd.grad(reference.sum(), draws)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    return actual


@pytest.mark.parametrize("shape", [(17,), (11, 14), (7, 8, 9)])
def test_periodic_scores_match_full_complex_fft_for_selected_fields(shape):
    fields = ["u", "temperature", "p", "v"]
    lower, upper = 1.75, 5.1
    config = _profile(
        fields,
        shape,
        spatial_operator="periodic_fft",
        spatial_wavelength_cells=[lower, upper],
        spatial_fields=["p", "temperature"],
        spatial_s=0.7,
    )
    layer = build_spatial_scale(config, None)
    generator = torch.Generator().manual_seed(11)
    target = torch.randn(3, math.prod(shape), 4, dtype=torch.float64, generator=generator)
    draws = torch.randn(
        3, 2, *target.shape[1:], dtype=torch.float64, generator=generator
    ).requires_grad_()
    axes = (torch.fft.fftfreq(n, dtype=torch.float64) for n in shape)
    radius = sum(k.square() for k in torch.meshgrid(*axes, indexing="ij")).sqrt()
    keep = (radius < 1 / lower) & (radius > 1 / upper)

    def project(values):
        maps = values[..., [2, 1]].transpose(-2, -1).reshape(-1, *shape)
        dims = tuple(range(1, len(shape) + 1))
        filtered = torch.fft.ifftn(torch.fft.fftn(maps, dim=dims) * keep, dim=dims).real
        return filtered.reshape(*values.shape[:-2], -1)

    a, b = project(draws - target[:, None]).unbind(1)
    expected = (a * b).mean(-1) / 0.7
    score, attraction, separation = layer.components(draws, target)
    torch.testing.assert_close(score, expected)
    torch.testing.assert_close(score, attraction - separation)
    torch.testing.assert_close(layer.target_power(target), project(target).square().mean(-1))
    gradient = _check_derivatives(score, expected, draws)
    assert not gradient[..., [0, 3]].count_nonzero()


def test_periodic_excludes_both_band_edges_and_rejects_empty_bands():
    x = torch.arange(24, dtype=torch.float64) / 24
    waves = torch.cos(2 * torch.pi * x * torch.tensor([4, 5, 6])[:, None])
    layer = SpatialScale(1, grid_shape=(24,), field_count=1, wavelength_cells=(4, 6))
    expected = torch.tensor([0.0, 0.5, 0.0], dtype=torch.float64)
    torch.testing.assert_close(layer.target_power(waves[..., None]), expected)
    with pytest.raises(ValueError, match="No Fourier modes"):
        SpatialScale(1, grid_shape=(15, 20), wavelength_cells=(30, 40))


def test_implicit_ae_profile_keeps_the_original_spatial_score():
    config = _profile(["phi", "vx", "vy"], [256, 256], spatial_chunk_size=4, spatial_s=0.5)
    layer = build_spatial_scale(config, None)
    legacy = SpatialScale(0.5)
    generator = torch.Generator().manual_seed(17)
    draws = torch.randn(1, 2, 3, 256, 256, generator=generator)
    target = torch.randn(1, 3, 256, 256, generator=generator)
    flat = draws.flatten(3).transpose(2, 3)
    ref = target.flatten(2).transpose(1, 2)
    torch.testing.assert_close(layer(flat, ref), legacy(draws, target), rtol=0, atol=0)
    torch.testing.assert_close(layer.target_power(ref), legacy.power(target[:, 0]))


@pytest.mark.parametrize("operator", ["fem_p1", "knn_graph"])
@pytest.mark.parametrize("members", [1, 2])
def test_fitted_basis_matches_mass_weighted_reconstructed_maps_and_gradients(operator, members):
    points = _grid(10, jitter=0.1)
    states = _smooth_states(points, 7)
    family = _fitted(
        _config(geometry=_geometry(operator=operator), numerics={"dtype": "float64"}),
        points,
        states,
    )
    config = _profile(["u", "v", "w"], spatial_bands=[0, 2], spatial_fields=["w", "u"])
    layer = build_spatial_scale(config, family, s=0.17)
    assert layer.basis is family.basis and layer.grid_shape is None
    target = states[:2]
    draws = states[2 : 2 + 2 * members].reshape(2, members, *target.shape[1:]).requires_grad_()

    def project(values):
        values = values[..., [2, 0]]
        # Reconstruct each requested filtered map explicitly for this small reference.
        coeff = torch.einsum("...nc,n,nk->...kc", values, family.mass, family.basis)
        return torch.einsum("...kc,sk,nk->...snc", coeff, family.filters[[0, 2]], family.basis)

    def inner(a, b):
        return torch.einsum("bsnc,bsnc,n->b", a, b, family.mass) / 2

    maps = project(draws - target[:, None])
    expected = inner(maps[:, 0], maps[:, -1]) / 0.17
    score, attraction, separation = layer.components(draws, target)
    torch.testing.assert_close(score, expected)
    torch.testing.assert_close(score, attraction - separation)
    torch.testing.assert_close(layer.target_power(target), inner(project(target), project(target)))
    if members == 1:
        assert not separation.count_nonzero() and (score >= 0).all()
    gradient = _check_derivatives(score, expected, draws)
    assert not gradient[..., 1].count_nonzero()


def test_fitted_support_ignores_excluded_points_and_piecewise_constants():
    grid = _grid(21)
    left, right = grid[grid[:, 0] < 0.3], grid[grid[:, 0] > 0.7]
    points = torch.cat([left, right, torch.tensor([[0.5, 0.5]])])
    states = _smooth_states(points, 6)
    geometry = _geometry(connectivity="components", max_edge_factor=1.8, spacing_neighbors=4)
    family = _fitted(_config(geometry=geometry), points, states)
    assert family.geometry_record["analysis_components"] == 2
    assert family.geometry_record["excluded_points"] == 1
    layer = FamilySpatialScale(0.8, family, field_indices=(0, 1, 2))
    draws = states[1:3][None].clone().requires_grad_()
    target = states[:1]
    shifted = target.clone()
    shifted[:, : len(left)] += 42
    shifted[:, len(left) : -1] -= 17
    shifted[:, -1] = float("nan")
    score = layer(draws, shifted)
    torch.testing.assert_close(score, layer(draws, target))
    torch.testing.assert_close(layer.target_power(shifted), layer.target_power(target))
    assert not torch.autograd.grad(score.sum(), draws)[0][:, :, -1].count_nonzero()
