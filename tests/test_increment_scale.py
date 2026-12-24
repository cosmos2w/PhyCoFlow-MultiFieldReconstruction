import itertools

import pytest
import torch

from phycoflow_reconstruction.coherence.increment_scale import (
    IncrementGeometry,
    IncrementStencil,
    fit_increment_scales,
    increment_differences,
    increment_features,
    increment_products,
    increment_query_pairs,
    rectangular_increment_geometry,
    sampled_increment_scale,
    score_increment_features,
)
from phycoflow_reconstruction.coherence.query_sampling import (
    Draw,
    QueryBatch,
    full_target_query_batch,
)


def ring_geometry(size):
    points = torch.arange(size)
    lags = tuple(
        IncrementStencil(
            points,
            ((points + lag) % size)[:, None],
            torch.ones(size, 1, dtype=torch.float64),
            torch.full((size,), 1 / size, dtype=torch.float64),
        )
        for lag in (1, 2)
    )
    return IncrementGeometry(size, lags)


def test_ring_signed_increments_and_streamed_train_calibration():
    geometry = ring_geometry(8)
    first = torch.tensor([0, 1, 3, 2, 0, -1, -3, -2], dtype=torch.float64)
    second = torch.tensor([0, -1, -2, -1, 1, 2, 3, 1], dtype=torch.float64)
    fields = torch.stack((first, second), dim=-1)
    pairs = ((0, 0), (1, 1), (0, 1))
    products = increment_products(fields, geometry, pairs)
    torch.testing.assert_close(products[-1, 0], torch.tensor(-1.875, dtype=torch.float64))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        differences = increment_differences(fields.bfloat16(), geometry.stencils[0])
    torch.testing.assert_close(differences, (fields.roll(-1, 0) - fields).float())
    torch.testing.assert_close(increment_products(fields.roll(3, 0), geometry, pairs), products)
    torch.testing.assert_close(
        increment_products((fields + 1e4).float(), geometry, pairs), products.float()
    )
    flipped = increment_products(fields * fields.new_tensor([1, -1]), geometry, pairs)
    torch.testing.assert_close(flipped[:2], products[:2])
    torch.testing.assert_close(flipped[2], -products[2])
    scaled = increment_products(fields * fields.new_tensor([2, 0.5]), geometry, pairs)
    torch.testing.assert_close(scaled, products * fields.new_tensor([4, 0.25, 1])[:, None])

    tolerance = 0.03
    train = torch.stack((fields, 2 * fields, 3 * fields))
    scales = fit_increment_scales((train[:1], train[1:]), geometry, tolerance=tolerance)
    expected = (products[:2].T * (1 + 4 + 9) / 3 + tolerance**2).sqrt()
    torch.testing.assert_close(scales, expected)
    lag_weights = (0.25, 0.75)
    calibrated = increment_features(fields, geometry, scales, pairs, lag_weights=lag_weights)
    left, right = map(list, zip(*pairs))
    torch.testing.assert_close(
        calibrated,
        products * fields.new_tensor(lag_weights).sqrt() / (scales[:, left] * scales[:, right]).T,
    )
    with pytest.raises(ValueError, match="lag weights"):
        increment_features(fields, geometry, scales, pairs, lag_weights=(0, 1))
    with pytest.raises(ValueError, match="scales"):
        increment_features(fields, geometry, scales * 0, pairs)


def test_rectangular_geometry_uses_raw_axes_masks_weights_and_nested_origins():
    x = torch.tensor([0, 1, 3], dtype=torch.float64)
    y = torch.tensor([0, 2, 5, 7], dtype=torch.float64)
    permutation = torch.randperm(len(x) * len(y), generator=torch.Generator().manual_seed(13))
    coordinates = torch.cartesian_prod(x, y)[permutation]
    raw_x, raw_y = coordinates.unbind(-1)
    masses = 1.0 + raw_x + raw_y
    shifts = ((0.6, 0.0), (-0.5, 1.5))
    geometry = rectangular_increment_geometry(coordinates, shifts, origin_masses=masses)
    fields = torch.stack((raw_x + 2 * raw_y, -2 * raw_x + raw_y), dim=-1)
    first = fields.new_tensor([0.6, 2.5])
    second = fields.new_tensor([-1.2, 2.5])
    expected = torch.stack((first.square(), first * second, second.square()))
    torch.testing.assert_close(
        increment_products(fields, geometry, ((0, 0), (0, 1), (1, 1))), expected
    )
    for stencil, shift in zip(geometry.stencils, shifts):
        shifted = coordinates + coordinates.new_tensor(shift)
        valid = ((shifted >= coordinates.amin(0)) & (shifted <= coordinates.amax(0))).all(-1)
        torch.testing.assert_close(stencil.origin_indices, torch.where(valid)[0])
        torch.testing.assert_close(stencil.edge_weights, masses[valid] / masses[valid].sum())
    small = rectangular_increment_geometry(coordinates, shifts, max_origins=2, seed=11)
    larger = rectangular_increment_geometry(coordinates, shifts, max_origins=4, seed=11)
    for inner, outer in zip(small.stencils, larger.stencils):
        assert len(inner.origin_indices) == 2
        assert set(inner.origin_indices.tolist()) <= set(outer.origin_indices.tolist())
    with pytest.raises(ValueError, match="no supported origins"):
        rectangular_increment_geometry(coordinates, ((4.0, 0.0),))


def test_paired_score_balances_groups_and_backpropagates_near_flat_maps():
    points = torch.tensor([0, 1])
    geometry = IncrementGeometry(
        2, (IncrementStencil(points[:1], points[1:, None], torch.ones(1, 1), torch.ones(1)),)
    )
    raw = torch.tensor([[[[0.0, 0.0], [2.0, 3.0]]]], requires_grad=True)
    target = torch.zeros_like(raw[0])
    scales = torch.ones(1, 2)
    batch = full_target_query_batch(2)
    actual = sampled_increment_scale(
        raw, target, batch, geometry, scales, mode="paired", capture_score_components=True
    )
    torch.testing.assert_close(actual["self"], torch.tensor([6.5]))
    torch.testing.assert_close(actual["mutual"], torch.tensor([6.0]))
    torch.testing.assert_close(actual["score"], torch.tensor([6.25]))
    torch.testing.assert_close(actual["score_breakdown"]["increment"]["separation"], torch.zeros(1))
    torch.testing.assert_close(
        torch.autograd.grad(actual["score"].sum(), raw)[0],
        torch.tensor([[[[-2.5, -2.5], [2.5, 2.5]]]]),
    )
    flat = torch.zeros_like(raw, requires_grad=True)
    coincident = sampled_increment_scale(flat, target, batch, geometry, scales, mode="paired")
    torch.testing.assert_close(coincident["score"], torch.zeros(1))
    torch.testing.assert_close(
        torch.autograd.grad(coincident["score"].sum(), flat)[0], torch.zeros_like(flat)
    )
    amplitude = torch.tensor(0.01, requires_grad=True)
    nonflat = sampled_increment_scale(
        amplitude * raw.detach(), raw[0].detach(), batch, geometry, scales, mode="paired"
    )
    torch.testing.assert_close(
        torch.autograd.grad(nonflat["score"].sum(), amplitude)[0], -2 * amplitude * 6.25
    )


def test_conditional_and_empirical_repulsion_and_exact_two_state_law():
    batch = full_target_query_batch(1)
    ensemble = torch.tensor([0.0, 3.0]).reshape(2, 1, 1, 1)
    reference = torch.ones(1, 1, 1)
    for mode, repulsion in (("conditional", 1.5), ("empirical", 0.75)):
        scores = score_increment_features(
            ensemble, reference, batch, field_count=1, mode=mode, capture_score_components=True
        )
        terms = scores["leaf_score_breakdown"]["self"][0]
        torch.testing.assert_close(terms["attraction"], torch.tensor([1.5]))
        torch.testing.assert_close(terms["separation"], torch.tensor([repulsion]))
        torch.testing.assert_close(scores["score"], torch.tensor([1.5 - repulsion]))
        assert scores["mutual"] is None

    draws = list(itertools.product(range(2), repeat=3))
    conditional_risks = []
    for first, second, target in draws:
        conditional_risks.append(
            score_increment_features(
                ensemble[[first, second]],
                ensemble[target],
                batch,
                field_count=1,
            )["score"]
        )
    torch.testing.assert_close(torch.stack(conditional_risks).mean(), torch.tensor(0.75))
    point_risk = (ensemble[1] - ensemble[0]).abs().mean() / 2
    assert torch.stack(conditional_risks).mean() < point_risk


@pytest.mark.parametrize("field_count", [1, 2, 5])
def test_sampled_value_and_gradient_expectations_match_exact_curves(field_count):
    geometry = ring_geometry(8)
    exact = full_target_query_batch(field_count)
    curves = increment_query_pairs(exact, field_count)
    maps = torch.randn(
        2,
        1,
        8,
        field_count,
        dtype=torch.float64,
        generator=torch.Generator().manual_seed(120),
        requires_grad=True,
    )
    fields = maps.detach()[0].roll(1, dims=-2) * 2
    scales = fit_increment_scales((fields,), geometry)
    predicted = increment_features(maps, geometry, scales, curves)
    target = increment_features(fields, geometry, scales, curves)
    expected = sampled_increment_scale(maps, fields, exact, geometry, scales)["score"]

    def score_batch(batch):
        idx = [curves.index(pair) for pair in increment_query_pairs(batch, field_count)]
        return score_increment_features(
            predicted[..., idx, :], target[..., idx, :], batch, field_count=field_count
        )["score"]

    pair_total = len(exact.pair_queries)
    self_weights = [(i + 1) / sum(range(1, field_count + 1)) for i in range(field_count)]
    self_expectation = sum(
        probability
        * score_batch(QueryBatch((Draw(i, 1, probability, field_count, 1),), exact.pair_queries, 0))
        for i, probability in enumerate(self_weights)
    )
    torch.testing.assert_close(self_expectation, expected)
    self_gradient = torch.autograd.grad(self_expectation.sum(), maps, retain_graph=True)[0]
    exact_gradient = torch.autograd.grad(expected.sum(), maps, retain_graph=True)[0]
    torch.testing.assert_close(self_gradient, exact_gradient)
    if pair_total:
        pair_weights = [(i + 1) / sum(range(1, pair_total + 1)) for i in range(pair_total)]
        pair_expectation = torch.zeros_like(expected)
        for left, right in itertools.product(range(pair_total), repeat=2):
            ids = {left: 1, right: 1} if left != right else {left: 2}
            pairs = tuple(Draw(i, n, pair_weights[i], pair_total, 2) for i, n in ids.items())
            pair_expectation = pair_expectation + pair_weights[left] * pair_weights[
                right
            ] * score_batch(QueryBatch(exact.self_queries, pairs, 0))
        torch.testing.assert_close(pair_expectation, expected)
        pair_gradient = torch.autograd.grad(pair_expectation.sum(), maps)[0]
        torch.testing.assert_close(pair_gradient, exact_gradient)


def test_interpolated_curves_are_differentiable_under_deterministic_cpu_algorithms():
    coordinates = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float64)
    geometry = rectangular_increment_geometry(coordinates, ((0.5,), (1.5,)))
    random = torch.Generator().manual_seed(67)
    members = torch.randn(2, 1, 4, 2, generator=random, dtype=torch.float64, requires_grad=True)
    reference = torch.randn(1, 4, 2, generator=random, dtype=torch.float64)
    scales = fit_increment_scales((reference,), geometry)
    batch = full_target_query_batch(2)
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert torch.autograd.gradcheck(
            lambda draws: sampled_increment_scale(draws, reference, batch, geometry, scales)[
                "score"
            ],
            (members,),
        )
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)


@pytest.mark.parametrize("mode", ["paired", "conditional"])
def test_increment_dispatch_replaces_all_spectral_terms(mode):
    from phycoflow_reconstruction.coherence.query_runtime import score

    geometry = ring_geometry(8)
    scales = torch.ones(2, 2)
    batch = full_target_query_batch(2)
    members = torch.randn(1 if mode == "paired" else 3, 2, 8, 2, requires_grad=True)
    target = torch.randn_like(members[0])
    context = {
        "_increment_observer": (geometry, scales, "observer"),
        "scoring_mode": "deterministic" if mode == "paired" else "conditional",
        "_capture_score_components": True,
        "conditional_draws": tuple(members[1:]),
        "score_all_conditional_draws": True,
    }
    result, blocks, leaves = score(
        "multiscale_spectrum", None, members[0], target, None, context, batch, {}
    )
    expected = sampled_increment_scale(members, target, batch, geometry, scales, mode=mode)
    assert set(blocks) == {"increment"}
    assert set(leaves) == {"self", "pair"}
    assert set(result.component_results) == {
        "multiscale_spectrum.increment_self",
        "multiscale_spectrum.increment_mutual",
    }
    parts = result.diagnostics["score_breakdown"]
    torch.testing.assert_close(result.per_sample_cost, expected["score"])
    torch.testing.assert_close(sum(row["score"] for row in parts.values()), result.scalar_loss)
    torch.testing.assert_close(
        torch.autograd.grad(result.scalar_loss, members)[0],
        torch.autograd.grad(expected["score"].mean(), members)[0],
    )
