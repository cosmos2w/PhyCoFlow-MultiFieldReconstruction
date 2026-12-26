"""Independent spatial references, one Scale gradient and prefit checks."""

import pytest
import torch

from phycoflow_reconstruction.coherence.increment_position import IncrementPosition
from phycoflow_reconstruction.coherence.increment_scale import (
    IncrementGeometry,
    IncrementStencil,
    rectangular_increment_geometry,
    sampled_increment_scale,
)
from phycoflow_reconstruction.coherence.query_runtime import score
from phycoflow_reconstruction.coherence.query_sampling import (
    ConditionQueryGroups,
    Draw,
    QueryBatch,
    full_target_query_batch,
)
from phycoflow_reconstruction.training.increment_calibration import compare_increment_gradients


def test_ring_translation_and_sign_witness():
    i = torch.arange(8)
    edge = IncrementStencil(i, ((i + 1) % 8)[:, None], torch.ones(8, 1), torch.ones(8) / 8)
    geometry = IncrementGeometry(8, (edge,))
    pulse = torch.eye(8)[0].view(1, 8, 1)

    def compare(x, locality):
        plan = IncrementPosition.build(
            ((i + 1) % 8)[:, None], geometry, {"bins": [2], "locality": locality}
        )
        return sampled_increment_scale(
            x[None],
            pulse,
            full_target_query_batch(1),
            geometry,
            [[1]],
            mode="paired",
            position=plan,
        )

    for locality in (0, 0.09, 0.5, 1):
        moved = compare(pulse.roll(4, 1), locality)
        assert moved["score"].item() == pytest.approx(0.5 * locality**0.5)
        assert compare(-pulse, locality)["score"] == 0


@pytest.mark.parametrize("locality", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_weighted_reference_and_group_vjp(locality, count):
    xy = torch.arange(6, dtype=torch.double)[:, None]
    geometry = rectangular_increment_geometry(xy, [[1], [2]], origin_masses=[1, 2, 4, 2, 3, 6])
    settings = {"bins": [2], "locality": locality}
    position = IncrementPosition.build(xy, geometry, settings)
    # Unequal inverse probabilities. A repeated Self draw, no weight renormalization.
    batch = QueryBatch((Draw(1, 2, 0.4, 2, 3), Draw(0, 1, 0.6, 2, 3)), (Draw(0, 1, 1, 1, 1),), 1)
    rng = torch.Generator().manual_seed(30)
    target = torch.randn(3, 6, 2, dtype=torch.double, generator=rng)
    members = torch.randn(count, 3, 6, 2, dtype=torch.double, generator=rng, requires_grad=True)
    scales = torch.tensor([[0.8, 2.0], [1.2, 0.4]], dtype=torch.double)
    mode = "paired" if count == 1 else "conditional"
    rows = sampled_increment_scale(
        members,
        target,
        batch,
        geometry,
        scales,
        position=position,
        mode=mode,
        capture_score_components=True,
    )
    expected = 0
    for a, c, weight in [(1, 1, 2 / 2.4), (0, 0, 1 / 3.6), (0, 1, 1)]:
        # Independent formula for distance between two states. The global
        # mean and weighted variance of regional means are squared separately.
        def distance(x, y, a=a, c=c):
            squared = 0
            for k, shift in enumerate((1, 2)):

                def q(field, shift=shift, k=k):
                    dx = (field[..., shift:, :] - field[..., :-shift, :]) / scales[k]
                    return dx[..., a] * dx[..., c]

                error = q(x) - q(y)
                mass = x.new_tensor([1, 2, 4, 2, 3, 6])[:-shift]
                mass = mass / mass.sum()
                mean = (error * mass).sum(-1)
                squared = squared + 0.5 * mean.square()
                for region in (slice(0, 3), slice(3, None)):
                    p = mass[region].sum()
                    regional = (error[..., region] * mass[region]).sum(-1) / p
                    squared = squared + 0.5 * locality * p * (regional - mean).square()
            return squared.sqrt()

        value = distance(members, target).mean(0)
        if count > 1:
            value = value - sum(
                distance(members[j], members[k]) for j in range(count) for k in range(j)
            ) / (count * (count - 1))
        expected = expected + value * weight / 2
    torch.testing.assert_close(rows["score"], expected)
    ctx = {
        "_increment_observer": (geometry, scales, "fixture"),
        "_increment_position": position,
        "scoring_mode": "deterministic" if count == 1 else "conditional",
        "conditional_draws": tuple(members[1:]),
        "score_all_conditional_draws": True,
        "_capture_score_components": True,
    }
    result, blocks, _ = score(
        "scale", None, members[0], target, None, ctx, ConditionQueryGroups((batch, batch)), {}
    )
    assert list(blocks) == ["increment"]
    total = expected.mean()
    assert set(result.diagnostics["weights"]) == {"increment_self", "increment_mutual"}
    torch.testing.assert_close(result.scalar_loss, total)
    details = result.diagnostics["score_breakdown"]
    torch.testing.assert_close(
        sum(v["attraction"] - v["separation"] for v in details.values()), total
    )
    torch.testing.assert_close(
        torch.autograd.grad(total, members)[0], torch.autograd.grad(result.scalar_loss, members)[0]
    )


def test_compact_origins_use_native_mass():
    coords = torch.arange(6)[:, None]
    full = rectangular_increment_geometry(coords, [[1]])
    edge = IncrementStencil(torch.tensor([1]), torch.tensor([[0]]), torch.ones(1, 1), torch.ones(1))
    plan = IncrementPosition.build(
        coords,
        IncrementGeometry(2, (edge,)),
        {"bins": [2], "locality": 1},
        sites=torch.tensor([5, 4]),
        full_geometry=full,
    )
    ids, scales, _ = plan.regions[0]
    assert ids.tolist() == [1]
    assert scales[1].item() == pytest.approx((2 / 5) ** -0.5)


def test_gradient_comparison_source_only():
    p = torch.tensor([1.0, 2.0], dtype=torch.double, requires_grad=True)
    batches = [(["a", "b"], p * 2, p * torch.tensor([0.0, 2.0])), (["c"], p[:1], p[:1] * 2)]
    receipt = compare_increment_gradients(batches, [p], split="train")
    assert receipt["rms_matching_gain"] == pytest.approx((3 / 5) ** 0.5)
    assert receipt["cosine"] == pytest.approx(3 / (3 * 5) ** 0.5)
    assert p.grad is None
    with pytest.raises(ValueError, match="TRAIN"):
        compare_increment_gradients(batches, [p], split="test")


def test_global_reductions_exact_and_unified_query_identity():
    coords = torch.arange(6)[:, None]
    geometry = rectangular_increment_geometry(coords, [[1], [1.5]])
    x = torch.randn(2, 3, 6, 5, requires_grad=True)
    y = torch.randn_like(x[0])
    args = (x, y, full_target_query_batch(5), geometry, torch.ones(2, 5))
    base = sampled_increment_scale(*args)
    for settings in [{"bins": [3], "locality": 0}, {"bins": [1], "locality": 1}]:
        plan = IncrementPosition.build(coords, geometry, settings)
        row = sampled_increment_scale(*args, position=plan)
        assert torch.equal(row["score"], base["score"])
        assert torch.equal(
            torch.autograd.grad(row["score"].sum(), x)[0],
            torch.autograd.grad(base["score"].sum(), x, retain_graph=True)[0],
        )
    for settings in [
        {"bins": [1], "locality": False},
        {"bins": [0], "locality": 1},
        {"bins": [2], "locality": 2},
        {"bins": [1], "locality": 1, "weight": 1},
    ]:
        with pytest.raises(ValueError):
            IncrementPosition.build(coords, geometry, settings)


def test_sampled_large_field_bank_matches_selected_exhaustive_leaves():
    from phycoflow_reconstruction.coherence.query_sampling import SharedQuerySampler

    coords = torch.arange(8)[:, None]
    geometry = rectangular_increment_geometry(coords, [[1.5], [2]])
    position = IncrementPosition.build(coords, geometry, {"bins": [3], "locality": 0.43})
    n = 24
    sampler = SharedQuerySampler([str(k) for k in range(n)], seed=33)
    batch = sampler.draw()
    members, target = torch.randn(2, 2, 8, n), torch.randn(2, 8, n)

    def compute(queries):
        return sampled_increment_scale(
            members, target, queries, geometry, torch.ones(2, n), position=position
        )

    sampled, full = compute(batch), compute(full_target_query_batch(n))
    for name, kind, draws in (
        ("self", "self", batch.self_queries),
        ("mutual", "pair", batch.pair_queries),
    ):
        assert len(draws) == len(sampled["leaves"][kind]) < len(full["leaves"][kind])
        expected = sum(full["leaves"][kind][d.index] * d.weight for d in draws)
        torch.testing.assert_close(sampled[name], expected)
