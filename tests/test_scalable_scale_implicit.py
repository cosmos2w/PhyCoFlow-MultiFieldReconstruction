import pytest
import torch

from phycoflow_reconstruction.coherence.families.multiscale_relation import MultiscaleRelationFamily
from phycoflow_reconstruction.coherence.query_runtime import _scale_statistics, score
from phycoflow_reconstruction.coherence.query_sampling import (
    ConditionQueryGroups,
    SharedQuerySampler,
    full_target_query_batch,
)
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


def build(count, states, *, implicit, band_weights=None):
    names = tuple(f"f{i}" for i in range(count))
    config = load_config("configs/coherence/scalable_scale.yaml")["coherence"]["families"][
        "multiscale_spectrum"
    ]
    if not implicit:
        del config["relation_extension"]["implicit_pairs"]
        del config["components"]
    if band_weights is not None:
        config["objective"]["band_weights"] = band_weights
    spec = DataSpec(names, ("1",) * count, 1, (16,))
    family = MultiscaleRelationFamily(config, spec, FieldNormalizer.identity(count))
    coords = torch.linspace(0.0, 1.0, 16, dtype=torch.float64)[:, None] ** 1.3
    family.fit_reference_tensors(
        coords, states, sample_ids=[f"train:{i}" for i in range(len(states))]
    )
    return family, coords


@pytest.mark.parametrize("count", [1, 2, 20, 100])
def test_implicit_pair_fit_avoids_dense_gram_and_pair_manifests(monkeypatch, count):
    from phycoflow_reconstruction.coherence.families.multiscale_spectrum import features

    def prohibited(*args, **kwargs):
        raise AssertionError("dense Gram allocation")

    monkeypatch.setattr(features, "band_gram", prohibited)
    states = torch.randn(
        3, 16, count, generator=torch.Generator().manual_seed(23), dtype=torch.float64
    )
    family, _ = build(count, states, implicit=True)
    assert family.coverage_pairs == ()
    assert family.settings.component("signed_band_cospectrum") is None
    stats = family._statistics(states[:1])
    assert "gram" not in stats and stats["power"].shape[-1] == count
    assert stats["pair_gram"].numel() == 0
    assert family.layout is None or sum(len(x) for x in family.layout.names) <= 2 * count
    assert family.relation_self_scale.numel() == 2 * count


def test_implicit_scale_fit_and_exhaustive_values_gradients_match_full_reference():
    states = torch.randn(8, 16, 2, generator=torch.Generator().manual_seed(29), dtype=torch.float64)
    sparse, coords = build(2, states, implicit=True)
    dense, _ = build(2, states, implicit=False)
    for name in ("band_scale", "power_floor", "piece_mean_scale", "relation_self_scale"):
        torch.testing.assert_close(
            getattr(sparse, name), getattr(dense, name), rtol=1e-10, atol=1e-12
        )
    first, second = (states[i : i + 2].clone().requires_grad_() for i in (0, 2))
    reference = states[4:6]
    coordinates = coords[None].expand(2, -1, -1)
    context = {"conditional_draws": (second,)}
    actual, _, _ = score("scale", sparse, first, reference, coordinates, context, full_target_query_batch(2), {})
    expected = dense(first, reference, coordinates=coordinates, context=context)
    torch.testing.assert_close(actual.scalar_loss, expected.scalar_loss, rtol=1e-8, atol=1e-9)
    a = torch.autograd.grad(actual.scalar_loss, (first, second), retain_graph=True)
    b = torch.autograd.grad(expected.scalar_loss, (first, second))
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, rtol=1e-7, atol=1e-9)
    with pytest.raises(ValueError, match="ScalableQueryAdapter"):
        sparse(first, reference, coordinates=coordinates, context=context)

@pytest.mark.parametrize("deterministic", [False, True])
def test_joint_anchor_matches_raw_joint_value_and_gradients(deterministic):
    states = torch.randn(8, 16, 2, generator=torch.Generator().manual_seed(41), dtype=torch.float64)
    family, coords = build(2, states, implicit=True)
    first, second = (states[i:i+2].clone().requires_grad_() for i in (0, 2))
    reference = states[4:6]
    coordinates = coords[None].expand(2, -1, -1)
    context = {"conditional_draws": (second,), "scoring_mode": "deterministic" if deterministic else "conditional"}
    composite, _, _ = score("scale", family, first, reference, coordinates, context, full_target_query_batch(2), {})
    candidate, _, leaves = score("scale", family, first, reference, coordinates,
        {**context, "_scale_joint_anchor": True, "_scale_joint_kappa": 2.3}, full_target_query_batch(2), {})
    expected = composite.component_results["multiscale_spectrum.joint"].scalar_loss * 2.3
    torch.testing.assert_close(candidate.scalar_loss, expected)
    assert set(candidate.component_results) == {"multiscale_spectrum.joint"}
    assert leaves == {"self": {}, "pair": {}}
    tensors = (first,) if deterministic else (first, second)
    actual_grad = torch.autograd.grad(candidate.scalar_loss, tensors, retain_graph=True)
    expected_grad = torch.autograd.grad(expected, tensors)
    for actual, wanted in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.parametrize("fields,members,empirical", [(5, 1, False), (5, 2, False), (5, 3, True), (1, 2, False)])
def test_exhaustive_additive_matches_scalar_enumeration_and_group_feedback(fields, members, empirical):
    states = torch.randn(20, 16, fields, generator=torch.Generator().manual_seed(48), dtype=torch.float64)
    family, coords = build(fields, states, implicit=True, band_weights=(0.2, 0.8))
    assert family.mass.max() > family.mass.min()
    reference = states[:5].clone()
    inputs = states[5:5 + 5 * members].reshape(members, 5, 16, fields).clone().requires_grad_()
    with torch.no_grad():
        # Include a zero endpoint and an exact member/member tie on different conditions.
        reference[0].zero_()
        inputs[:, 0].zero_()
        inputs[1:, 1].copy_(inputs[:1, 1])
    parameter = torch.linspace(0.8, 1.2, fields, dtype=states.dtype).requires_grad_()
    endpoints = inputs * parameter
    coordinates = coords[None].expand(len(reference), -1, -1)
    context = {
        "conditional_draws": tuple(endpoints[1:]),
        "scoring_mode": "deterministic" if members == 1 else "conditional",
        "score_all_conditional_draws": True,
        "_capture_score_components": True,
        "_empirical_teacher": empirical,
    }
    if empirical:
        # Older compiled references store only the three base statistics.
        context["compiled_scale_reference"] = _scale_statistics(family, reference)
    coefficients = {
        "scale.signed": 1.3, "scale.rho": 0.7, "scale.joint": 1.1, "scale.log_power_self": 0.8,
        "_difficulty_units": {"scale.signed": 0.9, "scale.rho": 1.2},
    }
    batches = tuple(
        SharedQuerySampler(family.field_names, seed=2 + i, mutual_draws=2).draw()
        for i in range(3)
    )
    query_batch = ConditionQueryGroups(batches) if fields > 1 else batches[0]
    full = full_target_query_batch(fields)

    def evaluate(batch, *, exhaustive=False):
        return score(
            "scale", family, endpoints[0], reference, coordinates,
            {**context, "_scale_exhaustive_additive": exhaustive}, batch, coefficients,
        )

    expected, expected_blocks, full_feedback = evaluate(full)
    _, _, sampled_feedback = evaluate(query_batch)
    result, blocks, feedback = evaluate(query_batch, exhaustive=True)
    assert result.diagnostics["scale_exhaustive_exposure"] == {
        "scale_exhaustive_self_condition_leaves": len(reference) * len(full.self_queries),
        "scale_exhaustive_pair_condition_leaves": len(reference) * len(full.pair_queries),
    }
    if fields > 1:
        assert sampled_feedback["pair"].keys() < full_feedback["pair"].keys()
    torch.testing.assert_close(feedback, sampled_feedback)
    assert tuple(blocks) == tuple(expected_blocks)
    torch.testing.assert_close(blocks, expected_blocks)
    torch.testing.assert_close(result.diagnostics["score_breakdown"], expected.diagnostics["score_breakdown"])
    assert tuple(result.component_results) == tuple(expected.component_results)
    for key, term in result.component_results.items():
        expected_term = expected.component_results[key]
        torch.testing.assert_close(term.per_sample_cost, expected_term.per_sample_cost)
        for actual, wanted in zip(
            torch.autograd.grad(term.scalar_loss, (inputs, parameter), retain_graph=True),
            torch.autograd.grad(expected_term.scalar_loss, (inputs, parameter), retain_graph=True),
        ):
            torch.testing.assert_close(actual, wanted, rtol=1e-9, atol=1e-11)
            assert torch.isfinite(actual).all()
    torch.testing.assert_close(result.per_sample_cost, expected.per_sample_cost)
    zero_gradient = torch.autograd.grad(result.per_sample_cost[0], (inputs, parameter))
    assert result.per_sample_cost[0] == 0 and all(torch.count_nonzero(grad) == 0 for grad in zero_gradient)
