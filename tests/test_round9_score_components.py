"""The optional training records reuse the exact sampled objective calculation."""

import hashlib
import subprocess
import types
from copy import deepcopy
from pathlib import Path

import pytest
import torch

pytest.importorskip("gudhi")

from test_frozen_coherence_observer import make_observer
from test_round8_positional_shape import fitted_shape

from phycoflow_reconstruction.coherence.query_sampling import (
    ConditionQueryGroups,
    SharedQuerySampler,
    full_target_query_batch,
)
from phycoflow_reconstruction.coherence.scale_compute import sampled_scale, third_order_scores
from phycoflow_reconstruction.coherence.state_compute import (
    group_projection_scores,
    score_family,
    select_directions,
)
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime


@pytest.fixture(scope="module")
def round8_shape_module():
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output([
        "git", "show", "0035f6791c429859308dfec76d8b4cf4cd9d913e:src/phycoflow_reconstruction/coherence/shape_compute.py"
    ], cwd=root)
    assert hashlib.sha256(source).hexdigest() == "cbee3b54275a7652adb084d5076e7c937b1da80a99e00dbb885c093cf802d7f0"
    previous = types.ModuleType("phycoflow_reconstruction.coherence._round8_shape_recording")
    previous.__package__ = "phycoflow_reconstruction.coherence"
    exec(compile(source, "<round8 Shape>", "exec"), previous.__dict__)  # noqa: S102 - execute pinned historical source for parity
    return previous


def check_parts(parts, *, paired=False):
    for values in parts.values():
        assert set(values) == {"attraction", "separation", "score"}
        assert all(not value.requires_grad and torch.isfinite(value).all() for value in values.values())
        assert (values["separation"] >= 0).all()
        if paired:
            assert torch.count_nonzero(values["separation"]) == 0
        torch.testing.assert_close(values["attraction"] - values["separation"], values["score"],
                                   rtol=2e-6, atol=2e-7)


def test_pooled_compatibility_accepts_only_the_qualified_round8_shape_revision():
    from phycoflow_reconstruction.coherence.families.topology.family import _pooled_source
    from phycoflow_reconstruction.coherence.observer_compatibility import (
        _PAIRS,
        _ROUND8_SHAPE,
        compatible_pooled_source,
    )

    current = _pooled_source()
    assert current["source_sha256"]["shape_compute.py"] == _PAIRS["pooled"]["shape_compute.py"][1]
    old = deepcopy(current)
    old["source_sha256"]["shape_compute.py"] = _ROUND8_SHAPE
    assert compatible_pooled_source(old, current)
    unknown = deepcopy(old)
    unknown["source_sha256"]["shape_compute.py"] = "0" * 64
    assert not compatible_pooled_source(unknown, current)
    current["source_sha256"]["shape_compute.py"] = "0" * 64
    assert not compatible_pooled_source(old, current)


@pytest.mark.parametrize("member_count", [1, 2, 3])
@pytest.mark.parametrize("position_enabled", [False, True])
def test_shape_components_preserve_objective_ph_calls_and_member_gradients(
    member_count, position_enabled, monkeypatch, round8_shape_module
):
    import phycoflow_reconstruction.coherence.shape_compute as module

    shape, position, batch, queries, source, target = fitted_shape(fields=2, size=(4, 5))
    if position_enabled:
        shape.set_position(position)
    previous = round8_shape_module.LazyPooledShape.from_state_dict(shape.state_dict())
    members = torch.stack([source + 0.11 * index for index in range(member_count)]).requires_grad_()
    calls = []
    original = module.cubical_diagrams
    monkeypatch.setattr(module, "cubical_diagrams", lambda *args, **kwargs:
                        (calls.append(1), original(*args, **kwargs))[1])
    kwargs = {"exhaustive": True, "mode": "paired" if member_count == 1 else "conditional",
                  "additional_members": tuple(members[2:])}
    second = members[1] if member_count > 1 else None
    rng = torch.random.get_rng_state()
    baseline = shape.score(members[0], second, target, batch, **kwargs)
    assert len(calls) == member_count + 1
    historical = previous.score(members[0], second, target, batch, **kwargs)
    calls.clear()
    recorded, components = shape.score(members[0], second, target, batch,
                                       capture_score_components=True, **kwargs)
    assert len(calls) == member_count + 1
    assert torch.equal(rng, torch.random.get_rng_state())
    categories = ("ph.finite", "ph.essential", "position") if position_enabled else ("ph.finite", "ph.essential")
    for kind in ("self", "mutual"):
        torch.testing.assert_close(historical[kind], baseline[kind], rtol=0, atol=0)
        torch.testing.assert_close(baseline[kind], recorded[kind], rtol=0, atol=0)
        historical_grad = torch.autograd.grad(historical[kind].sum(), members, retain_graph=True)[0]
        before = torch.autograd.grad(baseline[kind].sum(), members, retain_graph=True)[0]
        torch.testing.assert_close(historical_grad, before, rtol=0, atol=0)
        after = torch.autograd.grad(recorded[kind].sum(), members, retain_graph=True)[0]
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        parts = {category: {term: components[f"{kind}.{category}.{term}"]
                            for term in ("attraction", "separation", "score")}
                 for category in categories}
        check_parts(parts, paired=member_count == 1)
        torch.testing.assert_close(sum(values["score"] for values in parts.values()), recorded[kind])
    compiled = shape.compile_reference(target, queries)
    compiled_parts = shape.score_compiled(members, queries, compiled, include_components=True)
    for kind in ("self", "mutual"):
        for category in categories:
            compiled_category = category.removeprefix("ph.")
            for term in ("attraction", "separation"):
                torch.testing.assert_close(components[f"{kind}.{category}.{term}"],
                                           compiled_parts[f"{kind}.{compiled_category}.{term}"])


@pytest.mark.parametrize("member_count,empirical", [(1, False), (2, False), (3, False), (3, True)])
def test_state_and_expanded_terms_preserve_values_gradients_and_rng(member_count, empirical):
    gen = torch.Generator().manual_seed(72)
    members = torch.randn(member_count, 2, 6, 3, generator=gen, dtype=torch.double).requires_grad_()
    reference = torch.randn(2, 6, 3, generator=gen, dtype=torch.double)
    mass = torch.ones(2, 6, dtype=torch.double)
    bank = select_directions(torch.eye(3, dtype=torch.double), torch.ones(3), ("a", "b", "c"), 5)
    mode = "paired" if member_count == 1 else "conditional"
    rng = torch.random.get_rng_state()
    original, _ = score_family(members, reference, mass, mass, bank, mode=mode, empirical=empirical)
    recorded, _ = score_family(members, reference, mass, mass, bank, mode=mode,
                               empirical=empirical, capture_score_components=True)
    torch.testing.assert_close(original.scalar_loss, recorded.scalar_loss, rtol=0, atol=0)
    before = torch.autograd.grad(original.scalar_loss, members, retain_graph=True)[0]
    after = torch.autograd.grad(recorded.scalar_loss, members, retain_graph=True)[0]
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    check_parts(recorded.diagnostics["score_breakdown"], paired=member_count == 1)
    directions = torch.tensor([[1., -1., 0.], [0., 1., -1.]], dtype=torch.double)
    original = group_projection_scores(members, reference, mass, mass, directions, empirical=empirical)
    recorded, parts = group_projection_scores(members, reference, mass, mass, directions,
                                              empirical=empirical, capture_score_components=True)
    torch.testing.assert_close(original, recorded, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(original.sum(), members, retain_graph=True)[0],
                               torch.autograd.grad(recorded.sum(), members, retain_graph=True)[0], rtol=0, atol=0)
    check_parts({"group": parts}, paired=member_count == 1)
    triples = [(0, ((0, 0), (0, 1), (0, 2)))]
    args = (members.unsqueeze(2), reference.unsqueeze(1), triples,
            torch.ones(1, 6, dtype=torch.double), torch.ones(1, 1, 3, dtype=torch.double))
    original = third_order_scores(*args, empirical=empirical)
    recorded, parts = third_order_scores(*args, empirical=empirical, capture_score_components=True)
    torch.testing.assert_close(original, recorded, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(original.sum(), members, retain_graph=True)[0],
                               torch.autograd.grad(recorded.sum(), members)[0], rtol=0, atol=0)
    check_parts({"third_order": parts}, paired=member_count == 1)
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("member_count,empirical", [(1, False), (2, False), (3, False), (3, True)])
def test_scale_components_preserve_values_gradients_and_rng(member_count, empirical):
    gen = torch.Generator().manual_seed(85)
    members = torch.randn(member_count, 2, 4, 3, generator=gen, dtype=torch.double).requires_grad_()
    target = torch.randn(2, 4, 3, generator=gen, dtype=torch.double)
    kwargs = {"filters": torch.ones(2, 4, dtype=torch.double),
                  "scales": torch.ones(2, 3, dtype=torch.double), "mass": torch.ones(4, dtype=torch.double),
                  "power_floor": torch.ones(2, 3, dtype=torch.double),
                  "band_weights": torch.tensor([.4, .6], dtype=torch.double),
                  "self_descriptors": members[:, :, :2].flatten(-2),
                  "target_self_descriptor": target[:, :2].flatten(-2),
                  "mean_kwargs": {"draw_piece_means": members[:, :, :1], "target_piece_means": target[:, :1],
                               "piece_weights": torch.ones(1, dtype=torch.double),
                               "mean_scales": torch.ones(1, 3, dtype=torch.double), "mean_weight": 1.0},
                  "mode": "paired" if member_count == 1 else ("empirical" if empirical else "conditional")}
    batch = full_target_query_batch(3)
    rng = torch.random.get_rng_state()
    baseline = sampled_scale(members, target, batch, **kwargs)
    recorded = sampled_scale(members, target, batch, capture_score_components=True, **kwargs)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert set(recorded["score_breakdown"]) == {"signed", "rho", "joint", "log_power_self"}
    check_parts(recorded["score_breakdown"], paired=member_count == 1)
    for name, parts in recorded["score_breakdown"].items():
        torch.testing.assert_close(parts["score"], recorded[name], rtol=0, atol=0)
        torch.testing.assert_close(baseline[name], recorded[name], rtol=0, atol=0)
        before = torch.autograd.grad(baseline[name].sum(), members, retain_graph=True)[0]
        after = torch.autograd.grad(recorded[name].sum(), members, retain_graph=True)[0]
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("grouped", [False, True])
def test_adapter_components_are_weighted_and_reconstruct_each_family(grouped):
    observer, draws, families, artifact = make_observer("conditional")
    runtime = ScalableRuntime(artifact, families, steps_per_epoch=1,
                              expected_provenance=artifact["provenance"])
    sampler = SharedQuerySampler(observer.fields, seed=91, epsilon=1.)
    batches = []
    for _ in range(2 if grouped else 1):
        batches.append(sampler.draw())
        sampler.finish()
    batch = ConditionQueryGroups(tuple(batches)) if grouped else batches[0]
    members = draws.detach().requires_grad_()
    context = {"scoring_mode": "conditional", "field_order": observer.fields,
               "conditional_draws": tuple(members[1:]), "score_all_conditional_draws": True}
    coefficients = {**runtime.coefficients, "shape.self": 1.7, "shape.mutual": 0.7,
                    "scale.signed": 1.4, "scale.rho": 0.8}
    for name in ("multiscale_spectrum", "topology"):
        def score(capture, name=name):
            return runtime.adapter.score(name, members[0], observer.reference,
                coordinates=observer.coordinates, context={**context, "_capture_score_components": capture},
                batch=batch, coefficients=coefficients)[0]
        baseline, recorded = score(False), score(True)
        torch.testing.assert_close(baseline.scalar_loss, recorded.scalar_loss, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(baseline.scalar_loss, members, retain_graph=True)[0],
                                   torch.autograd.grad(recorded.scalar_loss, members, retain_graph=True)[0], rtol=0, atol=0)
        parts = recorded.diagnostics["score_breakdown"]
        check_parts(parts)
        torch.testing.assert_close(sum(values["score"] for values in parts.values()), recorded.scalar_loss)


def test_runtime_expanded_components_have_frozen_weights_once(monkeypatch):
    from phycoflow_reconstruction.training import scalable_runtime as runtime_module

    class StateFamily:
        def _endpoint_measures(self, prediction, reference, context, required):
            return context["generated_weights"], context["reference_weights"]

    runtime = ScalableRuntime.__new__(ScalableRuntime)
    runtime.scoring_mode = "conditional"
    runtime.families = {"global_distribution": StateFamily(), "multiscale_spectrum": object()}
    runtime.calibration = types.SimpleNamespace(coefficients={"state.group_projection": 2.0,
                                                                "scale.third_order": 3.0})
    runtime.bank = {"directions": [[1., -1., 0.]], "triples": [(0, ((0, 0), (0, 1), (0, 2)))],
                    "physical_masses": [1. / 6] * 6, "region_masses": [[1.] * 6],
                    "triple_scales": [[[1., 1., 1.]]],
                    "target_weights": {"state.group_projection": [0.7], "scale.third_order": [0.6]}}
    monkeypatch.setattr(runtime_module, "spectral_filter", lambda family, value: value.unsqueeze(-3))
    generator = torch.Generator().manual_seed(19)
    members = torch.randn(3, 2, 6, 3, generator=generator, dtype=torch.double).requires_grad_()
    target = torch.randn(2, 6, 3, generator=generator, dtype=torch.double)
    context = {"conditional_draws": tuple(members[1:]), "generated_weights": torch.ones(6),
               "reference_weights": torch.ones(6)}
    for family, key in (("global_distribution", "state.group_projection"),
                        ("multiscale_spectrum", "scale.third_order")):
        _, baseline = runtime._expanded(family, members[0], target, dict(context))
        captured_context = {**context, "_capture_score_components": True}
        returned_key, recorded = runtime._expanded(family, members[0], target, captured_context)
        assert returned_key == key
        torch.testing.assert_close(baseline, recorded, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(baseline.sum(), members, retain_graph=True)[0],
                                   torch.autograd.grad(recorded.sum(), members, retain_graph=True)[0], rtol=0, atol=0)
        parts = captured_context["_expanded_score_breakdown"][key]
        check_parts({key: parts})
        torch.testing.assert_close(parts["score"], recorded.detach().mean() * runtime.coefficients[key])
