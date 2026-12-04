"""Versioned PH/location mixture and detached sampled component contracts."""

import random
import subprocess
import types
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("gudhi")

from test_frozen_coherence_observer import make_observer
from test_round8_positional_shape import fitted_shape

from phycoflow_reconstruction.coherence.query_sampling import (
    ConditionQueryGroups,
    SharedQuerySampler,
)
from phycoflow_reconstruction.coherence.shape_compute import (
    LazyPooledShape,
    resolve_shape_mixture,
)
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime

DECLARATION = {"version": "ph_location_epoch_smoothstep_v1", "ph_coefficient": 1.0,
               "location_coefficient": 0.2, "ramp_epochs": 100.0}


@pytest.mark.parametrize("epoch,fraction", [(0, 0), (25, .15625), (50, .5),
                                            (75, .84375), (100, 1), (150, 1)])
def test_resolved_schedule_uses_accepted_reporting_clock(epoch, fraction):
    resolved = resolve_shape_mixture(DECLARATION, step=12 * epoch, steps_per_epoch=12)
    assert resolved["reporting_epoch"] == epoch
    assert resolved["ph_coefficient"] == 1
    assert resolved["location_coefficient"] == .2
    assert resolved["ramp_fraction"] == pytest.approx(fraction)
    assert resolved["effective_location_coefficient"] == pytest.approx(.2 * fraction)


@pytest.mark.parametrize("change", [
    {"ramp_epochs": 0}, {"ramp_epochs": float("inf")}, {"ph_coefficient": -1},
    {"location_coefficient": float("nan")}, {"location_coefficient": True},
    {"version": "unknown"}, {"extra": 1},
])
def test_invalid_schedule_is_not_silently_accepted(change):
    with pytest.raises(ValueError):
        resolve_shape_mixture({**DECLARATION, **change}, step=0, steps_per_epoch=12)


@pytest.mark.parametrize("step,clock", [(-1, 12), (True, 12), (1, 0), (1, 12.0)])
def test_schedule_requires_an_accepted_action_clock(step, clock):
    with pytest.raises(ValueError):
        resolve_shape_mixture(DECLARATION, step=step, steps_per_epoch=clock)


@pytest.mark.parametrize("member_count", [1, 2])
def test_zero_location_equals_base_values_gradients_and_rng(member_count):
    base, position, batch, queries, source, target = fitted_shape(fields=2, size=(4, 5))
    spatial = LazyPooledShape.from_state_dict(base.state_dict())
    spatial.set_position(position)
    members = torch.stack([source + .11 * i for i in range(member_count)]).requires_grad_()
    kwargs = {"exhaustive": True, "mode": "paired" if member_count == 1 else "conditional"}
    second = None if member_count == 1 else members[1]
    rng = torch.random.get_rng_state().clone()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    expected = base.score(members[0], second, target, batch, **kwargs)
    actual = spatial.score(members[0], second, target, batch, ph_coefficient=1.,
                           location_coefficient=0., **kwargs)
    recorded, _ = spatial.score(members[0], second, target, batch, ph_coefficient=1.,
                                location_coefficient=0., capture_score_components=True, **kwargs)
    for kind in ("self", "mutual"):
        torch.testing.assert_close(expected[kind], actual[kind], rtol=0, atol=0)
        torch.testing.assert_close(expected[kind], recorded[kind], rtol=0, atol=0)
        expected_grad = torch.autograd.grad(expected[kind].sum(), members, retain_graph=True)[0]
        for value in (actual[kind], recorded[kind]):
            torch.testing.assert_close(expected_grad, torch.autograd.grad(
                value.sum(), members, retain_graph=True)[0], rtol=0, atol=0)
    base_reference = base.compile_reference(target, queries)
    spatial_reference = spatial.compile_reference(target, queries)
    base_compiled = base.score_compiled(members, queries, base_reference)
    spatial_compiled = spatial.score_compiled(members, queries, spatial_reference,
                                               ph_coefficient=1., location_coefficient=0.)
    for kind in ("self", "mutual"):
        torch.testing.assert_close(base_compiled[kind], spatial_compiled[kind], rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(base_compiled[kind].sum(), members, retain_graph=True)[0],
            torch.autograd.grad(spatial_compiled[kind].sum(), members, retain_graph=True)[0],
            rtol=0, atol=0,
        )
    assert torch.equal(rng, torch.random.get_rng_state())
    assert random.getstate() == python_rng
    after_numpy_rng = np.random.get_state()
    assert after_numpy_rng[0] == numpy_rng[0] and after_numpy_rng[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(after_numpy_rng[1], numpy_rng[1])


@pytest.mark.parametrize("member_count", [1, 2])
def test_declared_mixture_compiled_direct_and_detached_components(member_count):
    shape, position, batch, queries, source, target = fitted_shape(fields=2, size=(4, 5))
    shape.set_position(position)
    members = torch.stack([source + .11 * i for i in range(member_count)]).requires_grad_()
    args = {"exhaustive": True, "mode": "paired" if member_count == 1 else "conditional",
                "ph_coefficient": 1., "location_coefficient": .2}
    second = None if member_count == 1 else members[1]
    direct, parts = shape.score(members[0], second, target, batch, **args,
                                capture_score_components=True, capture_unweighted_components=True)
    compiled = shape.score_compiled(members, queries, shape.compile_reference(target, queries),
                                    ph_coefficient=1., location_coefficient=.2,
                                    include_components=True)
    for kind in ("self", "mutual"):
        torch.testing.assert_close(direct[kind], compiled[kind], rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(direct[kind], parts[f"{kind}.unweighted.ph"]
                                   + .2 * parts[f"{kind}.unweighted.position"])
        torch.testing.assert_close(
            torch.autograd.grad(direct[kind].sum(), members, retain_graph=True)[0],
            torch.autograd.grad(compiled[kind].sum(), members, retain_graph=True)[0],
            rtol=3e-6, atol=3e-7,
        )
        for category in ("ph.finite", "ph.essential", "position"):
            compiled_category = category.removeprefix("ph.")
            for term in ("attraction", "separation", "score"):
                value = parts[f"{kind}.{category}.{term}"]
                raw = parts[f"{kind}.raw.{category}.{term}"]
                assert not value.requires_grad and not raw.requires_grad
                torch.testing.assert_close(value, compiled[f"{kind}.{compiled_category}.{term}"],
                                           rtol=2e-6, atol=2e-7)
                torch.testing.assert_close(raw, compiled[f"{kind}.raw.{category}.{term}"],
                                           rtol=2e-6, atol=2e-7)
                if member_count == 1 and term == "separation":
                    assert torch.count_nonzero(value) == 0


def test_query_multiplicity_weights_raw_and_effective_components_once():
    shape, position, batch, _, source, target = fitted_shape(fields=2, size=(4, 5))
    shape.set_position(position)
    modified = replace(batch,
        self_queries=tuple(replace(draw, count=2 * draw.count) for draw in batch.self_queries),
        pair_queries=tuple(replace(draw, count=3 * draw.count) for draw in batch.pair_queries))
    members = torch.stack((source, source + .11)).requires_grad_()
    def evaluate(queries):
        return shape.score(members[0], members[1], target, queries, exhaustive=True,
                           ph_coefficient=1., location_coefficient=.2,
                           capture_score_components=True, capture_unweighted_components=True)
    first, first_parts = evaluate(batch)
    second, second_parts = evaluate(modified)
    for kind, factor in (("self", 2), ("mutual", 3)):
        torch.testing.assert_close(second[kind], factor * first[kind])
        for category in ("ph.finite", "ph.essential", "position", "raw.ph.finite",
                         "raw.ph.essential", "raw.position"):
            for term in ("attraction", "separation", "score"):
                key = f"{kind}.{category}.{term}"
                torch.testing.assert_close(second_parts[key], factor * first_parts[key])
        torch.testing.assert_close(
            torch.autograd.grad(second[kind].sum(), members, retain_graph=True)[0],
            factor * torch.autograd.grad(first[kind].sum(), members, retain_graph=True)[0])


def test_legacy_absent_declaration_matches_round9_code_exactly():
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(["git", "show",
        "ded38d3263e532c8ad4dbbdf1667ef9b24b7c3dc:src/phycoflow_reconstruction/coherence/shape_compute.py"], cwd=root)
    historical = types.ModuleType("phycoflow_reconstruction.coherence._round9_shape")
    historical.__package__ = "phycoflow_reconstruction.coherence"
    exec(compile(source, "<round9 Shape>", "exec"), historical.__dict__)  # noqa: S102 - execute pinned historical source for parity
    shape, position, batch, queries, source, target = fitted_shape(fields=2, size=(4, 5))
    shape.set_position(position)
    previous = historical.LazyPooledShape.from_state_dict(shape.state_dict())
    members = torch.stack((source, source + .11)).requires_grad_()
    old, old_parts = previous.score(members[0], members[1], target, batch,
                                    exhaustive=True, capture_score_components=True)
    new, new_parts = shape.score(members[0], members[1], target, batch,
                                 exhaustive=True, capture_score_components=True)
    assert old_parts.keys() == new_parts.keys()
    for key in old_parts:
        torch.testing.assert_close(old_parts[key], new_parts[key], rtol=0, atol=0)
    old_compiled = previous.score_compiled(members, queries, previous.compile_reference(target, queries),
                                           include_components=True)
    new_compiled = shape.score_compiled(members, queries, shape.compile_reference(target, queries),
                                        include_components=True)
    assert old_compiled.keys() == new_compiled.keys()
    for key in old_compiled:
        torch.testing.assert_close(old_compiled[key], new_compiled[key], rtol=0, atol=0)
    for kind in ("self", "mutual"):
        torch.testing.assert_close(old[kind], new[kind], rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(old[kind].sum(), members, retain_graph=True)[0],
                                   torch.autograd.grad(new[kind].sum(), members, retain_graph=True)[0],
                                   rtol=0, atol=0)


def test_pooled_compatibility_accepts_pinned_round9_shape_only():
    from phycoflow_reconstruction.coherence.families.topology.family import _pooled_source
    from phycoflow_reconstruction.coherence.observer_compatibility import (
        _PAIRS,
        _ROUND9_SHAPE,
        compatible_pooled_source,
    )

    current = _pooled_source()
    assert current["source_sha256"]["shape_compute.py"] == _PAIRS["pooled"]["shape_compute.py"][1]
    saved = deepcopy(current)
    saved["source_sha256"]["shape_compute.py"] = _ROUND9_SHAPE
    assert compatible_pooled_source(saved, current)
    saved["source_sha256"]["shape_compute.py"] = "0" * 64
    assert not compatible_pooled_source(saved, current)


@pytest.mark.parametrize("member_count,grouped", [(1, False), (2, True)])
def test_adapter_raw_and_weighted_components_apply_each_factor_once(member_count, grouped, monkeypatch):
    from phycoflow_reconstruction.coherence.positional_shape import PositionalShapeFitter
    from phycoflow_reconstruction.coherence.query_runtime import _shape_grid
    from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch

    observer, draws, families, artifact = make_observer("conditional")
    shape = LazyPooledShape.from_state_dict(artifact["shape_artifact"])
    family = families["topology"]
    target = _shape_grid(family, observer.reference, observer.reference)
    source = _shape_grid(family, draws[0], observer.reference)
    queries = shape.compile_queries((full_target_query_batch(2),), exhaustive=True)
    fitter = PositionalShapeFitter(shape, family.grid_coordinates, torch.ones(target.shape[-2:]))
    fitter.observe_reference(target, queries)
    fitter.freeze_thresholds()
    fitter.observe_pair(source, target, queries)
    shape.set_position(fitter.freeze())
    artifact = deepcopy(artifact)
    artifact["shape_artifact"] = shape.state_dict()
    artifact["sha256"] = _digest({k: v for k, v in artifact.items() if k != "sha256"})
    runtime = ScalableRuntime(artifact, families, steps_per_epoch=12,
                              expected_provenance=artifact["provenance"])
    family.spatial_objective.weights.update({"self.persistence": .7, "mutual.persistence": 1.3})
    coefficients = {**runtime.coefficients, "shape.self": 1.7, "shape.mutual": .4}
    sampler = SharedQuerySampler(observer.fields, seed=91, epsilon=1.)
    batches = []
    for _ in range(2 if grouped else 1):
        batches.append(sampler.draw())
        sampler.finish()
    batch = ConditionQueryGroups(tuple(batches)) if grouped else batches[0]
    members = draws[:member_count].detach().requires_grad_()
    context = {"field_order": observer.fields, "scoring_mode": "deterministic" if member_count == 1 else "conditional",
               "conditional_draws": tuple(members[1:]), "score_all_conditional_draws": True,
               "_shape_mixture": DECLARATION, "_shape_reporting_step": 600,
               "_shape_steps_per_epoch": 12}
    def evaluate(extra):
        return runtime.adapter.score("topology", members[0], observer.reference,
            coordinates=observer.coordinates, context={**context, **extra},
            batch=batch, coefficients=coefficients)[0]
    rng = torch.random.get_rng_state().clone()
    baseline = evaluate({})
    with monkeypatch.context() as guard:
        def unexpected_vjp(*args, **kwargs):
            raise AssertionError("component capture must not perform a VJP")
        guard.setattr(torch.autograd, "grad", unexpected_vjp)
        measured = evaluate({"_capture_score_components": True, "_shape_capture_components": True,
                             "_shape_capture_unweighted_components": True})
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(baseline.scalar_loss, measured.scalar_loss, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(baseline.scalar_loss, members, retain_graph=True)[0],
                               torch.autograd.grad(measured.scalar_loss, members, retain_graph=True)[0],
                               rtol=0, atol=0)
    effective = measured.diagnostics["score_breakdown"]
    raw = measured.diagnostics["raw_score_breakdown"]
    metadata = measured.diagnostics["shape_mixture"]
    assert metadata["effective_location_coefficient"] == pytest.approx(.1)
    live = measured.diagnostics["shape_unweighted_component_tensors"]
    contributions = measured.diagnostics["shape_component_tensors"]
    torch.testing.assert_close(measured.scalar_loss, contributions["ph"] + contributions["position"])
    torch.testing.assert_close(measured.scalar_loss, live["ph"] + .1 * live["position"])
    for kind, physical_prefit in (("self", .7 * 1.7), ("mutual", 1.3 * .4)):
        for category in ("ph.finite", "ph.essential", "position"):
            key = f"shape.{kind}.{category}"
            factor = physical_prefit * (1 if category.startswith("ph.") else .1 / metadata["location_unit"])
            for term in ("attraction", "separation", "score"):
                assert not effective[key][term].requires_grad and not raw[key][term].requires_grad
                torch.testing.assert_close(effective[key][term], raw[key][term] * factor)
            torch.testing.assert_close(raw[key]["attraction"] - raw[key]["separation"], raw[key]["score"])
            if member_count == 1:
                assert raw[key]["separation"] == 0
    torch.testing.assert_close(sum(v["score"] for v in effective.values()), measured.scalar_loss)
    if member_count == 2:
        at_source = evaluate({"_shape_reporting_step": 0, "_shape_capture_unweighted_components": True})
        assert at_source.diagnostics["shape_mixture"]["effective_location_coefficient"] == 0
        components = at_source.diagnostics["shape_unweighted_component_tensors"]
        torch.testing.assert_close(at_source.scalar_loss, components["ph"], rtol=0, atol=0)
        for component in ("ph", "position"):
            gradient = torch.autograd.grad(components[component], members, retain_graph=True)[0]
            assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0


def test_explicit_ph_only_does_not_require_position_artifact():
    observer, draws, families, artifact = make_observer("conditional")
    runtime = ScalableRuntime(artifact, families, steps_per_epoch=12,
                              expected_provenance=artifact["provenance"])
    sampler = SharedQuerySampler(observer.fields, seed=2, epsilon=1.)
    batch = sampler.draw()
    context = {"field_order": observer.fields, "scoring_mode": "conditional",
               "conditional_draws": (draws[1],), "_capture_score_components": True,
               "_shape_mixture": {**DECLARATION, "location_coefficient": 0.},
               "_shape_reporting_step": 0, "_shape_steps_per_epoch": 12}
    result = runtime.adapter.score("topology", draws[0], observer.reference,
        coordinates=observer.coordinates, context=context, batch=batch, coefficients=runtime.coefficients)[0]
    assert result.diagnostics["shape_mixture"]["location_unit"] is None
    assert all("position" not in key for key in result.diagnostics["raw_score_breakdown"])
    context["_shape_mixture"] = DECLARATION
    with pytest.raises(ValueError, match="positional observer"):
        runtime.adapter.score("topology", draws[0], observer.reference,
            coordinates=observer.coordinates, context=context, batch=batch, coefficients=runtime.coefficients)
