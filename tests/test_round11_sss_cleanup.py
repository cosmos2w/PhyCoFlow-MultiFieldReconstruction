"""Exact SSS cleanup against pinned pre-cleanup arithmetic through the runtime."""

import subprocess
import types
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import pytest
import torch

pytest.importorskip("gudhi")

from test_frozen_coherence_observer import make_observer

from phycoflow_reconstruction.coherence.scale_compute import third_order_scores
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime

PRE_CLEANUP_COMMIT = "f4a93a379eba38046408913811d962a0e510061b"


@pytest.fixture(scope="module")
def previous_modules():
    root = Path(__file__).resolve().parents[1]
    result = {}
    for name in ("state_compute", "shape_compute", "scale_compute"):
        source = subprocess.check_output([
            "git", "show", f"{PRE_CLEANUP_COMMIT}:src/phycoflow_reconstruction/coherence/{name}.py"
        ], cwd=root)
        module = types.ModuleType(f"phycoflow_reconstruction.coherence._round10_{name}")
        module.__package__ = "phycoflow_reconstruction.coherence"
        exec(compile(source, f"<Round 10 {name}>", "exec"), module.__dict__)  # noqa: S102 - execute pinned historical source for parity
        result[name] = module
    return result


def assert_same(before, after):
    if isinstance(before, torch.Tensor):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert before.requires_grad == after.requires_grad
    elif isinstance(before, Mapping):
        assert tuple(before) == tuple(after)
        for key in before:
            assert_same(before[key], after[key])
    else:
        assert before == after


@pytest.mark.parametrize("fields,members", [(1, 1), (3, 2), (7, 3)])
def test_runtime_values_recording_and_member_parameter_gradients(fields, members, previous_modules, monkeypatch):
    import phycoflow_reconstruction.training.scalable_runtime as runtime_module
    from phycoflow_reconstruction.coherence import query_runtime

    # Zero masses act as an occupation mask; positive masses are nonuniform.
    masses = torch.linspace(.2, 1.8, 16, dtype=torch.double).expand(2, -1).clone()
    masses[:, (3, 11)] = 0
    mode = "deterministic" if members == 1 else "conditional"
    observer, draws, families, artifacts = make_observer(
        mode, field_count=fields, occupation_weights=masses
    )
    runtime = ScalableRuntime(artifacts, families, steps_per_epoch=1,
        expected_provenance=artifacts["provenance"], scoring_mode=mode)
    if members == 3:
        draws = torch.cat((draws, torch.randn(draws[:1].shape,
            generator=torch.Generator().manual_seed(247), dtype=draws.dtype)))
    parameter = torch.linspace(.87, 1.03, fields, dtype=draws.dtype, requires_grad=True)
    endpoints = (draws[:members] * parameter).requires_grad_()
    context = {"generated_weights": masses, "reference_weights": masses,
               "conditional_draws": tuple(endpoints[1:])}
    batch = runtime.sampler.draw()
    rng = torch.random.get_rng_state().clone()
    for name, family in families.items():
        def evaluate(family=family, name=name):
            return runtime._score(name, family, endpoints[0], observer.reference,
                                  observer.coordinates, context, batch)

        runtime.capture_score_components = False
        plain, _, _ = evaluate()
        runtime.capture_score_components = True
        current, blocks, _ = evaluate()
        with monkeypatch.context() as patch:
            patch.setattr(runtime_module, "state_score", previous_modules["state_compute"].score_family)
            patch.setattr(query_runtime, "sampled_scale", previous_modules["scale_compute"].sampled_scale)
            patch.setattr(runtime.adapter, "shape", previous_modules["shape_compute"].LazyPooledShape.from_state_dict(
                runtime.adapter.shape.state_dict()))
            previous, previous_blocks, _ = evaluate()
        assert_same(previous.per_sample_cost, current.per_sample_cost)
        assert_same(previous_blocks, blocks)
        assert_same(previous.diagnostics.get("score_breakdown"), current.diagnostics.get("score_breakdown"))
        assert_same(plain.scalar_loss, current.scalar_loss)
        gradient = torch.autograd.grad(current.scalar_loss, (endpoints, parameter), retain_graph=True)
        for reference in (previous.scalar_loss, plain.scalar_loss):
            expected = torch.autograd.grad(reference, (endpoints, parameter), retain_graph=True)
            for actual, wanted in zip(gradient, expected):
                assert_same(wanted, actual)
        assert all(torch.count_nonzero(member) for member in gradient[0])
    assert torch.equal(rng, torch.random.get_rng_state())
    if fields == 1:
        assert not batch.pair_queries
        assert not artifacts["state_bank"]["mixed_active"]


@pytest.mark.parametrize("empirical", [False, True])
def test_regional_triples_preserve_j3_reduction_and_inactive_queries(previous_modules, empirical):
    generator = torch.Generator().manual_seed(114)
    members = torch.randn(3, 2, 2, 6, 7, generator=generator, dtype=torch.double, requires_grad=True)
    reference = torch.randn(2, 2, 6, 7, generator=generator, dtype=torch.double)
    regions = torch.tensor([[1., 2., 0., 4., 0., 3.], [0., 1., 3., 0., 5., 2.]], dtype=torch.double)
    scales = torch.rand(2, 2, 7, generator=generator, dtype=torch.double) + .5
    queries = [(0, ((0, 0), (1, 3), (0, 6))), (1, ((1, 2), (0, 4), (1, 5)))]
    args = members, reference, queries, regions, scales
    previous = previous_modules["scale_compute"].third_order_scores(
        *args, empirical=empirical, capture_score_components=True)
    current = third_order_scores(*args, empirical=empirical, capture_score_components=True)
    assert_same(previous[0], current[0])
    assert_same(previous[1], current[1])
    assert_same(torch.autograd.grad(previous[0].sum(), members, retain_graph=True)[0],
                torch.autograd.grad(current[0].sum(), members)[0])
    empty = third_order_scores(members[..., :1], reference[..., :1], [], regions,
                              scales[..., :1], capture_score_components=True)
    assert empty[0].shape == (2, 0) and all(value.shape == (2, 0) for value in empty[1].values())


def test_perfect_deterministic_j1_has_zero_scores_and_zero_subgradients():
    observer, _, _, _ = make_observer("deterministic", field_count=1)
    endpoint = observer.reference.unsqueeze(0).clone().requires_grad_()
    values = observer.score_tensors(endpoint)
    assert set(values) == {"state", "scale", "shape"}
    for value in values.values():
        assert torch.count_nonzero(value) == 0
        gradient = torch.autograd.grad(value.sum(), endpoint, retain_graph=True)[0]
        assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) == 0


def test_pooled_artifact_accepts_exact_qualified_round10_source():
    from phycoflow_reconstruction.coherence.families.topology.family import _pooled_source
    from phycoflow_reconstruction.coherence.observer_compatibility import (
        _ROUND10_SHAPE,
        compatible_pooled_source,
    )
    current = _pooled_source()
    saved = deepcopy(current)
    saved["source_sha256"]["shape_compute.py"] = _ROUND10_SHAPE
    assert compatible_pooled_source(saved, current)
    saved["source_sha256"]["shape_compute.py"] = "0" * 64
    assert not compatible_pooled_source(saved, current)
