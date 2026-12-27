"""Qualified State-loader compatibility for the Round 13 native calibration guard."""

import ast
import copy
import hashlib
import subprocess
import types
from pathlib import Path

import pytest
import torch
from test_conditional_quantile_fair import config, ctx, family

from phycoflow_reconstruction.coherence.families.global_distribution import conditional
from phycoflow_reconstruction.coherence.measures import measure_fingerprint
from phycoflow_reconstruction.coherence.observer_compatibility import (
    _CONDITIONAL_STATE_CURRENT,
    _CONDITIONAL_STATE_OLD,
    _DRAW_ROUTING_CURRENT,
    _DRAW_ROUTING_OLD,
    _DRAW_ROUTING_SCALABLE_GUARD,
    compatible_conditional_state_source,
)
from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer

PRE_GUARD_COMMIT = "d20d7a6"
CONDITIONAL_PATH = "src/phycoflow_reconstruction/coherence/families/global_distribution/conditional.py"
ROUTING_PATH = "src/phycoflow_reconstruction/training/coherence_sampling.py"


def previous_source(path):
    return subprocess.check_output(
        ["git", "show", f"{PRE_GUARD_COMMIT}:{path}"], cwd=Path(__file__).resolve().parents[1]
    )


def historical_identity(routing):
    identity = conditional._implementation_identity()
    identity["sources"]["conditional"] = _CONDITIONAL_STATE_OLD
    identity["sources"]["draw_routing"] = routing
    return identity


def old_family(routing):
    source = previous_source(CONDITIONAL_PATH)
    assert hashlib.sha256(source).hexdigest() == _CONDITIONAL_STATE_OLD
    module = types.ModuleType(
        "phycoflow_reconstruction.coherence.families.global_distribution._round12_conditional"
    )
    module.__package__ = "phycoflow_reconstruction.coherence.families.global_distribution"
    module.__file__ = conditional.__file__
    exec(compile(source, "<pinned Round 12 conditional State>", "exec"), module.__dict__)  # noqa: S102 - execute hash-pinned historical source for parity
    module._implementation_identity = lambda: historical_identity(routing)
    result = module.ConditionalQuantileFairFamily(
        config(), DataSpec(("f0", "f1"), ("1", "1"), 2, (4,)), FieldNormalizer.identity(2)
    )
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0])
    result.bind_measure_artifact(measure_fingerprint(weights), weights=weights)
    return result


@pytest.mark.parametrize("routing", [_DRAW_ROUTING_OLD, _DRAW_ROUTING_SCALABLE_GUARD])
@pytest.mark.parametrize("members", [2, 4])
def test_historical_artifact_load_preserves_values_member_gradients_and_saved_identity(
    routing, members, tmp_path
):
    before = old_family(routing)
    path = tmp_path / "frozen_state.pt"
    torch.save(before.state_artifact(), path)
    original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    artifact = torch.load(path, weights_only=True)
    identity = copy.deepcopy(artifact["implementation_identity"])
    after = family()
    after.load_state_artifact(artifact)
    assert artifact["implementation_identity"] == identity
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_hash
    assert after.state_artifact()["implementation_identity"] == conditional._implementation_identity()
    for key, value in before.state_dict().items():
        assert torch.equal(value, after.state_dict()[key])

    rng = torch.Generator().manual_seed(571)
    draws = torch.randn(members, 1, 4, 2, dtype=torch.double, generator=rng, requires_grad=True)
    reference = torch.randn(1, 4, 2, dtype=torch.double, generator=rng)
    context = ctx(
        generated_weights=torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.double),
        reference_weights=torch.tensor([[4.0, 1.0, 3.0, 2.0]], dtype=torch.double),
        conditional_draws=tuple(draws[1:]),
        score_all_conditional_draws=True,
    )
    old_result, new_result = (
        observer(draws[0], reference, context=context) for observer in (before, after)
    )
    for attr in ("scalar_loss", "per_sample_cost"):
        assert torch.equal(getattr(old_result, attr), getattr(new_result, attr))
    old_gradient = torch.autograd.grad(old_result.scalar_loss, draws, retain_graph=True)[0]
    new_gradient = torch.autograd.grad(new_result.scalar_loss, draws)[0]
    assert torch.equal(old_gradient, new_gradient)
    assert all(torch.count_nonzero(member) for member in new_gradient)


@pytest.mark.parametrize(
    "source", ["conditional", "draw_routing", "v3_family", "self_marginal", "cross_joint",
               "numerical_base", "measures", "registry"]
)
def test_qualified_compatibility_rejects_unknown_saved_sources(source):
    artifact = old_family(_DRAW_ROUTING_OLD).state_artifact()
    artifact["implementation_identity"]["sources"][source] = "0" * 64
    with pytest.raises(ValueError, match="identity"):
        family().load_state_artifact(artifact)


@pytest.mark.parametrize("key", ["format", "numerical_backend"])
def test_qualified_compatibility_preserves_all_other_identity_metadata(key):
    artifact = old_family(_DRAW_ROUTING_SCALABLE_GUARD).state_artifact()
    artifact["implementation_identity"][key] = "unknown"
    with pytest.raises(ValueError, match="identity"):
        family().load_state_artifact(artifact)


@pytest.mark.parametrize("source", ["conditional", "draw_routing", "v3_family"])
def test_qualified_transition_rejects_unknown_runtime_sources(source):
    saved = historical_identity(_DRAW_ROUTING_OLD)
    current = conditional._implementation_identity()
    current["sources"][source] = "0" * 64
    assert not compatible_conditional_state_source(saved, current)


def test_qualified_loader_still_checks_complete_scientific_configuration():
    artifact = old_family(_DRAW_ROUTING_OLD).state_artifact()
    artifact["config"]["units"] = "physical_units"
    with pytest.raises(ValueError, match="config mismatch"):
        family().load_state_artifact(artifact)


def test_explicit_prefit_transition_accepts_the_preceding_current_state_artifact():
    instance = family()
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0])
    instance.bind_measure_artifact(measure_fingerprint(weights), weights=weights)
    artifact = instance.state_artifact()
    artifact["implementation_identity"]["sources"]["draw_routing"] = _DRAW_ROUTING_SCALABLE_GUARD
    instance.load_state_artifact(artifact)
    assert instance.state_artifact()["implementation_identity"] == conditional._implementation_identity()


def test_pinned_transition_changes_only_loader_admission_and_scalable_fit_guard():
    root = Path(__file__).resolve().parents[1]
    current = conditional._implementation_identity()
    assert current["sources"]["conditional"] == _CONDITIONAL_STATE_CURRENT
    assert current["sources"]["draw_routing"] == _DRAW_ROUTING_CURRENT
    old_conditional = ast.parse(previous_source(CONDITIONAL_PATH))
    new_conditional = ast.parse((root / CONDITIONAL_PATH).read_bytes())

    def functions(tree):
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name != "load_state_artifact"
        }

    assert functions(old_conditional) == functions(new_conditional)
    old_routing_bytes = previous_source(ROUTING_PATH)
    assert hashlib.sha256(old_routing_bytes).hexdigest() == _DRAW_ROUTING_OLD
    old_routing, new_routing = ast.parse(old_routing_bytes), ast.parse((root / ROUTING_PATH).read_bytes())
    guards = [
        node for node in ast.walk(new_routing)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.BoolOp)
        and any(
            isinstance(value, ast.Call) and ast.unparse(value.func) == "getattr"
            and len(value.args) > 1 and isinstance(value.args[1], ast.Constant)
            and value.args[1].value == "requires_full_grid_calibration"
            for value in node.test.values
        )
    ]
    assert len(guards) == 1 and len(guards[0].test.values) == 4
    assert ast.unparse(guards[0].test.values[-1]) == (
        "not config['coherence'].get('scalable_anchored_coherence', {}).get('enabled', False)"
    )
    guards[0].test.values.pop()

    class RemovePrefitAccessor(ast.NodeTransformer):
        def __init__(self):
            self.replaced = 0

        def visit_ImportFrom(self, node):
            if node.module == "config.spatial_support" and node.level == 2:
                assert [(name.name, name.asname) for name in node.names] == [("prefit_point_count", None)]
                return None
            return node

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "prefit_point_count":
                assert len(node.args) == 1 and ast.unparse(node.args[0]) == "config"
                assert not node.keywords
                self.replaced += 1
                return ast.parse('int(config["coherence"]["compute_budget"]["point_count"])', mode="eval").body
            return self.generic_visit(node)

    normalize = RemovePrefitAccessor()
    assert ast.dump(old_routing, include_attributes=False) == ast.dump(
        normalize.visit(new_routing), include_attributes=False,
    )
    assert normalize.replaced == 2
