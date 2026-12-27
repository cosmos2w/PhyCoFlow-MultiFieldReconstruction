from types import SimpleNamespace

import pytest
import torch

from phycoflow_reconstruction.training.internal_calibration import BLOCKS
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime


def test_calibration_gradient_norm_retains_imaginary_components():
    from phycoflow_reconstruction.training.internal_calibration import gradient_norm

    weight = torch.tensor(1 + 2j, requires_grad=True)
    loss = 3 * weight.real + 4 * weight.imag

    assert gradient_norm(loss, (weight,)) == 5.0


def test_runtime_deploys_and_restores_fixed_profile(monkeypatch):
    import phycoflow_reconstruction.training.scalable_runtime as module
    monkeypatch.setattr(module, "ScalableQueryAdapter", lambda *args: None)
    monkeypatch.setattr(module, "validate_scalable_artifacts", lambda *args: None)
    monkeypatch.setattr(module, "validate_bank", lambda *args, **kwargs: None)
    fields = ("a", "b", "c")
    families = {k: SimpleNamespace(field_names=fields) for k in
                ("global_distribution", "multiscale_spectrum", "topology")}
    keys = [f"{f}.{b}" for f, blocks in BLOCKS.items() for b in blocks]
    provenance = {"split": "train", "field_order": fields, "sample_ids": ("id",),
                  "source_checkpoint_sha256": "a" * 64, "normalizer_sha256": "b" * 64,
                  "support_sha256": "c" * 64, "config_sha256": "d" * 64, "definition_version": "v1"}
    bank = {"sha256": "e" * 64, "population_ids": ["id"], "directions": [], "triples": [],
            "block_units": {"state.group_projection": 1., "scale.third_order": 1.},
            "policy_qualified": True, "policy_mode": "fixed_source_profile",
            "policy_pair_probabilities": [.2, .3, .5], "policy_profile_sha256": "f" * 64}
    artifact = {"sha256": "9" * 64, "provenance": provenance, "adaptive_bank": bank,
                "state_bank": {"field_order": fields},
                "shape_artifact": {"provenance": {"split": "train", "source_checkpoint_sha256": "a" * 64}},
                "priorities": {k: 1. for k in keys}, "units": {k: 1. for k in keys},
                "active": {k: True for k in keys}}
    runtime = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance)
    restored = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance)
    restored.load_state_dict(runtime.state_dict())
    assert not runtime.policy_enabled
    assert runtime.sampler.fixed_probabilities == (.2, .3, .5)
    assert runtime.sampler.draw() == restored.sampler.draw()

    # A shared qualified bank must not change the control's proposal.
    control = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance,
                              allocation_mode="uniform", uniform_epochs=10)
    assert control.sampler.fixed_probabilities is None
    assert all(query.probability == pytest.approx(1 / 3) for query in control.sampler.draw().pair_queries)

    from phycoflow_reconstruction.training.internal_calibration import fit_common_prefit
    delayed = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance,
                              allocation_mode="qualified_fixed", uniform_epochs=10)
    parameter = torch.nn.Parameter(torch.tensor(1.))
    prefit = fit_common_prefit(delayed.calibration, [(["id"], {k: parameter for k in keys})],
                              (parameter,), binding={"split": "train"})
    for step in range(10):
        delayed.begin_step(step)
        assert all(query.probability == pytest.approx(1 / 3) for query in delayed.batch.pair_queries)
        values = {kind: {q.index: 1. for q in getattr(delayed.batch, f"{kind}_queries")}
                  for kind in ("self", "pair")}
        delayed.difficulties = {name: values for name in ("multiscale_spectrum", "topology")}
        delayed.finish_step(True)
    resumed = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance,
                              allocation_mode="qualified_fixed", uniform_epochs=10)
    resumed.calibration.load_prefit(prefit)
    resumed.load_state_dict(delayed.state_dict())
    delayed.begin_step(10)
    resumed.begin_step(10)
    assert delayed.batch == resumed.batch
    assert delayed.sampler.fixed_probabilities == (.2, .3, .5)

    grouped = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance,
                              allocation_mode="uniform", condition_query_groups=8)
    grouped.calibration.load_prefit(prefit)
    # The actual-action diagnostic resets its transaction for every shadow.
    import weakref
    from copy import deepcopy

    from scripts.qualification.car_scale_actual_adam_action import rollback_shadow
    saved = deepcopy(grouped.state_dict())
    for _ in range(2):
        grouped.load_state_dict(saved)
        grouped.begin_step(0)
        graph_tensor = torch.tensor(1., requires_grad=True) * 2
        graph_ref = weakref.ref(graph_tensor)
        grouped.blocks['retained_graph'] = graph_tensor
        del graph_tensor
        rollback_shadow(grouped)
        assert grouped.batch is None
        rolled = grouped.state_dict()
        assert rolled.pop('sampler_seconds') >= 0
        expected = deepcopy(saved); expected.pop('sampler_seconds')
        assert rolled == expected
        grouped.load_state_dict(saved)
        assert grouped.state_dict() == saved
        assert graph_ref() is None
    grouped.begin_step(0)
    initial = grouped.batch
    grouped.finish_step(False)
    grouped.begin_step(0)
    assert grouped.batch == initial
    values = {kind: {q.index: 1. for batch in grouped.batch.batches
                     for q in getattr(batch, f"{kind}_queries")}
              for kind in ("self", "pair")}
    grouped.difficulties = {name: values for name in ("multiscale_spectrum", "topology")}
    receipt = grouped.finish_step(False, consume_rejected=True)
    assert not receipt["update_accepted"]
    restored_grouped = ScalableRuntime(artifact, families, steps_per_epoch=1, expected_provenance=provenance,
                                       allocation_mode="uniform", condition_query_groups=8)
    restored_grouped.calibration.load_prefit(prefit)
    restored_grouped.load_state_dict(grouped.state_dict())
    grouped.begin_step(1)
    restored_grouped.begin_step(1)
    assert grouped.batch == restored_grouped.batch


@pytest.mark.parametrize("factored", [False, True])
@pytest.mark.parametrize("increment", [False, True])
def test_runtime_acceptance_calibration_and_resume(monkeypatch, factored, increment):
    import phycoflow_reconstruction.training.scalable_runtime as module

    monkeypatch.setattr(module, "ScalableQueryAdapter", lambda *args: None)
    monkeypatch.setattr(module, "validate_scalable_artifacts", lambda *args: None)
    fields = ("u", "v")
    families = {
        k: SimpleNamespace(field_names=fields)
        for k in ("global_distribution", "multiscale_spectrum", "topology")
    }
    keys = [f"{f}.{b}" for f, blocks in BLOCKS.items() for b in blocks]
    provenance = {
        "split": "train",
        "field_order": fields,
        "sample_ids": ("train:1",),
        "source_checkpoint_sha256": "a" * 64,
        "normalizer_sha256": "b" * 64,
        "support_sha256": "c" * 64,
        "config_sha256": "d" * 64,
        "definition_version": "v1",
    }
    artifacts = {
        "sha256": "f" * 64,
        "provenance": provenance,
        "state_bank": {"field_order": fields},
        "shape_artifact": {"provenance": {"split": "train", "source_checkpoint_sha256": "a" * 64}},
        "priorities": {k: 1.0 for k in keys},
        "units": {k: 1.0 for k in keys},
        "active": {k: True for k in keys},
    }
    options = (
        {"scale_objective": "increment", "increment_observer": (None, None, "1" * 64)}
        if increment else {}
    )
    runtime = ScalableRuntime(
        artifacts, families, steps_per_epoch=1, expected_provenance=provenance, **options
    )
    if increment:
        assert runtime.sampler.epsilon == 1
        assert all(not key.startswith("scale.") for key in runtime.calibration.active)
    model = torch.nn.Linear(1, 1, bias=False)

    def fake_score(name, family, prediction, reference, coords, context, batch):
        prefix = {
            "global_distribution": "state",
            "multiscale_spectrum": "scale",
            "topology": "shape",
        }[name]
        value = model.weight if prediction is None else prediction + context["conditional_draws"][0]
        blocks = {f"{prefix}.{b}": value.square().sum() for b in BLOCKS[prefix]}
        difficulties = (
            None
            if prefix == "state"
            else {
                "self": {q.index: 1.0 for q in batch.self_queries},
                "pair": {q.index: 1.0 for q in batch.pair_queries},
            }
        )
        return None, blocks, difficulties

    monkeypatch.setattr(runtime, "_score", fake_score)
    runtime.begin_step(0)
    original = runtime.batch
    runtime.finish_step(False)
    runtime.begin_step(0)
    assert runtime.batch == original
    for step in range(10):
        if step:
            runtime.begin_step(step)
        for name, family in families.items():
            runtime.score_family(name, family, None, None, coordinates=None, context={})
        context = {"sample_ids": ("train:1",), "query_indices": torch.tensor([[0, 1]])}
        if factored:
            live = model(torch.ones(1, 1))
            draw = 2 * live
            endpoint = live.detach().requires_grad_(True)
            context["conditional_draws"] = (draw.detach().requires_grad_(True),)
            runtime.prepare_probe(model, endpoint, None, None, context, live_endpoints=(live, draw))
        else:
            runtime.prepare_probe(model, None, None, None, context)
        if runtime.pending_probe:
            assert all(value > 0 for value in runtime.pending_probe.values())
        runtime.finish_step(True)
    assert runtime.calibration.coefficients is not None
    assert [r["epoch"] for r in runtime.calibration.records] == [1, 3, 6, 8, 10]
    state = runtime.state_dict()
    restored = ScalableRuntime(
        artifacts, families, steps_per_epoch=1, expected_provenance=provenance, **options
    )
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    from copy import deepcopy

    if increment:
        with pytest.raises(ValueError, match="identity"):
            restored.load_state_dict({**state, "increment_sha256": "2" * 64})
    broken = deepcopy(state)
    broken["sampler"]["counter"] -= 1
    with pytest.raises(ValueError, match="cursor"):
        restored.load_state_dict(broken)
    broken = deepcopy(state)
    broken["sampler"]["epsilon"] = 0.1
    with pytest.raises(ValueError, match="settings"):
        restored.load_state_dict(broken)
    with pytest.raises(ValueError, match="provenance"):
        ScalableRuntime(
            artifacts,
            families,
            steps_per_epoch=1,
            expected_provenance={**provenance, "support_sha256": "other"},
        )


def test_expanded_bank_runtime_calibration_rollback_and_resume(monkeypatch):
    import phycoflow_reconstruction.training.scalable_runtime as module
    from phycoflow_reconstruction.coherence.adaptive_fitting import _digest
    from phycoflow_reconstruction.contracts import FamilyResult

    fields = ("a", "b", "c")
    provenance = {
        "split": "train",
        "field_order": fields,
        "sample_ids": ("train:1",),
        "source_checkpoint_sha256": "a" * 64,
        "normalizer_sha256": "b" * 64,
        "support_sha256": "c" * 64,
        "config_sha256": "d" * 64,
        "definition_version": "v1",
    }
    bank = {
        "version": "adaptive_measured_train_bank_v1",
        "policy_qualified": True,
        "policy_mode": "fixed_source_profile",
        "policy_pair_probabilities": [0.2, 0.3, 0.5],
        "policy_profile_sha256": "e" * 64,
        "policy_incremental_pair_costs": [1.0, 1.0, 1.0],
        "split": "TRAIN",
        "field_order": list(fields),
        "source_identity": provenance["source_checkpoint_sha256"],
        "support_identity": provenance["support_sha256"],
        "population_ids": ["train:1"],
        "physical_masses": [0.25] * 4,
        "directions": [[1.0, -1.0, 0.0]],
        "triples": [[0, [[0, 0], [0, 1], [0, 2]]]],
        "region_masses": [[0.25] * 4],
        "triple_scales": [[[1.0, 1.0, 1.0]]],
        "target_weights": {"state.group_projection": [1.0], "scale.third_order": [1.0]},
        "block_units": {"state.group_projection": 1.0, "scale.third_order": 1.0},
    }
    bank["sha256"] = _digest(bank)
    keys = [f"{f}.{b}" for f, blocks in BLOCKS.items() for b in blocks]
    artifacts = {
        "sha256": "f" * 64,
        "provenance": provenance,
        "state_bank": {"field_order": fields},
        "shape_artifact": {"provenance": {"split": "train", "source_checkpoint_sha256": "a" * 64}},
        "priorities": {k: 1.0 for k in keys},
        "units": {k: 1.0 for k in keys},
        "active": {k: True for k in keys},
        "adaptive_bank": bank,
    }

    class State:
        field_names = fields

        def _endpoint_measures(self, prediction, reference, context, required):
            return torch.ones(1, 4), torch.ones(1, 4)

    class FakeAdapter:
        def __init__(self, *args):
            pass

        def score(self, name, prediction, reference, *, coordinates, context, batch, coefficients):
            prefix = "scale" if name == "multiscale_spectrum" else "shape"
            core = prediction.square().mean()
            result = FamilyResult({}, core.expand(len(reference)), core, {})
            blocks = {f"{prefix}.{b}": core for b in BLOCKS[prefix]}
            difficulties = {
                "self": {q.index: 1.0 for q in batch.self_queries},
                "pair": {q.index: 1.0 for q in batch.pair_queries},
            }
            if context.get("_adaptive_capture_leaves"):
                difficulties = {
                    kind: {i: core for i in rows} for kind, rows in difficulties.items()
                }
            return result, blocks, difficulties

    monkeypatch.setattr(module, "ScalableQueryAdapter", FakeAdapter)
    monkeypatch.setattr(module, "validate_scalable_artifacts", lambda *args: None)
    monkeypatch.setattr(module, "spectral_filter", lambda family, x: x.unsqueeze(-3))
    families = {
        "global_distribution": State(),
        "multiscale_spectrum": SimpleNamespace(field_names=fields),
        "topology": SimpleNamespace(field_names=fields),
    }
    model = torch.nn.Linear(3, 3, bias=False)
    inputs = torch.tensor([[[1.0, 2.0, 4.0], [2.0, -1.0, 3.0], [-2.0, 1.0, 1.0], [1.0, 3.0, -1.0]]])
    reference = inputs * 0.7

    def fake_state(family, prediction, reference, context, coefficients):
        core = prediction.square().mean()
        return FamilyResult({}, core.expand(len(reference)), core, {}), {
            f"state.{b}": core for b in BLOCKS["state"]
        }

    def make(core_only=False):
        r = ScalableRuntime(
            artifacts,
            families,
            steps_per_epoch=1,
            expected_provenance=provenance,
            core_only=core_only,
        )
        r._state = fake_state
        return r

    r = make()
    r.record_occupied_time(1000.0)
    r.begin_step(0)
    first = r.batch
    r.finish_step(False)
    r.begin_step(0)
    assert r.batch == first
    for step in range(10):
        if step:
            r.begin_step(step)
        prediction, member = model(inputs), model(inputs * 0.8)
        context = {
            "conditional_draws": (member,),
            "sample_ids": ("train:1",),
            "query_indices": torch.tensor([[0, 1, 2, 3]]),
        }
        results = [
            r.score_family(name, family, prediction, reference, coordinates=None, context=context)
            for name, family in families.items()
        ]
        assert "state.group_projection" in results[0].component_results
        assert "scale.third_order" in results[1].component_results
        r.prepare_probe(model, prediction, reference, None, context)
        r.finish_step(True)
    assert r.calibration.coefficients is not None
    assert not r.sampler.cache["pair"] and not r.sampler.cache["self"] and r.policy_seconds == 0
    assert r.sampler.fixed_probabilities == (0.2, 0.3, 0.5)
    assert [p["epoch"] for p in r.calibration.records] == [1, 3, 6, 8, 10]
    restored = make()
    restored.load_state_dict(r.state_dict())
    assert restored.state_dict() == r.state_dict()
    core = make(core_only=True)
    assert core.bank is None and "state.group_projection" not in core.calibration.active
    with pytest.raises(ValueError, match="identity"):
        core.load_state_dict(r.state_dict())


@pytest.mark.parametrize("mode", ["deterministic", "conditional"])
def test_exhaustive_additive_runtime_preserves_group_streams_and_triple_bank(mode):
    pytest.importorskip("gudhi")
    from test_frozen_coherence_observer import make_observer

    from phycoflow_reconstruction.coherence.adaptive_fitting import VERSION
    from phycoflow_reconstruction.coherence.adaptive_fitting import _digest as bank_digest
    from phycoflow_reconstruction.training.internal_calibration import fit_common_prefit
    from phycoflow_reconstruction.training.scalable_fitting import _digest as artifact_digest

    mass = torch.linspace(1.0, 2.0, 16, dtype=torch.double)
    mass = mass / mass.sum()
    occupation = mass.expand(2, -1)
    observer, draws, families, artifacts = make_observer(
        mode, field_count=5, occupation_weights=occupation,
    )
    provenance = artifacts["provenance"]
    bank = {
        "version": VERSION,
        "split": "TRAIN",
        "field_order": provenance["field_order"],
        "source_identity": provenance["source_checkpoint_sha256"],
        "support_identity": provenance["support_sha256"],
        "population_ids": provenance["sample_ids"],
        "directions": [],
        "triples": [[0, [[0, 0], [0, 2], [0, 4]]]],
        "physical_masses": mass.tolist(),
        "region_masses": [mass.tolist()],
        "triple_scales": [[[1.0] * 5]],
        "target_weights": {"scale.third_order": [1.0]},
        "block_units": {"state.group_projection": 1.0, "scale.third_order": 1.0},
    }
    bank["sha256"] = bank_digest(bank)
    artifacts = {**artifacts, "adaptive_bank": bank}
    artifacts["sha256"] = artifact_digest({k: v for k, v in artifacts.items() if k != "sha256"})

    def make(additive_mode):
        return ScalableRuntime(
            artifacts, families, steps_per_epoch=12, expected_provenance=provenance,
            scoring_mode=mode, scale_additive_mode=additive_mode,
            condition_query_groups=8, allocation_mode="uniform",
        )

    sampled, exhaustive = make("sampled"), make("exhaustive")
    unit = torch.ones((), requires_grad=True)
    prefit = fit_common_prefit(
        sampled.calibration,
        [(provenance["sample_ids"], {key: unit for key, active in sampled.calibration.active.items() if active})],
        (unit,), binding={},
    )
    exhaustive.calibration.load_prefit(prefit)
    sampled.begin_step(0)
    exhaustive.begin_step(0)
    assert exhaustive.batch == sampled.batch
    endpoints = draws.clone().requires_grad_()
    context = {
        "generated_weights": occupation,
        "reference_weights": occupation,
        "conditional_draws": tuple(endpoints[1:]) if mode == "conditional" else (),
    }
    results = []
    rng = torch.random.get_rng_state()
    for runtime in (sampled, exhaustive):
        results.append({
            name: runtime.score_family(
                name, family, endpoints[0], observer.reference, coordinates=observer.coordinates,
                context=context,
            )
            for name, family in families.items()
        })
    assert torch.equal(rng, torch.random.get_rng_state())
    for name in ("global_distribution", "topology"):
        torch.testing.assert_close(results[0][name].per_sample_cost, results[1][name].per_sample_cost, atol=0, rtol=0)
    triple_key = "scale.third_order"
    torch.testing.assert_close(
        results[0]["multiscale_spectrum"].component_results[triple_key].per_sample_cost,
        results[1]["multiscale_spectrum"].component_results[triple_key].per_sample_cost,
        atol=0, rtol=0,
    )
    assert exhaustive.difficulties["topology"] == sampled.difficulties["topology"]
    for kind in ("self", "pair"):
        assert exhaustive.difficulties["multiscale_spectrum"][kind] == pytest.approx(
            sampled.difficulties["multiscale_spectrum"][kind], abs=1e-12, rel=1e-10,
        )
    sampled_row, full_row = sampled.finish_step(True), exhaustive.finish_step(True)
    assert full_row["exposure"] == sampled_row["exposure"]
    assert full_row["scale_exhaustive_self_condition_leaves"] == 10
    assert full_row["scale_exhaustive_pair_condition_leaves"] == 20
    assert "scale_exhaustive_self_condition_leaves" not in sampled_row
    sampled_state, full_state = sampled.state_dict(), exhaustive.state_dict()
    assert "scale_additive_mode" not in sampled_state
    assert full_state["scale_additive_mode"] == "exhaustive"
    for key in ("sampler", "group_samplers", "probe_sampler", "calibration"):
        assert full_state[key] == sampled_state[key]
    resumed = make("exhaustive")
    resumed.calibration.load_prefit(prefit)
    with pytest.raises(ValueError, match="identity"):
        resumed.load_state_dict(sampled_state)
    resumed.load_state_dict(full_state)
    resumed.begin_step(1)
    exhaustive.begin_step(1)
    assert resumed.batch == exhaustive.batch
