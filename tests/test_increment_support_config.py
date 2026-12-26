"""Explicit increment support budgets and compatibility with historical bindings."""

from copy import deepcopy

import pytest

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.spatial_support import fidelity_point_count, prefit_point_count
from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.training.source_calibration import fidelity_components


CONFIG = "cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml"


def test_combustion_resolves_three_distinct_support_roles():
    config = load_config(CONFIG, ["source_run=fixture_source"])
    validate_config(config)
    coherence = config["coherence"]
    settings = coherence["scalable_anchored_coherence"]
    budget = config["optimization"]["multitask"]["fidelity_budget"]
    assert "point_count" not in coherence["compute_budget"]
    assert settings["spatial_fraction"] == 1.0 and "increment_position" not in settings
    assert config["evaluation"]["query_points"] is None
    assert prefit_point_count(config) == fidelity_point_count(config) == 4096
    assert budget["rotating_complement"]["points"] == 512

    settings["spatial_fraction"] = 0.25
    coherence["prefit"]["point_count"] = 1234
    budget["selected_point_count"] = 2048
    validate_config(config)
    assert prefit_point_count(config) == 1234 and fidelity_point_count(config) == 2048
    assert budget["rotating_complement"]["points"] == 512


@pytest.mark.parametrize("missing", ["prefit", "selected_point_count"])
def test_missing_explicit_support_is_rejected(missing):
    config = load_config(CONFIG, ["source_run=fixture_source"])
    section = config["coherence"] if missing == "prefit" else config["optimization"]["multitask"]["fidelity_budget"]
    section.pop(missing)
    with pytest.raises(ValueError, match=r"point_count must be an explicit integer"):
        validate_config(config)


def test_combined_legacy_and_explicit_support_is_rejected():
    config = load_config(CONFIG, ["source_run=fixture_source", "coherence.compute_budget.point_count=512"])
    with pytest.raises(ValueError, match="explicit support replaces"):
        validate_config(config)


def test_role_specific_bindings_preserve_legacy_identity_and_isolate_counts():
    legacy = load_config(CONFIG)
    legacy["coherence"].pop("prefit")
    legacy["coherence"]["compute_budget"]["point_count"] = 4096
    legacy["optimization"]["multitask"]["fidelity_budget"].pop("selected_point_count")
    assert prefit_point_count(legacy) == fidelity_point_count(legacy) == 4096
    config = load_config(CONFIG)
    binding = dict.fromkeys(
        ("source_checkpoint_sha256", "weight_view", "materialized_view_sha256",
         "dataset_fingerprint", "normalizer_sha256", "field_order", "rollout",
         "observation_consistency", "core_artifact_sha256", "core_family_config", "family_scales"),
        "fixture",
    )
    binding.update(compute_budget={"point_count": 4096, "batch_size": 1}, observations={})
    expected = fidelity_components(legacy, binding, members=1, train_split={})
    assert fidelity_components(config, binding, members=1, train_split={}) == expected

    new_binding = deepcopy(binding)
    new_binding["compute_budget"]["point_count"] = 2048
    config["optimization"]["multitask"]["fidelity_budget"]["selected_point_count"] = 2048
    changed_risk = fidelity_components(config, new_binding, members=1, train_split={})
    assert changed_risk["risk"] != expected["risk"] and changed_risk["c0"] == expected["c0"]
    config["coherence"]["prefit"]["point_count"] = 1024
    changed_prefit = fidelity_components(config, new_binding, members=1, train_split={})
    assert changed_prefit["risk"] == changed_risk["risk"] and changed_prefit["c0"] != changed_risk["c0"]


def test_explicit_random_fidelity_has_a_distinct_source_binding(monkeypatch):
    from types import SimpleNamespace

    from phycoflow_reconstruction.training import post_training as trainer

    monkeypatch.setattr(trainer, "dataset_fingerprint", lambda _: "fixture")
    dataset = SimpleNamespace(
        path="fixture", field_names=("T",), normalizer=SimpleNamespace(digest=lambda: "fixture")
    )
    runtime = SimpleNamespace(artifacts={
        "provenance": {"support_sha256": "fixture", "sample_ids": ["one"]},
        "state_bank": {}, "shape_artifact": {"provenance": {}}, "priorities": {}, "units": {},
        "active": {},
    })
    config = load_config(CONFIG, ["coherence.compute_budget.query_policy=random_per_sample"])
    legacy = deepcopy(config)
    legacy["coherence"].pop("prefit")
    legacy["coherence"]["compute_budget"]["point_count"] = 4096
    legacy["optimization"]["multitask"]["fidelity_budget"].pop("selected_point_count")
    new, old = [
        trainer._fidelity_reference_binding(item, dataset, {"checkpoint": "source"}, {}, runtime, {})
        for item in (config, legacy)
    ]
    assert new["compute_budget"]["selected_query_stream"] == "independent_of_member_rollout_v1"
    assert "selected_query_stream" not in old["compute_budget"]
    assert new["sha256"] != old["sha256"]
