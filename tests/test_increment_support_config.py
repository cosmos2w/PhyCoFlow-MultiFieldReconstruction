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
    assert settings["spatial_fraction"] == 1.0 and settings["increment_position"] == {"bins": [16, 4], "locality": 1.0}
    assert config["evaluation"]["query_points"] is None
    assert prefit_point_count(config) == fidelity_point_count(config) == 40300
    assert "rotating_complement" not in budget
    assert "reference_law" not in budget
    assert config["optimization"]["train_fraction"] == 0.1
    config["dataset"]["grid_shape"] = [128, 128]
    assert prefit_point_count(config) == fidelity_point_count(config) == 16384
    validate_config(config)
    budget.update(reference_law="training_selected_complement_v1",
                  rotating_complement={"points": 512, "seed": 23})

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
    config = load_config(CONFIG, ["coherence.prefit.point_count=4096",
                                  "optimization.multitask.fidelity_budget.selected_point_count=4096"])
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


@pytest.mark.parametrize("path", ["coherence.prefit.point_count", "optimization.multitask.fidelity_budget.selected_point_count"])
def test_explicit_counts_cannot_silently_clip_to_native_capacity(path):
    config = load_config(CONFIG, ["source_run=fixture_source", path + "=40301"])
    with pytest.raises(ValueError, match="native points"):
        validate_config(config)


def test_disabled_child_augmentation_preserves_source_columns(tmp_path):
    import yaml

    from phycoflow_reconstruction.cli import _load_case_config

    source = tmp_path / "source"
    source.mkdir()
    config = load_config(CONFIG, ["source_run=source"])
    parent = {name: config[name] for name in ("case", "dataset", "model", "observations")}
    parent["dataset"].update(coordinate_dim=3, augmentation={"kind": "periodic_translate_rot90"})
    (source / "resolved_config.yaml").write_text(yaml.safe_dump(parent))
    child = _load_case_config(CONFIG, tmp_path, config["case"],
                              ["source_run=source", "dataset.augmentation=null"], validate_stage=False)
    assert child["dataset"]["coordinate_dim"] == 3
    assert child["dataset"]["augmentation"] is None
    assert child["source"]["config_origins"]["dataset.augmentation"] == "child_config"
    assert load_config(source / "resolved_config.yaml")["dataset"]["augmentation"]


def test_volume_cannot_be_silently_flattened():
    from types import SimpleNamespace

    import torch

    from phycoflow_reconstruction.training.spatial_observation import spatial_coordinates

    volume = [SimpleNamespace(coordinates_raw=torch.cartesian_prod(*[torch.arange(3)] * 3))]
    with pytest.raises(ValueError, match="constant third"):
        spatial_coordinates(volume, {"dataset": {"physical_measure": {"provider": "uniform_periodic_grid"}}})


def test_native_prefit_binds_verified_grid_and_cannot_load_old_families():
    from phycoflow_reconstruction.config.spatial_support import validate_native_capacity

    cfg = load_config(CONFIG, ["source_run=fixture_source"])
    with pytest.raises(ValueError, match="native site count"):
        validate_native_capacity(cfg, 40301)
    cfg["coherence"]["frozen_family_artifacts"] = {"topology": {}}
    with pytest.raises(ValueError, match="native prefit"):
        validate_config(cfg)


def test_global_and_regional_profiles_share_native_support():
    for name in ("full_domain_sss", "regional_increment_sss"):
        cfg = load_config(f"configs/defaults/{name}.yaml")
        cfg["dataset"] = {"grid_shape": [32, 64]}
        assert prefit_point_count(cfg) == fidelity_point_count(cfg) == 2048
        scalable = cfg["coherence"]["scalable_anchored_coherence"]
        assert scalable["spatial_fraction"] == 1.0
        assert ("increment_position" in scalable) == (name == "regional_increment_sss")


def test_paired_native_is_a_model_reset_overlay_without_a_training_stage():
    overlay = load_config("cases/turbulent_combustion/configs/posttrain/_common/paired_native.yaml")
    assert "stage" not in overlay
    assert overlay["model"] is None


@pytest.mark.parametrize(
    ("profile", "model", "steps", "members"),
    [("coverage_ffm", "gl_rbf_cq", 4, 4), ("voronoi_cnn", "voronoi_cnn", 1, 1)],
)
def test_paired_acceleration_profiles(profile, model, steps, members):
    config = load_config(
        f"cases/turbulent_combustion/configs/posttrain/{profile}.yaml",
        ["source_run=fixture_source"],
    )
    validate_config(config)
    assert config["stage"] == "post_training"
    assert config["model"]["name"] == model
    if model == "voronoi_cnn":
        assert config["model"] == {"name": "voronoi_cnn"}
    assert prefit_point_count(config) == fidelity_point_count(config) == 40300
    assert config["rollout"]["steps"] == config["evaluation"]["generation_steps"] == steps
    assert config["coherence"]["scalable_anchored_coherence"]["source_members"] == members
    assert config["coherence"]["compute_budget"]["batch_size"] == config["optimization"]["batch_size"]
    execution = config["optimization"]["rollout_execution"]
    assert execution["acceleration"] == "auto"
    for mode in ("reference", "accelerated"):
        execution["acceleration"] = mode
        validate_config(config)
    execution["acceleration"] = "unknown"
    with pytest.raises(ValueError, match="rollout_execution.acceleration"):
        validate_config(config)
