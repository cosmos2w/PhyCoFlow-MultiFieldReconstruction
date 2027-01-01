"""End-to-end small CPU profile with artifact reuse at a checkpoint boundary."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml
from helpers.coherence import _base_config, _post_config, _write_fixture

from phycoflow_reconstruction.cli import _load_case_config
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.config.spatial_support import prefit_frame_count
from phycoflow_reconstruction.training.base_training import run_base_training
from phycoflow_reconstruction.training.post_training import run_post_training
from phycoflow_reconstruction.training.run_store import file_sha256, load_project_checkpoint


def test_prefit_frame_budget():
    for profile in ("scalable_anchored_coherence", "regional_increment_sss", "structured_domain_sss"):
        config = load_config(f"configs/defaults/{profile}.yaml")
        assert config["coherence"]["source_calibration"]["auto_reuse_prefit"]
        settings = config["coherence"]["scalable_anchored_coherence"]
        assert prefit_frame_count(config, 13830) == 1383
        del settings["max_samples"]
        assert prefit_frame_count(config, 13830) == 1383
        settings["max_samples"] = 256
        assert prefit_frame_count(config, 13830) == 256
        assert prefit_frame_count(config, 101) == 11
        for value in (False, 0, -1, 1.5, "256"):
            settings["max_samples"] = value
            with pytest.raises(ValueError, match="max_samples"):
                prefit_frame_count(config, 100)


@pytest.mark.parametrize("profile", [
    "field_constrained_sss", "coverage_ffm", "voronoi_cnn", "latent_fm_global_stage1_field_constrained_sss",
])
def test_case_prefit_override_preserves_sampling_and_geometry(profile):
    path = Path("cases/turbulent_combustion/configs/posttrain") / f"{profile}.yaml"
    default = load_config(path)
    capped = load_config(path, ["coherence.scalable_anchored_coherence.max_samples=256"])
    assert prefit_frame_count(default, 13830) == 1383
    assert prefit_frame_count(capped, 13830) == 256
    capped["coherence"]["scalable_anchored_coherence"]["max_samples"] = None
    assert default == capped


def test_capped_prefit_discovery(tmp_path):
    pytest.importorskip("gudhi")
    path = tmp_path / "fixture.h5"
    _write_fixture(path, frames=12)
    case = tmp_path / "case"
    base = _base_config(path)
    base["dataset"]["coordinate_dim"] = 2
    source = run_base_training(base, case_dir=case)
    post = _post_config(path, source)
    post["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    post["coherence"]["families"] = {}
    post = deep_merge(post, load_config("configs/defaults/scalable_anchored_coherence.yaml"))
    settings = post["coherence"]["scalable_anchored_coherence"]
    post["coherence"]["families"]["multiscale_spectrum"]["bands"]["count"] = 1
    post["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    post["optimization"].update(batch_size=1, sampling="full_pass", steps_per_epoch=12)
    post["evaluation"].update(external_assessment=True, preview={"enabled": False})
    post["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    post["checkpointing"] = {"selection_metric": "reconstruction_mse"}
    post["runtime"]["progress"] = False

    def prepare(name):
        post["output"]["experiment_name"] = name
        directory = run_post_training(post, case_dir=case, prepare_only=True) / "artifacts"
        receipt = json.loads((directory / "scalable_fit_cost.json").read_text())
        report = json.loads((directory / "fidelity_budget_reference.json").read_text())
        assert report["risk_reference_panel"]["sample_count"] == 2
        return directory / "scalable_coherence.pt", receipt

    _, default = prepare("default_panel")
    assert default["sample_count"] == 2
    settings["max_samples"] = 1
    original, capped = prepare("small_panel")
    assert capped["sample_count"] == 1 and capped["source_forward_count"] > 0
    post["optimization"].update(batch_size=2, steps_per_epoch=6)
    post["coherence"]["compute_budget"]["batch_size"] = 2
    _, hit = prepare("changed_optimizer_batch")
    assert hit["source_forward_count"] == 0
    assert hit["loaded_from"] == {"path": str(original), "sha256": file_sha256(original)}
    settings["reference_seed"] = 123
    _, changed = prepare("changed_reference_seed")
    assert changed["source_forward_count"] > 0
    post["coherence"]["source_calibration"]["auto_reuse_prefit"] = False
    _, disabled = prepare("force_fresh")
    assert disabled["source_forward_count"] > 0


def test_native_edm_scalable_preparation_uses_selected_descriptor_support(tmp_path):
    """Production TRAIN fitting accepts Q<N while EDM itself keeps all native sites."""
    pytest.importorskip("gudhi")
    path = tmp_path / "fixture.h5"
    _write_fixture(path)
    base = _base_config(path)
    base["dataset"].update(coordinate_dim=2)
    base["model"] = {
        "name": "diffusion_pde", "formulation": "edm", "base_channels": 8,
        "channel_multipliers": [1, 2], "num_res_blocks": 1, "time_embed_dim": 16,
        "attention_levels": [], "dropout": 0., "model_ema_enabled": False,
    }
    base["evaluation"]["generation_steps"] = 2
    source = run_base_training(base, case_dir=tmp_path / "case")
    post = _post_config(path, source)
    post["model"] = base["model"]
    post["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    post["optimization"].update(epochs=10, steps_per_epoch=1, sampling="full_pass", batch_size=1)
    post["coherence"]["families"] = {}
    post = deep_merge(post, load_config(Path("configs/defaults/field_constrained_sss.yaml")))
    post["coherence"]["compute_budget"].update(point_count=8, batch_size=1)
    post["coherence"]["scalable_anchored_coherence"].update(source_members=2, save_source_panel=True)
    post["coherence"]["families"]["multiscale_spectrum"]["bands"]["count"] = 1
    post["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    post["coherence"]["families"]["topology"]["persistence"]["projections"] = 4
    post["rollout"] = {"steps": 2, "solver": "heun"}
    post["observation_consistency"] = {"mode": "native", "final_clamp": True}
    post["evaluation"].update(query_points=None, generation_steps=2, batch_size=1,
                              external_assessment=True, preview={"enabled": False})
    post["runtime"].update(progress=False, strict_algorithms=True)
    post["checkpointing"] = {"every_epochs": 10, "selection_metric": "reconstruction_mse"}
    child = run_post_training(post, case_dir=tmp_path / "case", prepare_only=True)
    artifact = torch.load(child / "artifacts/multiscale_spectrum_family.pt", weights_only=True)
    assert artifact["calibration"]["query_points"] == 8
    panel = torch.load(child / "artifacts/source_panel.pt", weights_only=True)
    assert panel["members"].shape == (1, 2, 8, 2)
    assert json.loads((child / "status.json").read_text())["status"] == "prepared"
    # An independent child consumes this exact J2 SOURCE core and risk/C0,
    # without another native SOURCE fit or an unrelated artifact capsule.
    reused = deepcopy(post)
    core_path = child / "artifacts/scalable_coherence.pt"
    panel_path = child / "artifacts/source_panel.pt"
    reused["coherence"]["scalable_anchored_coherence"]["common_core"] = {
        "path": str(core_path), "sha256": file_sha256(core_path),
        "source_panel_path": str(panel_path), "source_panel_sha256": file_sha256(panel_path),
    }
    reused["coherence"]["frozen_family_artifacts"] = {
        name: {"path": str(child / f"artifacts/{name}_family.pt"),
               "sha256": file_sha256(child / f"artifacts/{name}_family.pt")}
        for name in reused["coherence"]["families"]
    }
    risk_path = child / "artifacts/fidelity_budget_reference.json"
    reused["optimization"]["multitask"]["fidelity_budget"]["reference_artifact"] = {
        "path": str(risk_path), "sha256": file_sha256(risk_path),
    }
    reused["output"]["experiment_name"] = "native_edm_own_source_core_reuse"
    trained = run_post_training(reused, case_dir=tmp_path / "case", max_steps=1)
    assert load_project_checkpoint(trained / "checkpoints/last.pt")["global_step"] == 1
    receipt = json.loads((trained / "artifacts/common_core_receipt.json").read_text())
    assert receipt["parent_artifact_sha256"] == file_sha256(core_path)


def test_source_calibration_reuses_legacy_measurements_independently(tmp_path):
    pytest.importorskip("gudhi")
    path = tmp_path / "fixture.h5"
    _write_fixture(path)
    base = _base_config(path)
    base["dataset"]["coordinate_dim"] = 2
    case_dir = tmp_path / "case"
    source = run_base_training(base, case_dir=case_dir)
    legacy = _post_config(path, source)
    legacy["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    legacy["coherence"]["families"] = {}
    legacy = deep_merge(legacy, load_config("configs/defaults/scalable_anchored_coherence.yaml"))
    legacy["coherence"].pop("source_calibration")
    legacy["coherence"]["scalable_anchored_coherence"]["reference_seed"] = 9
    legacy["coherence"]["families"]["multiscale_spectrum"]["bands"]["count"] = 1
    legacy["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    legacy["optimization"].update(batch_size=1, sampling="full_pass", steps_per_epoch=2)
    legacy["evaluation"].update(external_assessment=True, preview={"enabled": False})
    legacy["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    legacy["checkpointing"] = {"selection_metric": "reconstruction_mse"}
    legacy["runtime"]["progress"] = False
    archived = run_post_training(legacy, case_dir=case_dir, max_steps=1) / "artifacts"
    old_report = json.loads((archived / "fidelity_budget_reference.json").read_text())

    def declaration(name):
        artifact = archived / name
        return {"path": str(artifact), "sha256": file_sha256(artifact)}

    fresh = deepcopy(legacy)
    fresh["coherence"]["compute_budget"]["batch_size"] = 2
    fresh["coherence"]["source_calibration"] = {
        "batch_size": 1,
        "prefit_artifact": declaration("scalable_coherence.pt"),
        "fidelity_artifact": declaration("fidelity_budget_reference.json"),
    }
    fresh["optimization"].update(batch_size=2, sampling="random_epoch_subset", train_fraction=1.0, steps_per_epoch=1)
    fresh["runtime"]["seed"] = 19

    def prepare(config, name):
        config["output"]["experiment_name"] = name
        artifacts = run_post_training(config, case_dir=case_dir, prepare_only=True) / "artifacts"
        return (
            json.loads((artifacts / "scalable_fit_cost.json").read_text()),
            json.loads((artifacts / "fidelity_budget_reference.json").read_text()),
        )

    prefit, report = prepare(fresh, "reuse_all_source_calibration")
    assert prefit["source_forward_count"] == 0
    assert set(report["reused_components"]) == {"risk", "c0"}
    assert report["reference"] == old_report["reference"]
    assert report["binding"]["compute_budget"]["batch_size"] == 1

    risk_changed = deepcopy(fresh)
    budget = risk_changed["optimization"]["multitask"]["fidelity_budget"]
    budget.update(reference_law="training_selected_complement_v1", rotating_complement={"points": 4, "seed": 25})
    prefit, report = prepare(risk_changed, "reuse_prefit_and_c0")
    assert prefit["source_forward_count"] == 0
    assert set(report["reused_components"]) == {"c0"}
    assert report["reference"]["c0"] == old_report["reference"]["c0"]
    assert report["risk_reference_panel"]["support"] == "selected_plus_rotating_complement"

    prefit_changed = deepcopy(fresh)
    prefit_changed["coherence"]["scalable_anchored_coherence"]["field_floor"] = 10.0
    prefit, report = prepare(prefit_changed, "reuse_risk_only")
    assert prefit["source_forward_count"] > 0
    assert set(report["reused_components"]) == {"risk"}
    assert report["reference"]["reference_risks"] == old_report["reference"]["reference_risks"]


@pytest.mark.parametrize(
    "deterministic,partial_scope,paired",
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True), (False, False, True)],
    ids=["conditional", "deterministic", "deterministic_named_modules", "paired_default", "paired_conditional"],
)
def test_tiny_scalable_profile_prefit_train_and_resume(tmp_path, deterministic, partial_scope, paired):
    pytest.importorskip("gudhi")
    path = tmp_path / "fixture.h5"
    _write_fixture(path)
    base = _base_config(path)
    if deterministic:
        base["model"] = {"name": "coordinate_mlp", "hidden_dim": 8, "fourier_bands": 2}
    # An existing SOURCE checkpoint need not contain physical-measure metadata.
    base["dataset"].update(coordinate_dim=2)
    source = run_base_training(base, case_dir=tmp_path / "case")
    post = _post_config(path, source)
    post["model"] = base["model"]
    post["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    post["optimization"].update(epochs=12, steps_per_epoch=1, sampling="full_pass")
    post["coherence"]["families"] = {}
    profile = "field_constrained_sss" if paired else "scalable_anchored_coherence"
    post = deep_merge(post, load_config(Path(f"configs/defaults/{profile}.yaml")))
    if partial_scope:
        post["trainable"] = {"scope": "named_modules", "modules": ["network.0"]}
        post["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"] = "factored"
    post["coherence"]["compute_budget"].update(point_count=16, batch_size=1)
    post["coherence"]["families"]["multiscale_spectrum"]["bands"]["count"] = 1
    post["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    post["coherence"]["families"]["topology"]["persistence"]["projections"] = 4
    post["evaluation"].update(query_points=16, batch_size=1, preview={"enabled": False})
    post["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    post["checkpointing"] = {"every_epochs": 1, "save_epoch_zero": True, "selection_metric": "reconstruction_mse"}
    if paired:
        post["checkpointing"]["epochs"] = [9, 12]
    post["runtime"]["progress"] = False
    post_path = tmp_path / "posttrain.yaml"
    post_path.write_text(yaml.safe_dump(post))
    post = _load_case_config(post_path, tmp_path / "case", "fixture", [])
    assert post["dataset"]["physical_measure"] == "native_rectilinear_area"
    assert post["source"]["config_origins"]["dataset.physical_measure"] == "child_config"
    initial_limit = {"stop_at_epoch": 9} if paired else {"max_steps": 9}
    child = run_post_training(post, case_dir=tmp_path / "case", **initial_limit)
    initial = load_project_checkpoint(child / "checkpoints/epoch_000.pt")
    assert initial["global_step"] == 0
    assert initial["optimizer"]["state"] == {}
    assert initial["scalable_runtime"]["calibration"]["coefficients"] is None
    first = load_project_checkpoint(child / "checkpoints/last.pt")
    assert first["global_step"] == 9
    if partial_scope:
        selected = set(json.loads((child / "artifacts/trainable_parameters.json").read_text())["names"])
        assert selected == {"network.0.weight", "network.0.bias"}
        assert len(first["optimizer"]["param_groups"][0]["params"]) == len(selected)
        changed = {name for name, tensor in first["model"].items()
                   if not torch.equal(tensor, initial["model"][name])}
        assert changed == selected
    assert first["scalable_runtime"]["calibration"]["coefficients"] is None
    artifact = child / "artifacts/scalable_coherence.pt"
    assert artifact.is_file()
    original = artifact.read_bytes()
    run_post_training(post, case_dir=tmp_path / "case", resume=child, max_steps=3)
    second = load_project_checkpoint(child / "checkpoints/last.pt")
    assert second["global_step"] == 12
    assert second["scalable_runtime"]["calibration"]["coefficients"] is not None
    assert artifact.read_bytes() == original
    after = json.loads((child / "evaluation/after.json").read_text())
    assert after["physical_member_mse_model_units"]
    assert after["validation_physical_member_source_ratios"]
    assert any(not torch.equal(first["model"][k], v) for k, v in second["model"].items())

    other = run_post_training(post, case_dir=tmp_path / "case", max_steps=12)
    uninterrupted = load_project_checkpoint(other / "checkpoints/last.pt")

    def equal(a, b):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                equal(x, y)
        else:
            assert a == b

    for key in ("model", "optimizer", "rng_state", "external_policy"):
        equal(second[key], uninterrupted[key])
    measured_timers = {"sampler_seconds", "policy_seconds", "occupied_seconds"}
    for state in (second["scalable_runtime"], uninterrupted["scalable_runtime"]):
        for timer in measured_timers:
            assert 0 <= state[timer] < float("inf")
        assert state["sampler_completed_updates"] == 12
        assert state["sampler_timer_complete"] is True
    equal({key: value for key, value in second["scalable_runtime"].items() if key not in measured_timers},
          {key: value for key, value in uninterrupted["scalable_runtime"].items() if key not in measured_timers})
    resumed_coupling = [json.loads(line) for line in (child / "metrics/training_coupling.jsonl").read_text().splitlines()]
    whole_coupling = [json.loads(line) for line in (other / "metrics/training_coupling.jsonl").read_text().splitlines()]
    assert resumed_coupling == whole_coupling
    if paired:
        from phycoflow_reconstruction.evaluation.post_training_diagnostics import (
            diagnose_post_training,
        )

        receipt = json.loads((child / "artifacts/source_self_check.json").read_text())
        assert receipt["passed"] and not receipt["test_accessed"]
        assert all(not row["fields_with_positive_paired_drift"] for row in receipt["batches"])
        if not deterministic:
            assert receipt["members"] >= 2
            assert all(len(trace) == int(post["rollout"]["steps"]) + 1
                       for row in receipt["batches"] for trace in row["rollout_steps_by_member"])
        actions = (child / "logs/epoch_calibrated_pi_updates.jsonl").read_text()
        assert actions == (other / "logs/epoch_calibrated_pi_updates.jsonl").read_text()
        first_action = json.loads(actions.splitlines()[0])
        # CPU inference and autograd can select different convolution kernels.
        assert max(abs(value) for value in first_action["field_paired_risk_drift"].values()) < 1e-6
        assert max(first_action["multipliers_after"]) < 1e-6
        assert first_action["constraint_gradient_norm"] == 0.0

        # Score a later checkpoint while reusing the cached SOURCE generated
        # during the earlier diagnosis. Both reports must share the exact panel.
        first_report = diagnose_post_training(child, case_name="fixture", checkpoints=["epoch_009"])
        cache, = (child / "evaluation/post_training_diagnostics").glob("endpoints-SOURCE-*.pt")
        cache_time = cache.stat().st_mtime_ns
        diagnose_post_training(child, case_name="fixture", checkpoints=["last"], phase="generate")
        assert cache.stat().st_mtime_ns == cache_time
        report = diagnose_post_training(child, case_name="fixture", checkpoints=["epoch_009", "last"], phase="score")
        first_diagnostic = json.loads(first_report.read_text())
        diagnostic = json.loads(report.read_text())
        assert diagnostic["panels"] == first_diagnostic["panels"]
        assert not diagnostic["test_accessed"]
        assert set(diagnostic["panels"]) == {"train", "validation"}
        assert set(diagnostic["endpoints"]["last"]["change_vs_source_percent"]["validation_coherence"]) == {"state", "scale", "shape"}
        assert diagnostic["endpoints"]["last"]["adamw"]["updates"] == 12
        assert [(row["from"], row["to"]) for row in diagnostic["checkpoint_trajectory"]] == [("epoch_009", "last")]
