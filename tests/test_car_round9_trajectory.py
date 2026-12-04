"""CPU-only integration of trajectory cadence, safety limits and recovery."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from phycoflow_reconstruction.training import run_store
from scripts.posttraining import run_car_round9 as driver


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_campaign(tmp_path, monkeypatch, arm="ProgressiveBudget_BaseShape", *, final_age=500, initial_age=0):
    import yaml

    campaign = tmp_path / "round_9"
    campaign.mkdir()
    alias = tmp_path / "cases/turbulent_combustion/runs/coherence_adaptive_repair/round_9"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(campaign)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setenv("CAR_REPO_ROOT", str(tmp_path))
    config = campaign / "configs" / f"{arm}.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump({"output": {"experiment_name": f"coherence_adaptive_repair/round_9/runs/formal/{arm}"}}))
    matrix = {"schema": "car_round9_run_matrix_v1", "arms": {arm: {"initial_age": initial_age, "final_age": final_age, "config": driver.ref(config)}},
              "steps_per_epoch": 12, "checkpoint_ages": [100, 200, 300, 400, 500], "test_locked": True}
    name = "run_matrix_second_seed.json" if arm.startswith("SecondSeed_") else "run_matrix.json"
    write(campaign / "configs" / name, matrix)
    baseline = campaign / "assessment/source_train64.json"
    write(baseline, {"status": "completed", "test_locked": True, "members": 2,
                     "binding": {"source": "frozen"}, "SOURCE": {"risk": [1.0]}})
    monkeypatch.setenv("CAR_ROUND9_LEASE_TOKEN", "test-lease")
    monkeypatch.setenv("CAR_ROUND9_LEASE_DEADLINE", str(time.time() + 600))
    monkeypatch.setenv("CAR_ROUND9_LEASE_STOP_AT", str(time.time() + 500))
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "500")
    monkeypatch.setattr(run_store, "load_project_checkpoint", lambda path: json.loads(Path(path).read_text()))
    return campaign, baseline


def args(campaign, baseline, *, arm="ProgressiveBudget_BaseShape", stop=100, name="Initial",
         resume=None, previous=None, review=None):
    return argparse.Namespace(campaign=campaign, source_baseline=baseline, arm=arm, stop_epoch=stop,
                              name=name, resume=resume, continue_from=previous, review_decision=review,
                              device="cuda:0")


class Workers:
    def __init__(self, campaign, *, fail=None, ratios=None):
        self.campaign, self.fail, self.ratios = campaign, fail, ratios or {}
        self.calls = []

    def __call__(self, command, *, stdout, stderr, env, pass_fds):
        del stdout, stderr
        assert int(env["CAR_ROUND9_ARM_LOCK_FD"]) in pass_fds
        script = Path(command[1]).name
        action = command[2] if script in {"run_car_round9.py", "assess_car_round9.py"} else "probe"
        self.calls.append((script, action, list(command), env.get("CUDA_VISIBLE_DEVICES")))
        def option(name):
            return command[command.index(name) + 1]
        result = 0
        if action == "train":
            import yaml
            age = int(option("--stop-epoch"))
            arm = option("--arm")
            matrix_path = (Path(option("--matrix")) if "--matrix" in command
                           else driver.matrix_path_for_arm(self.campaign, arm))
            matrix = json.loads(matrix_path.read_text())
            config = yaml.safe_load(driver.checked(matrix["arms"][arm]["config"]).read_text())
            run = (Path(option("--resume")) if "--resume" in command
                   else driver.configured_arm_output(self.campaign, arm, config) / "run")
            start_step = json.loads((run / "checkpoints/last.pt").read_text())["global_step"] if "--resume" in command else 0
            checkpoint = {"global_step": age * 12}
            write(run / "checkpoints/last.pt", checkpoint)
            write(run / f"checkpoints/epoch_{age:03d}.pt", {**checkpoint, "archive": "trainer"})
            frozen = driver.preserve_checkpoint(run / "checkpoints/last.pt",
                                                 run / f"checkpoints/round9_epoch_{age:03d}_rolling.pt")
            write(Path(option("--result")), {"schema": "car_round9_training_result_v1", "arm": arm,
                "run_dir": str(run), "target_reached": True, "start_step": start_step,
                "global_step": age * 12, "checkpoint": driver.ref(frozen), "test_locked": True,
                "lease_token": env["CAR_ROUND9_LEASE_TOKEN"]})
        elif action == "probe":
            output = Path(option("--output"))
            checkpoint = json.loads(Path(option("--checkpoint")).read_text())
            age = checkpoint["global_step"] // 12
            write(output / "result.json", {"status": "completed", "test_locked": True,
                  "comparison": {"child_over_source": self.ratios.get(age, [1.0] * 5)}})
        elif action in {"prepare", "reuse-control"}:
            attempt = Path(option("--attempt"))
            write(attempt / ("plan.json" if action == "prepare" else "reused_control.json"), {"status": "completed"})
        elif action == "generate":
            attempt = Path(option("--attempt"))
            if self.fail == "generate":
                write(attempt / "generation_result.json", {"status": "failed", "banks": {"native": "saved"}})
                self.fail = None
                result = 1
            else:
                write(attempt / "generation_result.json", {"status": "completed"})
        elif action == "recover-generation":
            attempt = Path(option("--recovery-attempt"))
            write(attempt / "plan.json", {"status": "completed"})
            write(attempt / "generation_result.json", {"status": "completed", "reused_supports": ["native"]})
        elif action == "score":
            write(Path(option("--attempt")) / "round9_assessment.json", {"status": "completed"})
        elif action == "tasks":
            write(Path(option("--attempt")) / "round9_tasks.json", {"status": "completed"})
        else:
            raise AssertionError(action)
        return types_process(result)


class types_process:
    def __init__(self, result):
        self.result = result
    def wait(self):
        return self.result
    def poll(self):
        return self.result


def receipt(campaign, arm, name):
    return campaign / f"operations/trajectories/{arm}/{name}/receipt.json"


def test_cadence_and_partial_bank_recovery_without_retraining(tmp_path, monkeypatch):
    from scripts.posttraining.lease_car_round9 import exposure_closeout

    campaign, baseline = fixture_campaign(tmp_path, monkeypatch)
    worker = Workers(campaign, fail="generate")
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    with pytest.raises(subprocess.CalledProcessError):
        driver.trajectory(args(campaign, baseline))
    old = receipt(campaign, "ProgressiveBudget_BaseShape", "Initial")
    previous = json.loads(old.read_text())
    assert previous["status"] == "failed_or_paused"
    assert set(previous["milestones"]) == {"25", "50", "75", "100"}
    assert previous["milestones"]["100"]["probe"]
    assert not previous["milestones"]["100"].get("generation")
    first_charge = exposure_closeout(campaign, old, token="test-lease", reservation=100)
    assert first_charge["exposure_accounting"] == "validated saved-step actual"
    assert first_charge["charged_epoch_exposures"] == 100
    calls_before = len(worker.calls)
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "0")
    driver.trajectory(args(campaign, baseline, name="RecoverAssessment", previous=old))
    recovered = json.loads(receipt(campaign, "ProgressiveBudget_BaseShape", "RecoverAssessment").read_text())
    assert recovered["status"] == "completed"
    assert [call[1] for call in worker.calls[calls_before:]] == ["recover-generation", "score"]
    recovery_charge = exposure_closeout(campaign, receipt(campaign, "ProgressiveBudget_BaseShape", "RecoverAssessment"),
                                        token="test-lease", reservation=0)
    assert recovery_charge["exposure_accounting"] == "validated saved-step actual"
    assert recovery_charge["charged_epoch_exposures"] == 0
    recovery = json.loads(Path(recovered["milestones"]["100"]["generation"]["path"]).read_text())
    assert recovery["reused_supports"] == ["native"]
    assert all(call[3] == "" for call in worker.calls if call[1] in {"prepare", "score"})


def test_emergency_comparison_survives_lease_continuation(tmp_path, monkeypatch):
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch)
    worker = Workers(campaign, ratios={25: [1.30] * 5, 50: [1.35] * 5})
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    driver.trajectory(args(campaign, baseline, stop=25))
    first = receipt(campaign, "ProgressiveBudget_BaseShape", "Initial")
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "25")
    with pytest.raises(RuntimeError, match="two scheduled"):
        driver.trajectory(args(campaign, baseline, stop=50, name="SecondLease", previous=first))
    second = receipt(campaign, "ProgressiveBudget_BaseShape", "SecondLease")
    assert json.loads(second.read_text())["milestones"]["50"]["emergency_review_required"]
    with pytest.raises(ValueError, match="field-deterioration review"):
        driver.trajectory(args(campaign, baseline, stop=50, name="MissingReview", previous=second))
    decision = campaign / "operations/field_review.json"
    write(decision, {"continue": True, "reason": "paired review", "test_locked": True})
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "0")
    driver.trajectory(args(campaign, baseline, stop=50, name="Reviewed", previous=second, review=decision))
    reviewed = json.loads(receipt(campaign, "ProgressiveBudget_BaseShape", "Reviewed").read_text())
    assert reviewed["milestones"]["50"]["field_review"] == driver.ref(decision)


def test_saved_checkpoint_and_resource_guards(tmp_path, monkeypatch):
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch)
    worker = Workers(campaign)
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "24")
    with pytest.raises(ValueError, match="reserved"):
        driver.trajectory(args(campaign, baseline, stop=25))
    with pytest.raises(ValueError, match="maximum"):
        driver.trajectory(args(campaign, baseline, stop=5000))
    assert not worker.calls
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "25")
    driver.trajectory(args(campaign, baseline, stop=25))
    first = receipt(campaign, "ProgressiveBudget_BaseShape", "Initial")
    previous = json.loads(first.read_text())
    write(Path(previous["run_dir"]) / "checkpoints/last.pt", {"global_step": 301})
    with pytest.raises(ValueError, match="immutable input changed"):
        driver.trajectory(args(campaign, baseline, stop=50, name="Changed", previous=first))


def test_static_control_reuses_its_historical_validation(tmp_path, monkeypatch):
    arm = "StaticBudget_BaseShape"
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch, arm, initial_age=100)
    run = campaign / f"runs/formal/{arm}/Round8_Epoch100_Continuation"
    write(run / "checkpoints/last.pt", {"global_step": 1200})
    driver.preserve_checkpoint(run / "checkpoints/last.pt", run / "checkpoints/round9_epoch_100_rolling.pt")
    worker = Workers(campaign)
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "50")
    driver.trajectory(args(campaign, baseline, arm=arm, resume=run, stop=150))
    assert [item[1] for item in worker.calls] == ["probe", "reuse-control", "train", "probe"]
    saved = json.loads(receipt(campaign, arm, "Initial").read_text())
    assert saved["milestones"]["100"]["historical_prefix"] is True
    assert saved["completed_age"] == 150


def matched_historical_baseline(campaign, baseline, run, checkpoint):
    import yaml

    from phycoflow_reconstruction.training.coherence_sampling import _conditional_draw_seed

    sample_ids = list(range(64))
    field_order = [f"field{index}" for index in range(5)]
    manifest = campaign / "sources/draw_manifest.jsonl"
    original = {"count": 64, "sample_ids": sample_ids, "rollout_seed": 13,
                "selected_sha256": "selected", "first_member_generator_state_sha256": "first_state"}
    write(manifest, original)
    frozen = campaign / "sources/reference.json"
    law = {"observations": {}, "rollout": {}, "observation_consistency": {}}
    write(frozen, {"binding": law, "risk_reference_panel": {"sample_count": 800, "members": 2,
        "sample_ids": sample_ids, "field_order": field_order, "draw_manifest": driver.ref(manifest)}})
    source = campaign / "sources/model/checkpoints/source.pt"
    write(source, {"model": "frozen"})
    cfg = {**law, "source_run": str(source.parent.parent), "source_checkpoint": "source.pt",
           "optimization": {"multitask": {"fidelity_budget": {"reference_artifact": driver.ref(frozen)}}}}
    config_path = run / "resolved_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    result = {"schema": "car_round9_train64_field_probe_v1", "status": "completed", "test_locked": True,
        "members": 2, "reporting_epoch": 100, "checkpoint_sha256": driver.digest(checkpoint),
        "config_sha256": driver.digest(config_path), "SOURCE": {"risk": [1.0]}, "child": {"risk": [1.0]},
        "comparison": {"child_over_source": [1.0] * 5},
        "binding": {"reference_sha256": driver.digest(frozen), "manifest_sha256": driver.digest(manifest),
            "source_checkpoint_sha256": driver.digest(source), "sample_ids": sample_ids,
            "observation_sha256": "observed", "selected_sha256": "selected",
            "first_member_generator_state_sha256": "first_state", "second_member_seed": _conditional_draw_seed(13, 1),
            "native_points": 100, "condition_batch_size": 4, "prior_state_sha256": "prior",
            "rff_coefficients_sha256": "rff", "field_order": field_order, "normalizer_sha256": "normalizer"}}
    write(baseline, result)
    return result


def test_static_base_reuses_exact_historical_probe(tmp_path, monkeypatch):
    arm = "StaticBudget_BaseShape"
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch, arm, initial_age=100)
    run = campaign / f"runs/formal/{arm}/Round8_Epoch100_Continuation"
    checkpoint = run / "checkpoints/last.pt"
    write(checkpoint, {"global_step": 1200})
    driver.preserve_checkpoint(checkpoint, run / "checkpoints/round9_epoch_100_rolling.pt")
    matched_historical_baseline(campaign, baseline, run, checkpoint)
    worker = Workers(campaign)
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "50")
    driver.trajectory(args(campaign, baseline, arm=arm, resume=run, stop=150))
    assert [item[1] for item in worker.calls] == ["reuse-control", "train", "probe"]
    saved = json.loads(receipt(campaign, arm, "Initial").read_text())
    assert saved["milestones"]["100"]["probe"] == driver.ref(baseline)


@pytest.mark.parametrize("difference", ["checkpoint", "config", "epoch", "source", "samples", "batch", "spatial"])
def test_historical_probe_reuse_requires_exact_binding(tmp_path, monkeypatch, difference):
    arm = "StaticBudget_BaseShape"
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch, arm, initial_age=100)
    run = campaign / f"runs/formal/{arm}/Round8_Epoch100_Continuation"
    checkpoint = run / "checkpoints/last.pt"
    write(checkpoint, {"global_step": 1200})
    result = matched_historical_baseline(campaign, baseline, run, checkpoint)
    if difference == "checkpoint":
        result["checkpoint_sha256"] = "different"
    elif difference == "config":
        result["config_sha256"] = "different"
    elif difference == "epoch":
        result["reporting_epoch"] = 101
    elif difference == "source":
        result["binding"]["source_checkpoint_sha256"] = "different"
    elif difference == "samples":
        result["binding"]["sample_ids"][0] = -1
    elif difference == "batch":
        result["binding"]["condition_batch_size"] = 8
    else:
        arm = "StaticBudget_SpatialShape"
    assert not driver.reusable_historical_probe(result, arm, run, checkpoint)


def test_checkpoint_snapshot_preserves_rolling_bytes_and_existing_milestone(tmp_path):
    rolling = tmp_path / "last.pt"
    milestone = tmp_path / "epoch_100.pt"
    snapshot = tmp_path / "round9_epoch_100_rolling.pt"
    rolling.write_bytes(b"original rolling checkpoint")
    milestone.write_bytes(b"distinct trainer milestone checkpoint")
    assert driver.preserve_checkpoint(rolling, snapshot) == snapshot
    assert snapshot.read_bytes() == rolling.read_bytes()
    assert milestone.read_bytes() == b"distinct trainer milestone checkpoint"
    rolling.write_bytes(b"new checkpoint")
    with pytest.raises(ValueError, match="differs from rolling"):
        driver.preserve_checkpoint(rolling, snapshot)
    assert snapshot.read_bytes() == b"original rolling checkpoint"


@pytest.mark.parametrize("final_step", [300, 123])
def test_training_result_binds_exact_rolling_snapshot_and_current_environment(tmp_path, monkeypatch, final_step):
    import yaml

    from phycoflow_reconstruction.training import post_training

    arm = "ProgressiveBudget_BaseShape"
    campaign, _baseline = fixture_campaign(tmp_path, monkeypatch, arm)
    config = {"runtime": {"device": "cuda:0"}, "optimization": {"epochs": 500},
              "output": {"experiment_name": f"coherence_adaptive_repair/round_9/runs/formal/{arm}"}}
    config_path = campaign / "configs/ProgressiveBudget_BaseShape.yaml"
    config_path.write_text(yaml.safe_dump(config))
    matrix_path = campaign / "configs/run_matrix.json"
    matrix = json.loads(matrix_path.read_text())
    matrix["arms"][arm]["config"] = driver.ref(config_path)
    write(matrix_path, matrix)
    write(campaign / "operations/startup_decision.json", {"test_locked": True, "schedule_admitted": True})
    run = campaign / f"runs/formal/{arm}/generated"

    def training(config, **kwargs):
        run.mkdir(parents=True)
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        write(run / "checkpoints/last.pt", {"global_step": final_step})
        write(run / "checkpoints/epoch_025.pt", {"global_step": 300, "archive": "trainer"})
        assert kwargs["budget_stop_requested"](300, run)
        return run

    monkeypatch.setattr(post_training, "run_post_training", training)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result_path = campaign / "operations/training.json"
    train_args = argparse.Namespace(campaign=campaign, arm=arm, stop_epoch=25, resume=None,
                                    result=result_path, device="cuda:0")
    if final_step == 300:
        driver.train(train_args)
    else:
        with pytest.raises(RuntimeError, match="paused"):
            driver.train(train_args)
    result = json.loads(result_path.read_text())
    snapshot = Path(result["checkpoint"]["path"])
    assert snapshot.name.startswith("round9_epoch_025_" if final_step == 300 else "round9_paused_")
    assert result["checkpoint"]["sha256"] == driver.ref(run / "checkpoints/last.pt")["sha256"]
    assert result["checkpoint"]["sha256"] != driver.ref(run / "checkpoints/epoch_025.pt")["sha256"]
    assert result["execution_environment"]["python_executable"] == sys.executable
    assert result["execution_environment"]["torch_version"] == str(torch.__version__)
    if final_step != 300:
        write(run / "checkpoints/last.pt", {"global_step": 300})
        assert driver.checked(result["checkpoint"]).is_file()
        assert json.loads(snapshot.read_text())["global_step"] == final_step


def test_second_seed_stops_at_300_with_terminal_tasks(tmp_path, monkeypatch):
    arm = "SecondSeed_ProgressiveBudget_BaseShape"
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch, arm, final_age=300)
    worker = Workers(campaign)
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    monkeypatch.setenv("CAR_ROUND9_EPOCH_RESERVATION", "300")
    driver.trajectory(args(campaign, baseline, arm=arm, stop=300))
    saved = json.loads(receipt(campaign, arm, "Initial").read_text())
    assert set(map(int, saved["milestones"])) == set(driver.PROBE_AGES[:8])
    assert [item[1] for item in worker.calls].count("score") == 3
    task = [item for item in worker.calls if item[1] == "tasks"]
    assert len(task) == 1 and task[0][2][task[0][2].index("--role") + 1] == "seed_300"
    with pytest.raises(ValueError, match="maximum"):
        driver.trajectory(args(campaign, baseline, arm=arm, stop=500, name="Invalid"))


def test_second_seed_matrix_does_not_rewrite_primary(tmp_path, monkeypatch):
    import yaml

    from phycoflow_reconstruction.config import validate as validator

    campaign = tmp_path / "round_9"
    campaign.mkdir()
    arms = {}
    for budget in ("StaticBudget", "ProgressiveBudget"):
        name = f"{budget}_BaseShape"
        path = campaign / f"configs/{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        coherence = ({"scalable_anchored_coherence": {"reference_seed": 11}}
                     if budget == "StaticBudget" else {})
        path.write_text(yaml.safe_dump({"runtime": {"seed": 47}, "coherence": coherence, "optimization": {"epochs": 500},
                                        "checkpointing": {}, "output": {}}))
        arms[name] = {"config": driver.ref(path), "initial_age": 100 if budget == "StaticBudget" else 0,
                      "final_age": 500, "historical_run": "historical", "parent_result": {}}
    primary = campaign / "configs/run_matrix.json"
    write(primary, {"arms": arms, "test_locked": True})
    original = primary.read_bytes()
    review = campaign / "operations/review.json"
    write(review, {"matched_age": 300, "selected_shape": "BaseShape", "reason": "matched comparison",
                   "test_locked": True})
    monkeypatch.setattr(validator, "validate_config", lambda config: None)
    driver.prepare_second_seed(argparse.Namespace(campaign=campaign, review=review, seed=1729))
    assert primary.read_bytes() == original
    second = json.loads((campaign / "configs/run_matrix_second_seed.json").read_text())
    for budget in ("StaticBudget", "ProgressiveBudget"):
        entry = second["arms"][f"SecondSeed_{budget}_BaseShape"]
        assert entry["initial_age"] == 0 and entry["final_age"] == 300
        assert entry["historical_run"] is None and entry["parent_result"] is None
        config = yaml.safe_load(driver.checked(entry["config"]).read_text())
        assert config["runtime"]["seed"] == 1729
        assert config["coherence"]["scalable_anchored_coherence"]["reference_seed"] == (11 if budget == "StaticBudget" else 47)
    assert second["primary_matrix"] == driver.ref(primary)
    old_matrix = (campaign / "configs/run_matrix_second_seed.json").read_bytes()
    old_configs = {budget: driver.checked(second["arms"][f"SecondSeed_{budget}_BaseShape"]["config"]).read_bytes()
                   for budget in ("StaticBudget", "ProgressiveBudget")}
    versioned = campaign / "configs/run_matrix_second_seed_v2.json"
    driver.prepare_second_seed(argparse.Namespace(campaign=campaign, review=review, seed=1729, matrix=versioned))
    updated = json.loads(versioned.read_text())
    assert (campaign / "configs/run_matrix_second_seed.json").read_bytes() == old_matrix
    for budget in ("StaticBudget", "ProgressiveBudget"):
        name = f"SecondSeed_{budget}_BaseShape"
        assert driver.checked(second["arms"][name]["config"]).read_bytes() == old_configs[budget]
        assert driver.checked(updated["arms"][name]["config"]).name == f"{name}_v2.yaml"


def test_versioned_matrix_propagates_and_retry_preserves_failed_store(tmp_path, monkeypatch):
    import yaml

    arm = "SecondSeed_ProgressiveBudget_BaseShape"
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch, arm, final_age=300)
    old_matrix = campaign / "configs/run_matrix_second_seed.json"
    versioned = campaign / "configs/run_matrix_second_seed_v2.json"
    matrix = json.loads(old_matrix.read_text())
    fixed = campaign / "configs/SecondSeed_ProgressiveBudget_BaseShape_ReferenceFixed_v2.yaml"
    config = yaml.safe_load(driver.checked(matrix["arms"][arm]["config"]).read_text())
    config["output"]["experiment_name"] += "/ReferenceFixed_v2"
    fixed.write_text(yaml.safe_dump(config))
    matrix["arms"][arm]["config"] = driver.ref(fixed)
    write(versioned, matrix)
    old_bytes = old_matrix.read_bytes()
    failed = campaign / f"runs/formal/{arm}/failed-initialization"
    failed.mkdir(parents=True)
    (failed / "sentinel").write_text("preserved")
    worker = Workers(campaign)
    monkeypatch.setattr(driver.subprocess, "Popen", worker)
    attempt = args(campaign, baseline, arm=arm, stop=25)
    attempt.matrix = versioned
    driver.trajectory(attempt)
    saved = json.loads(receipt(campaign, arm, "Initial").read_text())
    assert saved["matrix"] == driver.ref(versioned)
    train_call = next(call[2] for call in worker.calls if call[1] == "train")
    assert Path(train_call[train_call.index("--matrix") + 1]) == versioned
    assert Path(saved["run_dir"]).is_relative_to(campaign / f"runs/formal/{arm}/ReferenceFixed_v2")
    assert old_matrix.read_bytes() == old_bytes and (failed / "sentinel").read_text() == "preserved"
    wrong_matrix = args(campaign, baseline, arm=arm, stop=50, name="WrongMatrix",
                        previous=receipt(campaign, arm, "Initial"))
    with pytest.raises(ValueError, match="matrix"):
        driver.trajectory(wrong_matrix)
    attempt.name = "Duplicate"
    with pytest.raises(ValueError, match="already owns a run"):
        driver.trajectory(attempt)


def test_versioned_train_uses_configured_retry_output(tmp_path, monkeypatch):
    import yaml

    from phycoflow_reconstruction.training import post_training

    arm = "SecondSeed_StaticBudget_BaseShape"
    campaign, _ = fixture_campaign(tmp_path, monkeypatch, arm, final_age=300)
    default = campaign / "configs/run_matrix_second_seed.json"
    matrix = json.loads(default.read_text())
    fixed = campaign / "configs/second_seed_reference_fixed.yaml"
    config = yaml.safe_load(driver.checked(matrix["arms"][arm]["config"]).read_text())
    config.update(runtime={"seed": 1729}, coherence={"scalable_anchored_coherence": {"reference_seed": 47}})
    config["output"]["experiment_name"] += "/ReferenceFixed_v2"
    fixed.write_text(yaml.safe_dump(config))
    matrix["arms"][arm]["config"] = driver.ref(fixed)
    versioned = campaign / "configs/run_matrix_second_seed_v2.json"
    write(versioned, matrix)
    failed = campaign / f"runs/formal/{arm}/failed-initialization/sentinel"
    failed.parent.mkdir(parents=True)
    failed.write_text("preserved")
    write(campaign / "operations/startup_decision.json", {"test_locked": True, "schedule_admitted": True})
    output = campaign / f"runs/formal/{arm}/ReferenceFixed_v2/run"
    def training(config, **kwargs):
        assert config["runtime"]["seed"] == 1729
        assert config["coherence"]["scalable_anchored_coherence"]["reference_seed"] == 47
        output.mkdir(parents=True)
        (output / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        write(output / "checkpoints/last.pt", {"global_step": 300})
        return output
    monkeypatch.setattr(post_training, "run_post_training", training)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train_args = argparse.Namespace(campaign=campaign, arm=arm, stop_epoch=25, resume=None,
                                    result=campaign / "operations/train.json", device="cpu", matrix=versioned)
    driver.train(train_args)
    result = json.loads(train_args.result.read_text())
    assert result["matrix"] == driver.ref(versioned) and failed.read_text() == "preserved"
    with pytest.raises(ValueError, match="already owns a run"):
        driver.train(train_args)


@pytest.mark.parametrize("command", ["train", "trajectory"])
def test_cli_accepts_explicit_matrix(command, monkeypatch):
    captured = []
    monkeypatch.setattr(driver, command, lambda value: captured.append(value.matrix))
    arguments = ["run_car_round9.py", command, "--campaign", "campaign", "--arm",
                 "SecondSeed_StaticBudget_BaseShape", "--stop-epoch", "25", "--matrix", "campaign/configs/run_matrix_second_seed_v2.json"]
    arguments += (["--result", "result.json"] if command == "train" else
                  ["--source-baseline", "baseline.json", "--name", "Retry"])
    monkeypatch.setattr(sys, "argv", arguments)
    driver.main()
    assert captured == [Path("campaign/configs/run_matrix_second_seed_v2.json")]


def test_matrix_and_output_paths_are_arm_scoped(tmp_path, monkeypatch):
    arm = "SecondSeed_ProgressiveBudget_BaseShape"
    campaign, _ = fixture_campaign(tmp_path, monkeypatch, arm, final_age=300)
    outside = campaign / "operations/run_matrix_second_seed_v2.json"
    write(outside, {})
    with pytest.raises(ValueError, match="campaign configs"):
        driver.matrix_path_for_arm(campaign, arm, outside)
    link = campaign / "configs/run_matrix_second_seed_link.json"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="ordinary"):
        driver.matrix_path_for_arm(campaign, arm, link)
    for name in ("/tmp/outside", "coherence_adaptive_repair/round_9/runs/formal/other", "../escape"):
        with pytest.raises(ValueError, match="inside this arm"):
            driver.configured_arm_output(campaign, arm, {"output": {"experiment_name": name}})


def test_one_arm_writer_is_enforced_across_processes(tmp_path):
    campaign = tmp_path / "round_9"
    campaign.mkdir()
    with driver.arm_writer(campaign, "ProgressiveBudget_BaseShape"):
        code = ("from pathlib import Path\n"
                "from scripts.posttraining.run_car_round9 import arm_writer\n"
                "import sys\n"
                "with arm_writer(Path(sys.argv[1]), 'ProgressiveBudget_BaseShape'): pass\n")
        process = subprocess.run([sys.executable, "-c", code, str(campaign)], capture_output=True, text=True, check=False)
        assert process.returncode != 0
        assert "another writer owns arm" in process.stderr


def test_current_execution_environment_is_separate_from_saved_prefix():
    result = driver.execution_environment(torch, "cpu")
    assert result["python_executable"] == sys.executable
    assert result["torch_version"] == str(torch.__version__)
    assert result["runtime_device"] == "cpu"
    assert result["code_root"] == str(driver.CODE)


def _wait_for_marker(process, path):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if path.is_file():
            return int(path.read_text())
        if process.poll() is not None:
            raise AssertionError(process.communicate()[1])
        time.sleep(0.02)
    raise AssertionError(f"fixture did not start: {path}")


def _live(pid):
    try:
        status = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return status not in {"Z", "X"}


@pytest.mark.parametrize("mode", ["trajectory", "lease"])
def test_stop_signal_waits_for_child_checkpoint_without_orphan(tmp_path, monkeypatch, mode):
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch)
    helper = Path(__file__).parent / "helpers/car_round9_process_fixture.py"
    command = [sys.executable, str(helper), mode, "--campaign", str(campaign), "--baseline", str(baseline)]
    if mode == "lease":
        command.append("--capture-actual")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True)
    child_pid = None
    try:
        child_pid = _wait_for_marker(process, campaign / "ready.pid")
        os.kill(process.pid, signal.SIGTERM)
        _out, error = process.communicate(timeout=12)
        assert process.returncode != 0, error
        assert (campaign / "saved.marker").read_text() == "saved"
        saved = json.loads(receipt(campaign, "ProgressiveBudget_BaseShape", "SignalFixture").read_text())
        assert saved["status"] == "failed_or_paused"
        assert driver.checked(saved["latest_checkpoint"]).is_file()
        assert not _live(child_pid)
        if mode == "lease":
            ledger = json.loads((campaign / "operations/gpu_ledger.json").read_text())
            assert not ledger["active"] and len(ledger["closed"]) == 1
            assert ledger["closed"][0]["reserved_epoch_exposures"] == 25
            assert ledger["closed"][0]["epoch_exposures"] == 1
            assert ledger["closed"][0]["exposure_accounting"] == "validated saved-step actual"
            token = ledger["closed"][0]["token"]
            completed = json.loads((campaign / f"operations/completions/{token}.json").read_text())
            assert completed["checkpoint"] == json.loads(driver.checked(saved["last_training_result"]).read_text())["checkpoint"]
            write(Path(saved["latest_checkpoint"]["path"]), {"global_step": 24})
            assert driver.checked(completed["checkpoint"]).is_file()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        if child_pid and _live(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_lease_reaps_descendant_after_direct_child_exits(tmp_path, monkeypatch):
    campaign, baseline = fixture_campaign(tmp_path, monkeypatch)
    helper = Path(__file__).parent / "helpers/car_round9_process_fixture.py"
    process = subprocess.Popen([sys.executable, str(helper), "lease", "--campaign", str(campaign),
        "--baseline", str(baseline), "--child-mode", "orphan"], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True)
    orphan_pid = None
    try:
        orphan_pid = _wait_for_marker(process, campaign / "orphan_ready.pid")
        _out, error = process.communicate(timeout=12)
        assert process.returncode != 0, error
        assert (campaign / "orphan_saved.marker").read_text() == "stopped"
        assert not _live(orphan_pid)
        ledger = json.loads((campaign / "operations/gpu_ledger.json").read_text())
        assert not ledger["active"] and ledger["closed"][0]["status"] == "failed"
        completion = next((campaign / "operations/completions").glob("*.json"))
        assert json.loads(completion.read_text())["orphaned_descendant"] is True
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        if orphan_pid and _live(orphan_pid):
            os.kill(orphan_pid, signal.SIGKILL)
