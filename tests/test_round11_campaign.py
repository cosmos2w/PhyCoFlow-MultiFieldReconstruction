"""R11 operational limits and native member-risk verdicts use their own contract."""
from copy import deepcopy

import pytest

from scripts.posttraining.car_round11_field_readout import summarize_member_fields
from scripts.posttraining.lease_car_round11 import CAP_SECONDS, acquire
from scripts.posttraining.prepare_car_round11 import RECIPES, configured, validate_recipe


def assessment():
    # Ratios straddle both tighter limits while every field passes historical10%.
    source = [{"member_mse": [1., 2.], "ensemble_mean_mse": [.85, 1.7],
                   "unbiased_member_variance": [.2, .4]} for _ in range(10)]
    candidate = [{"member_mse": [1.04, 2.12], "ensemble_mean_mse": [.89, 1.82],
                      "unbiased_member_variance": [.2, .4]} for _ in range(10)]
    return {"status": "completed", "members": 4, "split": "validation",
        "sample_ids": [f"trajectory_000000:{8000+index}" for index in range(10)],
        "field_order": ["temperature", "pressure"], "field_units": ["unknown", "unknown"],
        "per_condition_fields": {"SOURCE": source, "candidate": candidate}}


def test_tighter_native_verdicts_and_spread_preserve_actual_risk():
    loose = summarize_member_fields(assessment(), epsilon=.05, bootstrap=20)
    tight = summarize_member_fields(assessment(), epsilon=.03, bootstrap=20)
    assert [row["member_point_pass"] for row in loose["fields"]] == [True, False]
    assert [row["member_point_pass"] for row in tight["fields"]] == [False, False]
    assert [row["member_ratio"] for row in loose["fields"]] == pytest.approx([1.04, 1.06])
    assert loose["fields"][0]["candidate"]["member_spread_contribution"] == pytest.approx(.15)
    assert loose["fields"][1]["member_mse_change"] == pytest.approx(.12)
    assert loose["fields"][1]["member_margin"] == pytest.approx(.02)
    assert not loose["all_field_point_limits_pass"]


def test_member_identity_and_test_lock_are_not_silently_reinterpreted():
    bad = assessment()
    bad["per_condition_fields"]["candidate"][0]["unbiased_member_variance"] = [0., 0.]
    with pytest.raises(ValueError, match="identity"):
        summarize_member_fields(bad, epsilon=.05, bootstrap=20)
    bad = assessment()
    bad["split"] = "test"
    with pytest.raises(ValueError, match="TEST locked"):
        summarize_member_fields(bad, epsilon=.05, bootstrap=20)


def test_inclusive_budget_counts_failed_work_and_active_reservations():
    assert CAP_SECONDS == 48*3600
    state = {"closed": [{"seconds": 1000, "status": "failed"}], "active": {}}
    acquire(state, token="first", device={"uuid": "runtime-device"}, phase="preparation", duration=2000, now=1)
    with pytest.raises(ValueError, match="48-hour"):
        acquire(state, token="next", device={"uuid": "other-device"}, phase="learning", duration=CAP_SECONDS-2000, now=2)
    with pytest.raises(ValueError, match="already"):
        acquire(state, token="next", device={"uuid": "runtime-device"}, phase="learning", duration=1000, now=2)


def test_round11_prepared_science_is_only_a_tighter_allowance_and_epoch_envelope():
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[1]
    prior = root / "cases/turbulent_combustion/runs/coherence_adaptive_repair/round_10/configs/Progressive100_BaseShape.yaml"
    if not prior.exists():
        pytest.skip("local historical campaign is not available")
    inherited = yaml.safe_load(prior.read_text())
    generated = [configured(inherited, name, "joint_selected_family_field") for name in RECIPES]
    for config in generated:
        config["output"]["experiment_name"] = "descriptive_matching_output_for_comparison"
        config["optimization"]["multitask"]["fidelity_budget"]["relative_increase"] = .05
    assert generated[0] == generated[1]
    for epsilon in RECIPES.values():
        cfg = deepcopy(inherited)
        cfg["optimization"]["epochs"] = 300
        cfg["optimization"]["multitask"]["fidelity_budget"]["relative_increase"] = epsilon
        cfg["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"] = "joint_selected_family_field"
        validate_recipe(cfg)
        cfg["runtime"]["plot_every_steps"] = 25
        with pytest.raises(ValueError, match="Round 11"):
            validate_recipe(cfg)


def test_no_horizon_above1000_reaches_training_or_state_mutation():
    from argparse import Namespace

    from scripts.posttraining.run_car_round11 import run
    for age in (1001, 2000, True):
        with pytest.raises(ValueError, match="through epoch 1000"):
            run(Namespace(stop_epoch=age))


def test_single_selected_continuation_binds_arm_matrix_checkpoint_and_question(tmp_path):
    import json

    from scripts.posttraining.prepare_car_round10 import ref
    from scripts.posttraining.run_car_round11 import continuation
    campaign = tmp_path / "round_11"
    (campaign / "operations").mkdir(parents=True)
    run = campaign / "runs/formal/Progressive100_MemberMSE05_BaseShape/immutable_attempt"
    (run / "checkpoints").mkdir(parents=True)
    checkpoint = run / "checkpoints/last.pt"
    checkpoint.write_bytes(b"literal_saved_state")
    preserved = run / "checkpoints/round11_epoch_300_rolling.pt"
    preserved.write_bytes(checkpoint.read_bytes())
    matrix = campaign / "run_matrix.json"
    matrix.write_text("{}")
    evidence = campaign / "measured_review.json"
    evidence.write_text("{}")
    arm = "Progressive100_MemberMSE05_BaseShape"
    decision = {"schema": "car_round11_continuation_decision_v1", "selected_arm": arm,
        "matrix": ref(matrix), "through_epoch": 500, "run_dir": str(run), "reason": "Measured useful field and PH recovery question.",
        "evidence": [ref(evidence)], "start_checkpoint": ref(preserved), "test_locked": True}
    selected = campaign / "operations/selected_continuation.json"
    path = campaign / "operations/review300.json"
    selected.write_text(json.dumps(decision))
    path.write_text(json.dumps(decision))
    assert continuation(campaign, arm, matrix, path, run, 500) == ref(path)
    with pytest.raises(ValueError, match="single selected arm"):
        continuation(campaign, "Progressive100_MemberMSE03_BaseShape", matrix, path, run, 500)
    with pytest.raises(ValueError, match="single selected arm"):
        continuation(campaign, arm, matrix, path, run, 2000)
    checkpoint.write_bytes(b"different_saved_state")
    with pytest.raises(ValueError, match="checkpoint differs"):
        continuation(campaign, arm, matrix, path, run, 500)
    checkpoint.write_bytes(b"literal_saved_state")
    preserved.write_bytes(b"altered_preserved_state")
    with pytest.raises(ValueError, match="immutable input changed"):
        continuation(campaign, arm, matrix, path, run, 500)


def test_failed_worker_keeps_a_concrete_partial_state_without_fabricating_cost(tmp_path):
    import json

    import torch

    from scripts.posttraining.prepare_car_round10 import ref
    from scripts.posttraining.sequence_car_round11 import retain_failed_worker
    campaign = tmp_path / "round_11"
    arm = "Progressive100_MemberMSE05_BaseShape"
    run = campaign / "runs/formal" / arm / "saved_attempt"
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text("saved: scientific_config\n")
    (run / "run_manifest.json").write_text(json.dumps({"config_sha256": "saved-config-binding"}))
    torch.save({"global_step": 120, "config_sha256": "saved-config-binding", "model": {"weight": torch.ones(1)}},
               run / "checkpoints/last.pt")
    cfg = campaign / "prepared.yaml"
    cfg.write_text("saved: scientific_config\n")
    matrix = campaign / "run_matrix.json"
    matrix.write_text(json.dumps({"arms": {arm: {"config": ref(cfg)}}}))
    output = campaign / "operations/sequences/recovery_attempt/partial.json"
    output.parent.mkdir(parents=True)
    result = retain_failed_worker(campaign, arm, matrix, 50, None, output)
    assert result["global_step"] == 120
    assert result["reporting_epoch"] == 10
    assert result["disposition"] == "budget_paused"
    assert result["target_reached"] is False
    assert result["lease_token"] is None
    assert "start_unix" not in result and "seconds" not in result
    assert result["checkpoint"]["sha256"] == ref(run / "checkpoints/last.pt")["sha256"]
