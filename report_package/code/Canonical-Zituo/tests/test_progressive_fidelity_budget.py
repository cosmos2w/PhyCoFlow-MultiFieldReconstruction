"""Progressive fidelity feedback preserves the final risk and PI contracts."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, FidelityBudget
from phycoflow_reconstruction.training.multitask import OuterAggregator


def _reference():
    return FidelityBudget.from_reference(
        ["velocity", "tracer"], [2.0, 0.05], 1.2,
        relative_increase=[0.1, 0.2], absolute_allowance=[0.05, 0.02],
        denominator_floor=[1.0, 1.0],
    )


def _settings(scheduled=True):
    lagrangian = {"epoch_calibrated_pi": {
        "gamma": 3.0, "tau_epochs": 1.0, "horizon_epochs": 10.0, "steps_per_epoch": 4,
    }}
    if scheduled:
        lagrangian["control_schedule"] = "lr_warmup_smoothstep"
    return {"method": "lagrangian", "lagrangian": lagrangian}


def _policy(scheduled=True, warmup_epochs=2.0):
    return ExternalPolicy(_settings(scheduled), _reference(), "cpu", model_lr_warmup_epochs=warmup_epochs)


def test_field_specific_gain_scales_only_its_pi_multiplier_and_restores():
    settings = _settings()
    settings["lagrangian"]["epoch_calibrated_pi"]["field_gain_multipliers"] = {"tracer": 3.0}
    base = _policy()
    focused = ExternalPolicy(settings, _reference(), "cpu", model_lr_warmup_epochs=2.0)
    for risks in ([2.2, 0.12], [2.4, 0.19], [1.9, 0.07], [2.3, 0.16]):
        risk = torch.tensor(risks, dtype=torch.float64)
        for policy in (base, focused):
            error, drift, _ = policy._control_values(risk, policy.reference.violations(risk))
            policy._commit_feedback(error, measured_drift=drift)
            policy.completed_updates += 1
    assert focused.reference == base.reference
    assert focused._multipliers() == pytest.approx(
        [base._multipliers()[0], 3.0 * base._multipliers()[1]]
    )
    restored = ExternalPolicy(settings, _reference(), "cpu", model_lr_warmup_epochs=2.0)
    restored.load_state_dict(focused.state_dict())
    assert restored.state_dict() == focused.state_dict()


@pytest.mark.parametrize("completed, fraction", [(0, 0.0), (2, 0.15625), (4, 0.5), (8, 1.0), (12, 1.0)])
def test_scheduled_control_bound_and_gradient(completed, fraction):
    policy = _policy()
    policy.completed_updates = completed
    risks = torch.tensor([2.2, 0.08], dtype=torch.float64, requires_grad=True)
    final = policy.reference.violations(risks)
    control, drift, report = policy._control_values(risks, final)
    expected_bounds = torch.tensor([2.0 * (1 + 0.1 * fraction) + 0.05,
                                    0.05 * (1 + 0.2 * fraction) + 0.02], dtype=torch.float64)
    torch.testing.assert_close(torch.tensor(list(report["field_control_upper_bound"].values()), dtype=torch.float64), expected_bounds)
    torch.testing.assert_close(control, (risks - expected_bounds) / torch.tensor([2.0, 1.0], dtype=torch.float64))
    torch.testing.assert_close(drift, (risks.detach() - torch.tensor([2.0, 0.05], dtype=torch.float64)) / torch.tensor([2.0, 1.0], dtype=torch.float64))
    assert report["fidelity_control_epoch"] == completed / 4
    assert report["fidelity_control_fraction"] == pytest.approx(fraction)
    torch.testing.assert_close(torch.autograd.grad(control.sum(), risks, retain_graph=True)[0],
                               torch.autograd.grad(final.sum(), risks)[0], rtol=0, atol=0)
    if fraction == 1.0:
        assert control is final


def test_moving_setpoint_has_no_proportional_kick_and_failed_action_does_not_commit():
    policy = _policy()
    state = policy.state_dict()
    state["multipliers"] = [0.5, 0.5]
    policy.load_state_dict(state)
    model = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    expected = torch.tensor([0.5, 0.5], dtype=torch.float64)
    for _ in range(9):
        out = model(torch.ones(1, 1, dtype=torch.float64)).reshape(-1)
        risks = out * 0 + torch.tensor(policy.reference.reference_risks, dtype=torch.float64)
        report = policy.update(model, optimizer, out.square().sum(), risks, None)
        error = torch.tensor(list(report["field_control_violation"].values()), dtype=torch.float64)
        expected = torch.clamp(expected + (3.0 * 0.0012 / 4) * error, min=0)
        assert report["multipliers_after"] == pytest.approx(expected.tolist())
        assert policy.state_dict()["epoch_calibrated_pi"]["z"] == [0.0, 0.0]
        assert report["field_violation"] != report["field_control_violation"] or report["fidelity_control_fraction"] == 1.0
    before = copy.deepcopy(policy.state_dict())
    def fail(*args, **kwargs):
        raise RuntimeError("failed action")
    optimizer.step = fail
    out = model(torch.ones(1, 1, dtype=torch.float64)).reshape(-1)
    with pytest.raises(RuntimeError, match="failed action"):
        policy.update(model, optimizer, out.square().sum(), out.square(), None)
    assert policy.state_dict() == before


def test_paired_source_cancels_batch_risk_changes_without_rescaling_the_gradient():
    settings = _settings()
    settings["lagrangian"]["control_reference"] = "paired_source"
    policy = ExternalPolicy(settings, _reference(), "cpu", model_lr_warmup_epochs=2.0)
    policy.completed_updates = 8
    parent = torch.tensor([4.0, 0.5], dtype=torch.float64, requires_grad=True)
    live = parent.detach().clone().requires_grad_()
    final = policy.reference.violations(live)
    error, drift, report = policy._control_values(live, final, paired_source_risks=parent)
    assert report["field_control_violation"] == pytest.approx({"velocity": -0.225, "tracer": -0.12})
    assert report["field_measured_risk_drift"] == pytest.approx({"velocity": 1.0, "tracer": 0.45})
    torch.testing.assert_close(drift, torch.zeros_like(drift), rtol=0, atol=0)
    live_gradient, source_gradient = torch.autograd.grad(error.sum(), (live, parent), allow_unused=True)
    torch.testing.assert_close(live_gradient, torch.tensor([0.5, 1.0], dtype=torch.float64), rtol=0, atol=0)
    assert source_gradient is None
    policy._commit_feedback(error, measured_drift=drift)
    saved = policy.state_dict()
    assert saved["epoch_calibrated_pi"]["filter_kind"] == "normalized_paired_source_risk_drift_v1"
    restored = ExternalPolicy(settings, _reference(), "cpu", model_lr_warmup_epochs=2.0)
    restored.load_state_dict(saved)
    assert restored.state_dict() == saved
    with pytest.raises(ValueError, match="paired SOURCE risks"):
        policy._control_values(live, final)


def test_paired_source_can_apply_the_full_bound_from_the_first_update():
    settings = _settings()
    lagrangian = settings["lagrangian"]
    lagrangian.pop("control_schedule")
    lagrangian["control_reference"] = "paired_source"

    policy = ExternalPolicy(settings, _reference(), "cpu")
    for values in ([4.0, 0.5], [1.0, 3.0]):
        source = torch.tensor(values, dtype=torch.float64)
        error, drift, report = policy._control_values(
            source, policy.reference.violations(source), paired_source_risks=source
        )
        assert report["fidelity_control_fraction"] == 1.0
        assert (error < 0).all()
        torch.testing.assert_close(drift, torch.zeros_like(drift))
        policy._commit_feedback(error, measured_drift=drift)
        policy.completed_updates += 1
        assert policy._multipliers() == [0.0, 0.0]

    saved = policy.state_dict()
    assert "control_schedule" not in saved["epoch_calibrated_pi"]
    restored = ExternalPolicy(settings, _reference(), "cpu")
    restored.load_state_dict(saved)
    assert restored.state_dict() == saved


@pytest.mark.parametrize("field_fractions, expected_change", [
    (None, [0.05, 0.025]),
    ({"velocity": 0.5}, [0.1, 0.025]),
])
def test_paired_source_control_margin_preserves_public_violation_and_filter_signal(
    field_fractions, expected_change,
):
    settings = _settings()
    settings["lagrangian"]["control_reference"] = "paired_source"
    ordinary = ExternalPolicy(settings, _reference(), "cpu", model_lr_warmup_epochs=2.0)
    checkpoint = ordinary.state_dict()
    checkpoint["completed_updates"] = 8
    checkpoint["epoch_calibrated_pi"]["epoch"] = 2.0
    ordinary.load_state_dict(checkpoint)
    checkpoint["settings"] = copy.deepcopy(settings)
    checkpoint["settings"]["lagrangian"]["control_allowance_fraction"] = 0.75
    if field_fractions is not None:
        checkpoint["settings"]["lagrangian"]["field_control_allowance_fractions"] = field_fractions
    margin = ExternalPolicy(checkpoint["settings"], _reference(), "cpu", model_lr_warmup_epochs=2.0)
    margin.load_state_dict(checkpoint)

    source = torch.tensor([4.0, 0.5], dtype=torch.float64)
    risks = torch.tensor([4.2, 0.58], dtype=torch.float64, requires_grad=True)
    public = ordinary.reference.violations(risks)
    old_error, old_drift, _ = ordinary._control_values(risks, public, paired_source_risks=source)
    new_error, new_drift, report = margin._control_values(risks, public, paired_source_risks=source)
    assert report["fidelity_control_fraction"] == 0.75
    assert margin.reference.state_dict() == ordinary.reference.state_dict()
    torch.testing.assert_close(new_drift, old_drift, rtol=0, atol=0)
    torch.testing.assert_close(new_error - old_error, torch.tensor(expected_change, dtype=torch.float64))
    torch.testing.assert_close(
        torch.autograd.grad(new_error.sum(), risks)[0],
        torch.autograd.grad(old_error.sum(), risks)[0],
        rtol=0, atol=0,
    )


def test_constant_bound_is_equivalent_to_existing_pi_and_fresh_config_action():
    static, scheduled = _policy(False), _policy(True)
    # Start both controllers at the released bound with their algebraically
    # equivalent filter origins. The frozen static path retains its old format.
    for policy in (static, scheduled):
        state = policy.state_dict()
        state["completed_updates"] = 8
        state["epoch_calibrated_pi"]["epoch"] = 2.0
        policy.load_state_dict(state)
    static_model = torch.nn.Linear(1, 3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        static_model.weight[:, 0] = torch.tensor([0.5, 0.8, 1.0])
    scheduled_model = copy.deepcopy(static_model)
    static_opt = torch.optim.AdamW(static_model.parameters(), lr=0.003)
    scheduled_opt = torch.optim.AdamW(scheduled_model.parameters(), lr=0.003)
    aggregator = OuterAggregator({"method": "torchjd_config"})
    for _ in range(8):
        reports = []
        for policy, model, optimizer in ((static, static_model, static_opt),
                                         (scheduled, scheduled_model, scheduled_opt)):
            out = model(torch.ones(1, 1, dtype=torch.float64)).reshape(-1)
            families = {"state": (out[0] - 1.0).square(),
                        "scale": (out[1] + 0.4).square(),
                        "shape": (out[2] - 0.3).square()}
            risks = torch.stack((out[0].square() + 2.0, out[1].square() + 0.05))
            reports.append(policy.update_with_coherence_aggregation(model, optimizer, families, risks, None, aggregator))
        assert reports[0]["field_violation"] == pytest.approx(reports[1]["field_violation"], abs=1e-13)
        assert reports[0]["multipliers_after"] == pytest.approx(reports[1]["multipliers_after"], abs=1e-13)
        torch.testing.assert_close(static_model.weight, scheduled_model.weight, rtol=1e-12, atol=1e-12)
    assert any(value > 0 for value in reports[0]["multipliers_after"])
    assert "filter_kind" not in static.state_dict()["epoch_calibrated_pi"]
    assert scheduled.state_dict()["epoch_calibrated_pi"]["filter_kind"] == "normalized_measured_risk_drift_v1"


@pytest.mark.parametrize("mutation", ["filter", "dtype", "horizon", "epoch", "fields"])
def test_scheduled_recovery_rejects_wrong_filter_or_clock(mutation):
    policy = _policy()
    state = copy.deepcopy(policy.state_dict())
    saved = state["epoch_calibrated_pi"]
    if mutation == "filter": saved["filter_kind"] = "constraint_error"
    elif mutation == "dtype": saved["dtype"] = "float32"
    elif mutation == "horizon": saved["control_schedule"]["warmup_epochs"] = 9.0
    elif mutation == "epoch": saved["epoch"] = 1.0
    else: saved["field_names"] = list(reversed(saved["field_names"]))
    with pytest.raises(ValueError, match="scheduled PI|epoch clock"):
        policy.load_state_dict(state)


def test_schedule_rejects_static_checkpoints_and_missing_horizon():
    with pytest.raises(ValueError, match="positive resolved LR warmup epochs"):
        ExternalPolicy(_settings(), _reference(), "cpu")
    with pytest.raises(ValueError, match="active settings"):
        _policy().load_state_dict(_policy(False).state_dict())


def _scheduled_config():
    from test_fidelity_budget_config import _config
    config = _config()
    config["coherence"]["scalable_anchored_coherence"] = {"enabled": True}
    optimization = config["optimization"]
    optimization["lr"] = 0.001
    optimization["lr_warmup"] = {"enabled": True, "start_lr": 0.0001, "epochs": 2}
    multitask = optimization["multitask"]
    multitask["external_policy"].update(_settings())
    multitask["fidelity_budget"] = {"metric": "physical_member_mse_model_units", "relative_increase": 0.1}
    return config


def test_schedule_config_is_opt_in_and_uses_epoch_warmup():
    validate_config(_scheduled_config())


@pytest.mark.parametrize("case", ["no_pi", "wrong_schedule", "wrong_metric", "no_warmup", "disabled_warmup", "update_warmup"])
def test_schedule_config_rejects_incompatible_contract(case):
    config = _scheduled_config()
    opt = config["optimization"]
    lagrangian = opt["multitask"]["external_policy"]["lagrangian"]
    if case == "no_pi": lagrangian.pop("epoch_calibrated_pi")
    elif case == "wrong_schedule": lagrangian["control_schedule"] = "other"
    elif case == "wrong_metric": opt["multitask"]["fidelity_budget"]["metric"] = "endpoint_mse_model_units"
    elif case == "no_warmup": opt.pop("lr_warmup")
    elif case == "disabled_warmup": opt["lr_warmup"]["enabled"] = False
    else: opt["lr_warmup"] = {"enabled": True, "start_lr": 0.0001, "updates": 8}
    with pytest.raises(ValueError, match="control_schedule|physical_member_mse"):
        validate_config(config)


def _equal(left, right):
    if isinstance(left, torch.Tensor): return torch.equal(left, right)
    if isinstance(left, dict): return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)): return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


@pytest.mark.parametrize("paired_static", [False, True], ids=["scheduled", "paired-static"])
def test_saved_config_fresh_process_recovery_and_append(tmp_path, paired_static):
    worker = Path(__file__).parent / "helpers/progressive_fidelity_resume_worker.py"
    flags = ["--paired-static"] if paired_static else []
    for name, mode in [("continuous", "continuous"), ("resumed", "partial"), ("resumed", "resume")]:
        subprocess.run(
            [sys.executable, str(worker), str(tmp_path / name), mode, *flags],
            check=True, capture_output=True, text=True,
        )
    continuous, resumed = [torch.load(tmp_path / name / "checkpoint.pt", weights_only=False) for name in ("continuous", "resumed")]
    for key in ("model", "optimizer", "policy", "monitor", "python", "torch"):
        assert _equal(continuous[key], resumed[key]), key
    assert np.array_equal(continuous["numpy"][1], resumed["numpy"][1])
    assert continuous["numpy"][2:] == resumed["numpy"][2:]
    assert resumed["policy"]["epoch_calibrated_pi"]["epoch"] == 4.0
    for name in ("logs/recording_definitions.json", "logs/history.jsonl"):
        assert (tmp_path / "continuous" / name).read_bytes() == (tmp_path / "resumed" / name).read_bytes()
    definitions = json.loads((tmp_path / "resumed/logs/recording_definitions.json").read_text())
    assert definitions["loss_component_accumulation_order"] == ["state", "scale", "shape"]
    assert all(set(column) == {"name", "type", "units", "meaning"} for column in definitions["columns"])
    columns = {column["name"] for column in definitions["columns"]}
    assert {"field_violation", "field_control_violation", "fidelity_control_epoch"} <= columns
    if paired_static:
        assert {"field_paired_source_risk", "field_paired_risk_drift"} <= columns


@pytest.mark.parametrize("sampling", ["full_pass", "random_epoch_subset"])
def test_scheduled_actual_scalable_trainer_resume(tmp_path, monkeypatch, sampling):
    """Exercise the actual trainer's policy construction, saved clock and journal."""
    from helpers.coherence import _base_config, _post_config, _write_fixture

    from phycoflow_reconstruction.config import load_config
    from phycoflow_reconstruction.config.load import deep_merge
    from phycoflow_reconstruction.training.base_training import run_base_training
    from phycoflow_reconstruction.training.monitoring import TrainingMonitor
    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    monkeypatch.setattr(TrainingMonitor, "_plot", lambda self: None)
    path = tmp_path / "fixture.h5"
    _write_fixture(path)
    base = _base_config(path)
    base["dataset"]["coordinate_dim"] = 2
    base["runtime"]["progress"] = False
    base["model"] = {"name": "coordinate_mlp", "hidden_dim": 8, "fourier_bands": 2}
    source = run_base_training(base, case_dir=tmp_path / "case")
    config = _post_config(path, source)
    config["model"] = base["model"]
    config["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    config["coherence"]["families"] = {}
    config = deep_merge(config, load_config(Path("configs/defaults/scalable_anchored_coherence.yaml")))
    config["coherence"]["compute_budget"].update(point_count=16, batch_size=1)
    config["coherence"]["families"]["multiscale_spectrum"]["bands"]["count"] = 1
    config["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    config["coherence"]["families"]["topology"]["persistence"]["projections"] = 4
    config["optimization"].update(
        epochs=12, steps_per_epoch=1, sampling=sampling, lr=0.001,
        lr_warmup={"enabled": True, "start_lr": 0.0001, "epochs": 2},
        multitask={"family_scalarization": {"method": "none"}, "outer_aggregation": None,
                   "coherence_aggregation": {"method": "torchjd_config"},
                   "external_policy": {**_settings(), "vector_reduction": "sum"},
                   "fidelity_budget": {"metric": "physical_member_mse_model_units",
                                       "relative_increase": 0.1,
                                       "calibration_batches": 2, "calibration_draws": 2}},
    )
    if sampling == "random_epoch_subset":
        config["optimization"]["train_fraction"] = 0.5
    config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"] = 1
    config["objectives"]["data_retention"] = {"enabled": False, "weight": 0.0}
    config["evaluation"].update(query_points=16, batch_size=1, preview={"enabled": False})
    config["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    config["checkpointing"] = {"every_epochs": 1, "epochs": [12], "panel_milestones_only": True,
                               "selection_metric": "reconstruction_mse"}
    config["runtime"]["progress"] = False
    run = run_post_training(config, case_dir=tmp_path / "case", max_steps=1,
                            budget_stop_requested=lambda step, _run: step >= 1,
                            capture_score_components=True)
    first = load_project_checkpoint(run / "checkpoints/last.pt")
    assert first["global_step"] == 1
    assert first["external_policy"]["epoch_calibrated_pi"]["epoch"] == 1.0
    assert first["external_policy"]["epoch_calibrated_pi"]["filter_kind"] == "normalized_measured_risk_drift_v1"
    resume_code = """
import sys
from pathlib import Path
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.training.monitoring import TrainingMonitor
from phycoflow_reconstruction.training.post_training import run_post_training

case_dir, run = map(Path, sys.argv[1:])
TrainingMonitor._plot = lambda self: None
run_post_training(
    load_config(run / "resolved_config.yaml"), case_dir=case_dir,
    resume=run, max_steps=1, budget_stop_requested=lambda step, _run: step >= 2,
    capture_score_components=True,
)
"""
    subprocess.run(
        [sys.executable, "-c", resume_code, str(tmp_path / "case"), str(run)],
        check=True, capture_output=True, text=True,
    )
    second = load_project_checkpoint(run / "checkpoints/last.pt")
    assert second["global_step"] == 2
    assert second["external_policy"]["epoch_calibrated_pi"]["epoch"] == 2.0
    if sampling == "random_epoch_subset":
        manifest = json.loads((run / "run_manifest.json").read_text())
        assert manifest["epoch_definition"] == "random_subset_without_replacement"
        assert manifest["reporting_epoch_batch_sizes"] == [1]
        assert (first["samples_seen"], second["samples_seen"]) == (1, 2)
        continuous = run_post_training(
            config, case_dir=tmp_path / "continuous", max_steps=2,
            budget_stop_requested=lambda step, _run: step >= 2, capture_score_components=True,
        )
        expected = load_project_checkpoint(continuous / "checkpoints/last.pt")
        for key in ("model", "optimizer", "external_policy"):
            assert _equal(second[key], expected[key]), key
        for name in ("metrics/training_coupling.jsonl", "logs/recording_definitions.json"):
            assert (run / name).read_bytes() == (continuous / name).read_bytes()
    actions = [json.loads(line) for line in (run / "logs/epoch_calibrated_pi_updates.jsonl").read_text().splitlines()]
    assert [row["step"] for row in actions] == [1, 2]
    assert [row["fidelity_control_epoch"] for row in actions] == [0.0, 1.0]
    assert [row["fidelity_control_fraction"] for row in actions] == pytest.approx([0.0, 0.5])
    assert actions[0]["field_control_violation"] != actions[0]["field_violation"]
    component_rows = [json.loads(line) for line in (run / "logs/score_components.jsonl").read_text().splitlines()]
    assert [row["step"] for row in component_rows] == [1, 2]
    assert all(row["values"] for row in component_rows)
