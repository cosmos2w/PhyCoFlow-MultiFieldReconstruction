"""Independent epoch release and combined schedule recovery contracts."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_progressive_fidelity_budget import (
    _equal,
    _policy,
    _reference,
    _scheduled_config,
    _settings,
)

from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy


def _epoch_settings(horizon=100.0):
    settings = _settings(False)
    settings["lagrangian"].update(control_schedule="epoch_smoothstep", control_release_epochs=horizon)
    return settings


def _epoch_policy(horizon=100.0, warmup=None):
    return ExternalPolicy(_epoch_settings(horizon), _reference(), "cpu", model_lr_warmup_epochs=warmup)


def _epoch_config():
    config = _scheduled_config()
    config["optimization"]["multitask"]["external_policy"].update(_epoch_settings())
    return config


@pytest.mark.parametrize("age,fraction", [(0, 0.0), (25, 0.15625), (50, 0.5),
                                           (75, 0.84375), (100, 1.0), (125, 1.0)])
def test_epoch_release_bound_gradients_and_lr_independence(age, fraction):
    policies = [_epoch_policy(warmup=50), _epoch_policy(warmup=200), _epoch_policy()]
    for policy in policies:
        policy.completed_updates = age * 4
        risks = torch.tensor([2.2, 0.08], dtype=torch.float64, requires_grad=True)
        final = policy.reference.violations(risks)
        control, drift, report = policy._control_values(risks, final)
        expected = torch.tensor([2.0 * (1.0 + 0.1 * fraction) + 0.05,
                                 0.05 * (1.0 + 0.2 * fraction) + 0.02], dtype=torch.float64)
        torch.testing.assert_close(torch.tensor(list(report["field_control_upper_bound"].values()), dtype=torch.float64), expected)
        denominator = torch.tensor([2.0, 1.0], dtype=torch.float64)
        torch.testing.assert_close(control, (risks - expected) / denominator)
        torch.testing.assert_close(drift, (risks.detach() - torch.tensor([2.0, 0.05], dtype=torch.float64)) / denominator)
        torch.testing.assert_close(torch.autograd.grad(control.sum(), risks, retain_graph=True)[0],
                                   torch.autograd.grad(final.sum(), risks)[0], rtol=0, atol=0)
        assert report["fidelity_control_epoch"] == age
        assert report["fidelity_control_fraction"] == pytest.approx(fraction)
        if fraction == 1.0:
            assert control is final


def test_epoch_release_setpoint_moves_integral_only_and_failed_action_preserves_clock():
    policy = _epoch_policy()
    saved = policy.state_dict()
    saved["multipliers"] = [0.5, 0.5]
    policy.load_state_dict(saved)
    expected = torch.tensor([0.5, 0.5], dtype=torch.float64)
    for age in (0, 25, 50, 75, 100):
        policy.completed_updates = age * 4
        risks = torch.tensor(policy.reference.reference_risks, dtype=torch.float64)
        control, drift, _ = policy._control_values(risks, policy.reference.violations(risks))
        policy._commit_feedback(control, measured_drift=drift)
        expected = torch.clamp(expected + 3.0 * 0.0012 / 4 * control, min=0)
        assert policy._multipliers() == pytest.approx(expected.tolist())
        assert policy._pi_z.tolist() == [0.0, 0.0]

    model = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = copy.deepcopy(policy.state_dict())
    def fail(*args, **kwargs):
        raise RuntimeError("failed action")
    optimizer.step = fail
    output = model(torch.ones(1, 1, dtype=torch.float64)).reshape(-1)
    with pytest.raises(RuntimeError, match="failed action"):
        policy.update(model, optimizer, output.square().sum(), output.square(), None)
    assert _equal(before, policy.state_dict())


def test_new_release_equals_legacy_release_at_equal_horizon_and_keeps_old_checkpoint_format():
    legacy, explicit = _policy(warmup_epochs=100), _epoch_policy(warmup=50)
    model_legacy = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    model_explicit = copy.deepcopy(model_legacy)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.003)
                  for model in (model_legacy, model_explicit)]
    for _ in range(5):
        for policy, model, optimizer in zip((legacy, explicit), (model_legacy, model_explicit), optimizers):
            output = model(torch.ones(1, 1, dtype=torch.float64)).reshape(-1)
            policy.update(model, optimizer, output.square().sum(),
                          output.square() + torch.tensor([2.0, 0.05]), None)
        torch.testing.assert_close(model_legacy.weight, model_explicit.weight, atol=0, rtol=0)
        assert legacy._multipliers() == explicit._multipliers()
        torch.testing.assert_close(legacy._pi_z, explicit._pi_z, atol=0, rtol=0)
    assert legacy.state_dict()["epoch_calibrated_pi"]["control_schedule"] == {
        "kind": "lr_warmup_smoothstep", "warmup_epochs": 100.0}
    assert explicit.state_dict()["epoch_calibrated_pi"]["control_schedule"] == {
        "kind": "epoch_smoothstep", "release_epochs": 100.0}
    static = _policy(False)
    assert "control_schedule" not in static.state_dict()["epoch_calibrated_pi"]
    _policy(False).load_state_dict(static.state_dict())
    _policy(warmup_epochs=100).load_state_dict(legacy.state_dict())


@pytest.mark.parametrize("horizon", [None, 0, -1, True, float("nan"), float("inf"), "100", 10**1000])
def test_epoch_release_rejects_invalid_horizons_in_config_and_policy(horizon):
    config = _epoch_config()
    config["optimization"]["multitask"]["external_policy"]["lagrangian"]["control_release_epochs"] = horizon
    with pytest.raises(ValueError, match="control_release_epochs"):
        validate_config(config)
    with pytest.raises(ValueError, match="control_release_epochs"):
        _epoch_policy(horizon)


def test_epoch_release_requires_explicit_horizon_and_rejects_unused_horizon():
    config = _epoch_config()
    lagrangian = config["optimization"]["multitask"]["external_policy"]["lagrangian"]
    lagrangian.pop("control_release_epochs")
    with pytest.raises(ValueError, match="control_release_epochs"):
        validate_config(config)
    with pytest.raises(ValueError, match="control_release_epochs"):
        ExternalPolicy(config["optimization"]["multitask"]["external_policy"], _reference(), "cpu")
    for name in (None, "lr_warmup_smoothstep"):
        config = _epoch_config()
        lagrangian = config["optimization"]["multitask"]["external_policy"]["lagrangian"]
        if name is None:
            lagrangian.pop("control_schedule")
        else:
            lagrangian["control_schedule"] = name
        with pytest.raises(ValueError, match="control_release_epochs"):
            validate_config(config)
        with pytest.raises(ValueError, match="control_release_epochs"):
            ExternalPolicy(config["optimization"]["multitask"]["external_policy"], _reference(), "cpu")


def test_epoch_release_validates_without_lr_warmup_and_requires_member_mse_and_pi():
    config = _epoch_config()
    config["optimization"].pop("lr_warmup")
    validate_config(config)
    config["optimization"]["multitask"]["fidelity_budget"]["metric"] = "endpoint_mse_model_units"
    with pytest.raises(ValueError, match="physical_member_mse"):
        validate_config(config)
    config = _epoch_config()
    config["optimization"]["multitask"]["external_policy"]["lagrangian"].pop("epoch_calibrated_pi")
    with pytest.raises(ValueError, match="epoch_calibrated_pi"):
        validate_config(config)


@pytest.mark.parametrize("mutation", ["kind", "horizon", "filter", "epoch", "fields", "steps"])
def test_epoch_release_recovery_rejects_scientific_or_clock_mismatch(mutation):
    policy = _epoch_policy()
    saved = copy.deepcopy(policy.state_dict())
    pi = saved["epoch_calibrated_pi"]
    if mutation == "kind": pi["control_schedule"]["kind"] = "lr_warmup_smoothstep"
    elif mutation == "horizon": pi["control_schedule"]["release_epochs"] = 50.0
    elif mutation == "filter": pi["filter_kind"] = "constraint_error"
    elif mutation == "epoch": pi["epoch"] = 0.25
    elif mutation == "fields": pi["field_names"].reverse()
    else: saved["settings"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"] = 12
    with pytest.raises(ValueError, match="scheduled PI|epoch clock|active settings"):
        policy.load_state_dict(saved)


def test_epoch_release_recovery_accepts_equivalent_checkpoint_key_order():
    policy = _epoch_policy()
    saved = copy.deepcopy(policy.state_dict())
    saved["settings"]["lagrangian"] = dict(reversed(list(saved["settings"]["lagrangian"].items())))
    saved["epoch_calibrated_pi"]["control_schedule"] = dict(
        reversed(list(saved["epoch_calibrated_pi"]["control_schedule"].items()))
    )
    policy.load_state_dict(saved)


@pytest.mark.parametrize("boundary", [50, 100, 500])
@pytest.mark.parametrize("split_actions", [7, 9])
def test_combined_schedules_fresh_process_save_reload_and_append(tmp_path, boundary, split_actions):
    """Shift only the fixture clock; exercise real saves on each side of both transitions."""
    worker = Path(__file__).parent / "helpers/progressive_fidelity_resume_worker.py"
    for name, mode in (("continuous", "continuous"), ("resumed", "partial")):
        subprocess.run([sys.executable, str(worker), str(tmp_path / name), mode,
                        str(boundary), str(split_actions)], check=True, capture_output=True, text=True)
    paused = torch.load(tmp_path / "resumed/checkpoint.pt", weights_only=False)
    assert paused["policy"]["epoch_calibrated_pi"]["epoch"] == boundary + (split_actions - 8) / 4
    assert paused["monitor"]["step"] == split_actions
    assert paused["monitor"]["batch_count"] == split_actions % 4
    subprocess.run([sys.executable, str(worker), str(tmp_path / "resumed"), "resume",
                    str(boundary), str(split_actions)], check=True, capture_output=True, text=True)
    continuous, resumed = [torch.load(tmp_path / name / "checkpoint.pt", weights_only=False)
                           for name in ("continuous", "resumed")]
    for key in ("model", "optimizer", "policy", "monitor", "python", "torch"):
        assert _equal(continuous[key], resumed[key]), key
    assert np.array_equal(continuous["numpy"][1], resumed["numpy"][1])
    assert continuous["numpy"][0] == resumed["numpy"][0]
    assert continuous["numpy"][2:] == resumed["numpy"][2:]
    assert resumed["policy"]["epoch_calibrated_pi"]["epoch"] == boundary + 1
    for name in ("logs/recording_definitions.json", "logs/history.jsonl"):
        assert (tmp_path / "continuous" / name).read_bytes() == (tmp_path / "resumed" / name).read_bytes()
    definitions = json.loads((tmp_path / "resumed/logs/recording_definitions.json").read_text())
    assert definitions["loss_component_accumulation_order"] == ["state", "scale", "shape"]
    assert all(set(column) == {"name", "type", "units", "meaning"} for column in definitions["columns"])
    assert {"shape_ph_score", "shape_location_score", "shape_effective_location_coefficient",
            "fidelity_control_epoch"} <= {column["name"] for column in definitions["columns"]}
    history = [json.loads(line) for line in (tmp_path / "resumed/logs/history.jsonl").read_text().splitlines()]
    assert all(row["shape_ph_score"] == pytest.approx(row["shape_ph_attraction"] - row["shape_ph_separation"])
               for row in history)
    assert all(row["shape_location_score"] == pytest.approx(row["shape_location_attraction"] - row["shape_location_separation"])
               for row in history)
    assert all(row["coherence_family/shape_loss"] == pytest.approx(
        row["shape_ph_weighted_score"] + row["shape_location_weighted_score"]) for row in history)
    assert all(row["shape_effective_location_coefficient"] == pytest.approx(
        0.2 * row["fidelity_control_fraction"]) for row in history)
