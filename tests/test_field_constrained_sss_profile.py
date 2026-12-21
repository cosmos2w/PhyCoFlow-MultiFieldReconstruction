"""Portable selected policy uses the real reporting clock and explicit PI gains."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from helpers.coherence import _post_config

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.training.update_budget import resolve_external_policy_settings

ROOT = Path(__file__).resolve().parents[1]


def _configuration(tmp_path):
    config = deep_merge(
        _post_config(tmp_path / "fixture.h5", tmp_path / "source"),
        load_config(ROOT / "configs/defaults/field_constrained_sss.yaml"),
    )
    config["evaluation"]["preview"] = {"enabled": False}
    config["evaluation"]["query_points"] = config["coherence"]["compute_budget"]["point_count"]
    return config


@pytest.mark.parametrize("epochs,batch_size,length,clock", [(100, 16, 103, 7), (500, 4, 17, 5)])
def test_portable_policy_derives_only_the_update_clock(tmp_path, epochs, batch_size, length, clock):
    config = _configuration(tmp_path)
    config["optimization"].update(epochs=epochs, batch_size=batch_size)
    validate_config(config)
    assert config["checkpointing"]["selection_metric"] == "reconstruction_mse"
    original = deepcopy(config)
    resolved = resolve_external_policy_settings(config, length)
    lagrangian = resolved["lagrangian"]
    pi = lagrangian["epoch_calibrated_pi"]
    assert pi == {"gamma": 34.86301518854516, "tau_epochs": 1.0,
                  "horizon_epochs": 10.0, "steps_per_epoch": clock}
    assert config == original
    multitask = config["optimization"]["multitask"]
    assert multitask["fidelity_budget"]["metric"] == "physical_member_mse_model_units"
    assert multitask["fidelity_budget"]["relative_increase"] == 0.03
    assert lagrangian["control_reference"] == "paired_source"
    assert lagrangian["control_schedule"] == "epoch_smoothstep"
    assert lagrangian["control_allowance_fraction"] == 0.75
    assert lagrangian["control_release_epochs"] == 250
    assert config["optimization"]["lr"] == 2e-6
    assert config["optimization"]["lr_warmup"] == {"enabled": True, "start_lr": 2e-7, "epochs": 50}
    assert "fast_lagrangian" not in config["optimization"]


def test_explicit_reporting_clock_stays_strict_and_preserves_response_horizon(tmp_path):
    config = _configuration(tmp_path)
    config["optimization"].update(epochs=500, steps_per_epoch=9, sampling="full_pass")
    pi = config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]
    pi["steps_per_epoch"] = 9
    assert resolve_external_policy_settings(config, 101)["lagrangian"]["epoch_calibrated_pi"] == pi
    pi["steps_per_epoch"] = 12
    with pytest.raises(ValueError, match="differs from resolved reporting clock"):
        resolve_external_policy_settings(config, 101)


@pytest.mark.parametrize("clock", [True, 0, -1, 1.5, "12", None])
def test_supplied_pi_clock_must_remain_a_positive_integer(tmp_path, clock):
    config = _configuration(tmp_path)
    config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"] = clock
    with pytest.raises((TypeError, ValueError), match="steps_per_epoch"):
        validate_config(config)


def test_pi_response_horizon_remains_required(tmp_path):
    config = _configuration(tmp_path)
    del config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["horizon_epochs"]
    with pytest.raises(ValueError, match="requires gamma, tau_epochs and horizon_epochs"):
        validate_config(config)


def test_fork_recording_names_its_actual_parent_clock(tmp_path, monkeypatch):
    from phycoflow_reconstruction.training.monitoring import TrainingMonitor

    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump({
        "coherence": {"scalable_anchored_coherence": {"common_prefit": {"path": "unused"}}}
    }))
    monkeypatch.setattr(TrainingMonitor, "_plot", lambda self: None)
    monitor = TrainingMonitor(tmp_path, start_step=32, final_step=36, configured_steps=36,
                              steps_per_epoch=4, origin_step=32, description="fork", enabled=False)
    for step in range(33, 37):
        monitor.record({"step": step, "coherence_loss": 1.0})
    monitor.close()
    columns = {column["name"]: column for column in json.loads(
        (tmp_path / "logs/recording_definitions.json").read_text())["columns"]}
    assert "32 accepted parent updates" in columns["step"]["meaning"]
    assert "8 parent epochs" in columns["absolute_epoch"]["meaning"]
    row = json.loads((tmp_path / "logs/history.jsonl").read_text())
    assert (row["step"], row["epoch"], row["absolute_epoch"]) == (36, 1, 9)
