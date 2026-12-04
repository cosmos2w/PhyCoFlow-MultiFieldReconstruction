"""Scientific comparisons in the bounded production recovery qualification."""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from scripts.qualification import car_round9_production_resume as qualification
from scripts.qualification.car_round9_production_resume import (
    compare_components,
    compare_observational_noninterference,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def _component_fixture(run):
    names = ["shape/attraction/family_units", "shape/separation/family_units", "shape/score/family_units"]
    columns = [{"name": name, "dtype": "float64", "units": "distance", "meaning": name} for name in names]
    definition = {"schema": "score_component_recording_v1", "start_step": 0, "steps_per_epoch": 2,
                  "columns": columns, "accumulation_order": names, "semantics": "S=A-R"}
    action_rows = [{"step": step, "epoch": step / 2, "values": dict(zip(names, [2.0, 0.5, 1.5]))}
                   for step in range(1, 5)]
    _write_json(run / "logs/score_component_recording_definitions.json", definition)
    _write_rows(run / "logs/score_components.jsonl", action_rows)
    return definition, action_rows


def test_component_comparison_checks_scientific_values_and_order(tmp_path):
    first, second = tmp_path / "continuous", tmp_path / "resumed"
    _component_fixture(first)
    definition, actions = _component_fixture(second)
    assert compare_components(first, second, steps_per_epoch=2)["action_count"] == 4
    actions[2]["values"]["shape/score/family_units"] += 0.1
    _write_rows(second / "logs/score_components.jsonl", actions)
    with pytest.raises(ValueError, match="differs after fresh-process recovery"):
        compare_components(first, second, steps_per_epoch=2)
    actions[2]["values"]["shape/score/family_units"] -= 0.1
    _write_rows(second / "logs/score_components.jsonl", actions)
    definition["accumulation_order"] = list(reversed(definition["accumulation_order"]))
    _write_json(second / "logs/score_component_recording_definitions.json", definition)
    with pytest.raises(ValueError, match="ordered typed"):
        compare_components(first, second, steps_per_epoch=2)


def test_capture_noninterference_checks_model_and_pi_state(tmp_path):
    captured, plain = tmp_path / "captured", tmp_path / "plain"
    checkpoint = {"global_step": 2, "model": {"weights": torch.tensor([1.0])},
                  "optimizer": {"moment": torch.tensor([0.2])},
                  "external_policy": {"completed_updates": 2, "multipliers": [0.1],
                                      "epoch_calibrated_pi": {"z": [0.03], "epoch": 1.0}},
                  "rng_state": {"torch_cpu": torch.tensor([2, 3])}}
    for run in (captured, plain):
        (run / "checkpoints").mkdir(parents=True)
        torch.save(checkpoint, run / "checkpoints/last.pt")
        _write_json(run / "logs/recording_definitions.json", {"columns": [{"name": "field_violation", "units": "normalized"}]})
        _write_rows(run / "logs/history.jsonl", [{"step": 2, "field_violation": {"field": 0.1}}])
        _write_rows(run / "logs/epoch_calibrated_pi_updates.jsonl", [{"step": 1}, {"step": 2}])
        _write_rows(run / "metrics/training_coupling.jsonl", [{"step": 1}, {"step": 2}])
    _component_fixture(captured)
    assert compare_observational_noninterference(captured, plain, steps_per_epoch=2)["status"] == "matched"
    changed = deepcopy(checkpoint)
    changed["external_policy"]["epoch_calibrated_pi"]["z"] = [0.06]
    torch.save(changed, plain / "checkpoints/last.pt")
    with pytest.raises(ValueError, match="changed scientific state"):
        compare_observational_noninterference(captured, plain, steps_per_epoch=2)


@pytest.fixture
def production_recipe(monkeypatch):
    from phycoflow_reconstruction.config import validate as validator

    monkeypatch.setattr(validator, "validate_config", lambda config: None)
    return {"optimization": {"epochs": 5000, "batch_size": 64, "multitask": {
        "fidelity_budget": {"metric": "physical_member_mse_model_units", "relative_increase": 0.1,
                            "absolute_allowance": 0.0, "rotating_complement": {}},
        "coherence_aggregation": {"method": "torchjd_config", "family_vjp": "factored"},
        "external_policy": {"lagrangian": {"epoch_calibrated_pi": {"steps_per_epoch": 12},
                                           "control_schedule": "lr_warmup_smoothstep"}}}},
        "coherence": {"compute_budget": {"batch_size": 64}, "families": {
            "global_distribution": {"conditional_draws": 2},
            "multiscale_spectrum": {"objective": {"conditional_draws": 2}}}}}


def test_recipe_requires_the_explicit_budget_mode(production_recipe):
    scheduled = production_recipe
    static = deepcopy(scheduled)
    lagrangian = static["optimization"]["multitask"]["external_policy"]["lagrangian"]
    del lagrangian["control_schedule"]
    qualification.validate_recipe(scheduled)
    qualification.validate_recipe(scheduled, "progressive")
    qualification.validate_recipe(static, "static")
    with pytest.raises(ValueError, match="progressive qualification requires"):
        qualification.validate_recipe(static)
    with pytest.raises(ValueError, match="control_schedule to be absent"):
        qualification.validate_recipe(scheduled, "static")
    lagrangian["control_schedule"] = None
    with pytest.raises(ValueError, match="control_schedule to be absent"):
        qualification.validate_recipe(static, "static")
    with pytest.raises(ValueError, match="budget mode must"):
        qualification.validate_recipe(static, "other")


@pytest.mark.parametrize("mode", ["progressive", "static"])
@pytest.mark.parametrize("violation", ["batch", "draws", "budget", "pi", "factored"])
def test_shared_production_contract_remains_required(production_recipe, mode, violation):
    config = production_recipe
    multitask = config["optimization"]["multitask"]
    lagrangian = multitask["external_policy"]["lagrangian"]
    if mode == "static":
        del lagrangian["control_schedule"]
    if violation == "batch":
        config["optimization"]["batch_size"] = 32
    elif violation == "draws":
        config["coherence"]["families"]["multiscale_spectrum"]["objective"]["conditional_draws"] = 1
    elif violation == "budget":
        multitask["fidelity_budget"]["relative_increase"] = 0.2
    elif violation == "pi":
        del lagrangian["epoch_calibrated_pi"]
    else:
        multitask["coherence_aggregation"]["family_vjp"] = "separate"
    with pytest.raises(ValueError, match="production qualification requires"):
        qualification.validate_recipe(config, mode)


@pytest.mark.parametrize("mode", ["progressive", "static"])
def test_orchestration_forwards_mode_and_records_declared_horizon(tmp_path, monkeypatch, production_recipe, mode):
    config = production_recipe
    if mode == "static":
        del config["optimization"]["multitask"]["external_policy"]["lagrangian"]["control_schedule"]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "qualification"
    args = argparse.Namespace(config=config_path, output=output, name="SelectedRecipe", device="cpu", budget_mode=mode)
    monkeypatch.setenv("CAR_ROUND9_LEASE_TOKEN", "fixture")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        path = Path(command[command.index("--output") + 1])
        label = path.stem
        run = tmp_path / ("pause" if label == "resume" else label)
        _write_json(path, {"pid": len(commands), "run_dir": str(run)})

    monkeypatch.setattr(qualification.subprocess, "run", fake_run)
    monkeypatch.setattr(qualification, "compare_observational_noninterference", lambda *a, **kw: {"status": "matched"})
    monkeypatch.setattr(qualification, "compare_epoch_one", lambda *a, **kw: {"status": "matched"})
    monkeypatch.setattr(qualification, "compare_resume", lambda *a, **kw: {"state": "matched"})
    monkeypatch.setattr(qualification, "compare_components", lambda *a, **kw: {"status": "matched"})
    qualification.orchestrate(args)

    assert len(commands) == 4
    assert [command[command.index("--budget-mode") + 1] for command in commands] == [mode] * 4
    assert [int(command[command.index("--stop-action") + 1]) for command in commands] == [24, 12, 12, 24]
    assert ["--no-capture" in command for command in commands] == [False, False, True, False]
    assert ["--resume" in command for command in commands] == [False, False, False, True]
    saved = json.loads((output / "receipt.json").read_text())
    assert saved["budget_mode"] == mode and saved["declared_horizon_epochs"] == 5000
    assert saved["qualified"] and saved["completed_epoch_exposures"] == 5


@pytest.mark.parametrize("resumed", [False, True])
def test_static_worker_checks_selected_or_saved_recipe_without_training(tmp_path, monkeypatch, production_recipe, resumed):
    from phycoflow_reconstruction.training import post_training, run_store

    selected = production_recipe
    selected.update(runtime={"device": "cpu"}, output={"experiment_name": "original"})
    config_path = tmp_path / "selected.yaml"
    config_path.write_text(json.dumps(selected))
    static = deepcopy(selected)
    del static["optimization"]["multitask"]["external_policy"]["lagrangian"]["control_schedule"]
    resume = tmp_path / "saved_run" if resumed else None
    if resume:
        _write_json(resume / "resolved_config.yaml", static)
    else:
        config_path.write_text(json.dumps(static))
    run = tmp_path / "result_run"
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(post_training, "strict_post_training_algorithms", lambda config: False)
    monkeypatch.setattr(post_training, "run_post_training", lambda config, **kw: calls.append((config, kw)) or run)
    monkeypatch.setattr(run_store, "load_project_checkpoint", lambda path: {"global_step": 24})
    args = argparse.Namespace(config=config_path, resume=resume, budget_mode="static", device=None,
        name="SelectedRecipe", stop_action=24, no_capture=False, output=tmp_path / "worker.json")

    qualification.worker(args)

    actual, kwargs = calls[0]
    assert kwargs["resume"] == resume and kwargs["capture_score_components"] is True
    assert kwargs["budget_stop_requested"](24, run)
    if not resumed:
        assert actual["output"]["experiment_name"] == "coherence_adaptive_repair/round_9/runs/qualification/SelectedRecipe"
    saved = json.loads(args.output.read_text())
    assert saved["budget_mode"] == "static" and saved["declared_horizon_epochs"] == 5000


@pytest.mark.parametrize("arguments, expected", [([], "progressive"), (["--budget-mode", "static"], "static")])
def test_cli_budget_mode_default_and_selection(tmp_path, monkeypatch, arguments, expected):
    received = []
    monkeypatch.setattr(qualification, "orchestrate", lambda args: received.append(args.budget_mode))
    monkeypatch.setattr(sys, "argv", ["helper", "--config", str(tmp_path / "config.yaml"),
                                    "--output", str(tmp_path / "output"), "--name", "SelectedRecipe", *arguments])
    qualification.main()
    assert received == [expected]
