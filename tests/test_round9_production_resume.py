"""Scientific comparisons in the bounded production recovery qualification."""
import json
from copy import deepcopy

import pytest
import torch

from scripts.qualification.car_round9_production_resume import (
    compare_components, compare_observational_noninterference,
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
