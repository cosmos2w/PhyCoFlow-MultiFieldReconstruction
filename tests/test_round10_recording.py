"""Typed component journals retain raw observations across a changing mixture."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from phycoflow_reconstruction.training.score_component_recording import ScoreComponentRecorder


def result(age=0., fraction=0., *, explicit=True):
    ph = {"attraction": torch.tensor(4.), "separation": torch.tensor(1.), "score": torch.tensor(3.)}
    loc = {"attraction": torch.tensor(.8), "separation": torch.tensor(.2), "score": torch.tensor(.6)}
    family = {"weight": 2., "calibration_scale": 3., "family_inclusion_probability": .5,
                  "score_breakdown": {"shape.self.ph": ph,
                                   "shape.self.position": {key: value * fraction for key, value in loc.items()}}}
    if explicit:
        family.update(raw_score_breakdown={"shape.self.ph": ph, "shape.self.position": loc},
                      shape_mixture={"version": "ph_location_epoch_smoothstep_v1", "ph_coefficient": 1.,
                                         "location_coefficient": .125, "effective_location_coefficient": .125 * fraction,
                                         "reporting_epoch": age, "ramp_fraction": fraction, "location_unit": .2})
    return SimpleNamespace(diagnostics={"families": {"topology": family}})


def test_raw_scores_and_typed_append_survive_zero_and_positive_weights(tmp_path):
    (tmp_path / "logs").mkdir()
    recorder = ScoreComponentRecorder(tmp_path, start_step=0, steps_per_epoch=12)
    before = torch.random.get_rng_state()
    recorder.record(result(), step=1)
    definitions = json.loads(recorder.definitions_path.read_text())
    assert definitions["schema"] == "score_component_recording_v2"
    assert definitions["accumulation_order"] == [column["name"] for column in definitions["columns"]]
    assert all(column["dtype"] == "float64" and column["units"] and column["meaning"]
               for column in definitions["columns"])
    # JSON key order is formatting; the saved list owns column order.
    recorder.definitions_path.write_text(json.dumps(definitions, sort_keys=True))
    resumed = ScoreComponentRecorder(tmp_path, start_step=1, steps_per_epoch=12)
    resumed.record(result(1/12, .5), step=2)
    rows = [json.loads(line)["values"] for line in resumed.path.read_text().splitlines()]
    for values in rows:
        assert values["shape.self.position/score/normalized_observer_units"] == pytest.approx(3.)
        assert values["shape.self.ph/score/weighted_contribution"] == 36.
        for unit in ("raw_observer_units", "normalized_observer_units", "family_units", "weighted_contribution"):
            prefix = "shape.self.position"
            assert values[f"{prefix}/attraction/{unit}"] - values[f"{prefix}/separation/{unit}"] == pytest.approx(values[f"{prefix}/score/{unit}"])
    assert rows[0]["shape.self.position/score/weighted_contribution"] == 0.
    assert rows[1]["shape.self.position/score/weighted_contribution"] == pytest.approx(3.6)
    assert rows[1]["shape_mixture/effective_location_coefficient"] == .0625
    assert torch.equal(before, torch.random.get_rng_state())


def test_legacy_columns_remain_v1_and_semantic_change_is_explicit(tmp_path):
    (tmp_path / "logs").mkdir()
    recorder = ScoreComponentRecorder(tmp_path, start_step=0, steps_per_epoch=12)
    recorder.record(result(explicit=False), step=1)
    definitions = deepcopy(recorder.definitions)
    assert definitions["schema"] == "score_component_recording_v1"
    assert not any("raw_observer" in column["name"] for column in definitions["columns"])
    with pytest.raises(ValueError, match="added=.*raw_observer.*semantic_changes"):
        recorder.record(result(), step=2)
    assert recorder.definitions == definitions
    assert len(recorder.path.read_text().splitlines()) == 1
