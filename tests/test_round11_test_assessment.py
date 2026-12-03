"""Affected TEST admission, pooled-RMSE and truthful failure-receipt contracts."""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "scripts/posttraining/assess_car_round11_test.py"
_spec = importlib.util.spec_from_file_location("round11_fixed_test", _path)
adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapter)


@pytest.mark.parametrize("change", ["split", "members", "selection", "rmse_guard"])
def test_scope_refused_before_scientific_imports(tmp_path, monkeypatch, change):
    campaign = tmp_path / "campaign"
    folder = campaign / "operations/CoherencePriority_TEST100_v1"
    folder.mkdir(parents=True)
    value = {"schema": "car_round11_test100_authorization_v1", "status": "authorized",
                 "campaign_root": str(campaign), "scope": deepcopy(adapter.SCOPE),
                 "member_rmse_ratio_limit": 1.05}
    if change == "split": value["scope"]["split"] = "validation"
    elif change == "members": value["scope"]["members"] = 2
    elif change == "selection": value["scope"]["use_for_checkpoint_selection"] = True
    else: value["member_rmse_ratio_limit"] = 1.10
    path = folder / "authorization.json"
    path.write_text(json.dumps(value))
    def forbidden(*args, **kwargs):
        raise AssertionError("scientific/capsule import must follow amendment admission")
    monkeypatch.setattr(adapter.importlib.util, "spec_from_file_location", forbidden)
    with pytest.raises(ValueError, match="explicit fixed-last1500"):
        adapter.admit(campaign, path)


def test_panel_is_first_ten_percent_with_complete_separate_query_support():
    panel = {"split": "test", "population": 1000, "sample_indices": list(range(100)),
                 "sample_ids": [f"trajectory_000000:{i}" for i in range(9000, 9100)],
                 "sensor_count": 256, "members": {"ffm": 4, "senseiver": 1},
                 "native_points": 40300, "observer_points": 4096, "query_indices": list(range(4096))}
    assert adapter.panel_contract(panel) is panel
    wrong = deepcopy(panel)
    wrong["sample_indices"][-1] = 100
    with pytest.raises(ValueError, match="first-in-order TEST100"):
        adapter.panel_contract(wrong)


def moments(member, mean):
    return {"member_mse": [member], "ensemble_mean_mse": [mean],
                "unbiased_member_variance": [(member - mean) / .75]}


def test_guard_is_inclusive_root_of_pooled_member_mse_and_mean_is_separate():
    # The ensemble-mean RMSE worsens 50%, while the declared member guard is exact.
    source = [moments(.25, .1), moments(2.25, .3)]
    child = [moments(.25 * 1.1025, .225), moments(2.25 * 1.1025, .675)]
    assessment = {"field_order": ["T"], "field_units": ["unknown"],
                      "per_condition_fields": {"SOURCE": source, "candidate": child}}
    indices = np.asarray([[0, 1], [1, 0]])
    row = adapter.field_metrics(assessment, indices, indices)[0]
    assert row["SOURCE"]["member_rmse"] == pytest.approx(np.sqrt(1.25))
    assert row["SOURCE"]["member_rmse"] != pytest.approx(1.0)  # Not mean per-condition RMSE.
    assert row["member_mse_ratio"] == pytest.approx(1.1025)
    assert row["member_rmse_ratio"] == pytest.approx(1.05)
    assert row["member_rmse_point_pass"] is True
    assert row["ensemble_mean_rmse_ratio"] == pytest.approx(1.5)
    assert row["candidate"]["population_spread_rms"] ** 2 == pytest.approx(row["candidate"]["population_spread"])
    for item in child:
        item["member_mse"][0] += 1e-7
        item["unbiased_member_variance"][0] += 1e-7 / .75
    assert adapter.field_metrics(assessment, indices, indices)[0]["member_rmse_point_pass"] is False


def test_field_reduction_refuses_broken_member_mean_spread_identity():
    assessment = {"field_order": ["T"], "field_units": ["unknown"],
        "per_condition_fields": {"SOURCE": [moments(1, .5)], "candidate": [moments(1, .5)]}}
    assessment["per_condition_fields"]["candidate"][0]["unbiased_member_variance"] = [0.0]
    indices = np.asarray([[0], [0]])
    with pytest.raises(ValueError, match="member/mean/spread"):
        adapter.field_metrics(assessment, indices, indices)


def test_failed_test_receipts_are_truthful_idempotent_and_do_not_touch_history(tmp_path):
    fresh = tmp_path / "fresh_test"
    fresh.mkdir()
    receipt = fresh / "receipt.json"
    receipt.write_text(json.dumps({"status": "failed", "split": "test", "test_locked": True}))
    result = fresh / "assessment.json"
    result.write_text(json.dumps({"split": "test", "test_locked": True, "selection_use": "training diagnostic"}))
    incomplete = fresh / "partial.json"
    incomplete.write_text('{"unfinished":')
    old = tmp_path / "historical.json"
    old.write_text('{"test_locked":true}\n')
    original = old.read_bytes()
    authorization = {"path": "authorized_test.json", "sha256": "a" * 64}
    adapter.truthful_outputs(fresh, authorization)
    assert json.loads(receipt.read_text())["test_locked"] is False
    assert json.loads(result.read_text())["test_authorization"] == authorization
    assert "no checkpoint selection" in json.loads(result.read_text())["selection_use"]
    first = {p.name: p.read_bytes() for p in fresh.iterdir()}
    adapter.truthful_outputs(fresh, authorization)
    assert first == {p.name: p.read_bytes() for p in fresh.iterdir()}
    assert old.read_bytes() == original
