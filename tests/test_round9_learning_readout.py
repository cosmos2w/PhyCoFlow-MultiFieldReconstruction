"""Cached Round 9 summaries retain field, score and epoch semantics."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.analysis import car_round9_learning_readout as readout
from scripts.posttraining import assess_car_round9 as assessment


def test_trailing_window_is_causal_and_keeps_available_prefix():
    assert readout._trailing([1., 2., 3., 4.], window=2) == [1., 1.5, 2.5, 3.5]


def test_fixed_probe_contrast_uses_only_common_ages_and_keeps_observed_peaks(tmp_path):
    import json
    fields = ["one", "two"]
    binding = {"sample_ids": [f"condition_{i}" for i in range(64)], "field_order": fields}
    paths = []
    for arm, age, ratios in (("ProgressiveBudget_BaseShape", 25, [1.3, 1.0]),
                             ("ProgressiveBudget_BaseShape", 50, [1.6, 1.0]),
                             ("ProgressiveBudget_BaseShape", 75, [1.5, 1.0]),
                             ("ProgressiveBudget_BaseShape", 100, [1.2, 1.0]),
                             ("StaticBudget_BaseShape", 100, [1.1, 1.2])):
        path = tmp_path / f"{arm}_{age}.json"
        def risk(values):
            return {"member_mse_model_units": [values] * 64,
                    "mean_output_mse_model_units": [[value - 0.1 for value in values]] * 64,
                    "unbiased_member_variance_model_units": [[0.2, 0.2]] * 64}
        path.write_text(json.dumps({"schema": "car_round9_train64_field_probe_v1", "status": "completed",
            "test_locked": True, "members": 2, "binding": binding, "reporting_epoch": age,
            "checkpoint_sha256": "digest", "comparison": {"child_over_source": ratios},
            "SOURCE": risk([1.0, 1.0]), "child": risk(ratios)}))
        paths.append((arm, path))
    result = readout.probe_summary(paths, fields)
    assert result["arms"]["ProgressiveBudget_BaseShape"]["peak_ratio"] == pytest.approx([1.6, 1.0])
    assert len(result["common_age_comparisons"]) == 1
    comparison = result["common_age_comparisons"][0]
    assert comparison["common_ages"] == [0, 100]
    assert comparison["areas"]["positive_drift"]["left"] == pytest.approx([10.0, 0.0])
    assert comparison["areas"]["positive_drift"]["right"] == pytest.approx([5.0, 10.0])
    assert comparison["areas"]["positive_drift"]["left_minus_right"] == pytest.approx([5.0, -10.0])
    for interval in comparison["areas"]["positive_drift"]["paired_interval_95"]:
        assert interval == pytest.approx([5.0, -10.0])
    assert "does not establish transient peaks" in comparison["scope"]


def test_online_area_uses_saved_changing_draw_epochs():
    history = {"raw_epochs": [{"epoch": age, "online_source_ratio": [ratio]}
                              for age, ratio in ((1, 1.3), (2, 1.1), (3, 0.9))]}
    result = readout.online_early_area({"ProgressiveBudget_BaseShape": history})["ProgressiveBudget_BaseShape"]
    assert result["epochs"] == [1, 3]
    assert result["positive_drift_auc"] == pytest.approx([0.25])
    assert result["final_budget_violation_auc"] == pytest.approx([0.1])
    assert "not a fixed or paired panel" in result["scope"]


def test_inclusive_gpu_ledger_keeps_historical_prefix_and_cpu_scopes_separate(tmp_path):
    import json
    campaign, prior = tmp_path / "round_9", tmp_path / "round_8"
    (campaign / "operations").mkdir(parents=True)
    (campaign / "configs").mkdir()
    (prior / "operations").mkdir(parents=True)
    (campaign / "operations/gpu_ledger.json").write_text(json.dumps({"active": {}, "closed": [
        {"seconds": 40, "phase": "learning", "status": "completed"},
        {"seconds": 2, "phase": "preparation", "status": "failed"},
        {"seconds": 100, "phase": "preparation", "status": "launcher_closure_reconciled", "label": "qualified",
         "cost_lower_bound_seconds": 40, "cost_upper_bound_seconds": 100, "cost_basis": "conservative charge"}]}))
    (prior / "operations/gpu_ledger.json").write_text(json.dumps({"active": {}, "closed": [
        {"token": "base", "seconds": 10}, {"token": "spatial", "seconds": 20},
        {"token": "other", "seconds": 5}]}))
    arms = {}
    for arm, token in (("StaticBudget_BaseShape", "base"), ("StaticBudget_SpatialShape", "spatial")):
        result = prior / f"{arm}.json"
        result.write_text(json.dumps({"lease_token": token}))
        arms[arm] = {"parent_result": readout.ref(result)}
    (campaign / "configs/run_matrix.json").write_text(json.dumps({"arms": arms}))
    paths = []
    for index, inside in enumerate((True, None)):
        path = campaign / f"score_{index}.json"
        path.write_text(json.dumps({"schema": "car_round9_validation_assessment_v1",
                                    "cpu_seconds": 12, "cpu_inside_gpu_lease": inside}))
        paths.append(path)
    cost = readout.cost_summary(campaign, paths)
    assert cost["gpu_occupied_seconds_closed"] is None
    assert cost["gpu_charged_seconds_closed"] == 142
    assert cost["gpu_measured_exact_seconds_closed"] == 42
    assert cost["gpu_occupation_lower_bound_seconds_closed"] == 82
    assert cost["gpu_occupation_upper_bound_seconds_closed"] == 142
    assert cost["historical_round8_gpu_seconds_closed"] == 35
    assert cost["round8_and_round9_gpu_seconds_closed"] is None
    assert cost["round8_and_round9_gpu_charged_seconds_closed"] == 177
    assert cost["round8_and_round9_gpu_occupation_lower_bound_seconds_closed"] == 117
    assert cost["round8_and_round9_gpu_occupation_upper_bound_seconds_closed"] == 177
    assert cost["failed_job_charged_seconds"] == 2
    assert cost["gpu_bounded_leases"][0]["status"] == "launcher_closure_reconciled"
    assert cost["historical_control_prefix_gpu_seconds"] == {"StaticBudget_BaseShape": 10,
                                                               "StaticBudget_SpatialShape": 20}
    assert cost["cpu_scoring_seconds_known"] == 24
    assert cost["cpu_work_inside_gpu_lease_seconds"] == 12
    assert cost["cpu_attribution_unknown_count"] == 1
    assert cost["status"] == "costs_incomplete"
    from scripts.analysis import report_car_round9
    data = {"engineering": {"qualifications": [], "round8_executor_benchmark": None},
            "validation": {"field_order": ["one"]}, "endpoints": [], "histories": {},
            "train64": {"arms": {}, "common_age_comparisons": []}, "online_early_area": {},
            "cost": cost, "tasks": []}
    report = report_car_round9.report_text(data, [f"figure_{index}.pdf" for index in range(5)])
    assert "occupation is bounded" in report
    assert "40–100 seconds of GPU occupation; 100 seconds charged" in report
    assert "does not by itself indicate a scientific failure" in report
    report_car_round9.training_figure(data, tmp_path / "cost.pdf")
    assert (tmp_path / "cost.pdf").read_bytes().startswith(b"%PDF")


def test_stopped_trajectory_reuses_hash_bound_completed_stages(tmp_path):
    import json
    campaign = tmp_path / "campaign"
    folder = campaign / "operations/trajectories/ProgressiveBudget_BaseShape"
    folder.mkdir(parents=True)
    arm = "ProgressiveBudget_BaseShape"
    assessment, probe = tmp_path / "assessment.json", tmp_path / "probe.json"
    assessment.write_text(json.dumps({"arm": arm, "epoch": 100}))
    probe.write_text(json.dumps({"reporting_epoch": 100}))
    milestone = {"assessment": readout.ref(assessment), "probe": readout.ref(probe)}
    trajectory = {"schema": "car_round9_trajectory_v2", "status": "completed", "arm": arm,
                  "test_locked": True, "milestones": {"100": milestone}}
    first, second = folder / "first.json", folder / "continuation.json"
    for path in (first, second):
        path.write_text(json.dumps(trajectory))
    assessments, probes, tasks = readout.trajectory_inputs([first, second], campaign)
    assert assessments == [assessment]
    assert probes == [(arm, probe)]
    assert tasks == []
    assessment.write_text(json.dumps({"arm": arm, "epoch": 200}))
    with pytest.raises(ValueError, match="hash mismatch"):
        readout.trajectory_inputs([first], campaign)


def test_actual_age100_cached_controls_and_reconstructed_action_means(tmp_path, monkeypatch):
    campaign = Path("cases/turbulent_combustion/runs/coherence_adaptive_repair/round_9")
    if not campaign.exists():
        pytest.skip("optional local campaign evidence unavailable")
    def scratch_attempt(_campaign, destination):
        destination.mkdir()
        return destination
    monkeypatch.setattr(assessment, "_attempt", scratch_attempt)
    receipts = []
    for arm in ("StaticBudget_BaseShape", "StaticBudget_SpatialShape"):
        attempt = tmp_path / arm
        assessment.reuse_control(SimpleNamespace(campaign=campaign, arm=arm, attempt=attempt))
        receipts.append(attempt / "reused_control.json")
    result = readout.build(receipts, campaign=tmp_path)
    assert len(result["validation"]["sample_ids"]) == 100
    assert result["validation"]["bootstrap"]["replicates"] == 2000
    assert len(result["endpoints"]) == 2 and len(result["comparisons"]) == 1
    assert result["comparisons"][0]["kind"] == "spatial_minus_base"
    assert result["engineering"]["round8_executor_benchmark"]["means"]["complete_epoch_seconds"]["reduction_fraction"] > 0
    assert result["endpoints"][0]["metrics"]["relation_context"]["scale"]["rho_absolute_error_mean_member"]
    for history in result["histories"].values():
        assert len(history["raw_epochs"]) == 100
        assert history["objective_condition_visits"] == 100 * 12 * 64
        assert len(history["trailing_50_epochs"]["control_violation"]) == 100
        saved = readout.jsonl(readout.checked_ref(history["history"]))
        reference = np.asarray(history["reference_member_mse"])
        for raw, original in zip(history["raw_epochs"], saved, strict=True):
            assert np.mean(raw["online_member_mse"]) == pytest.approx(original["data_loss"], rel=1e-6, abs=1e-10)
            np.testing.assert_allclose(raw["final_violation"], raw["control_violation"])
            assert np.isfinite(np.asarray(raw["online_source_ratio"]) / reference * reference).all()
    import json
    from scripts.analysis import report_car_round9
    from phycoflow_reconstruction.training.run_store import file_sha256
    source = tmp_path / "cached_readout.json"
    source.write_text(json.dumps(result, allow_nan=False))
    report = report_car_round9.render(source, tmp_path / "report")
    assert report.is_file()
    figures = sorted((report.parent / "figures").iterdir())
    assert len(figures) == 5 and all(path.suffix == ".pdf" for path in figures)
    assert "reused development VALIDATION" in report.read_text()
    index = json.loads((report.parent / "evidence_index.json").read_text())
    for entry in index["figures"]:
        assert not Path(entry["path"]).is_absolute()
        assert file_sha256(report.parent / entry["path"]) == entry["sha256"]
    import subprocess
    physical = report.parent / "figures/physical_examples.pdf"
    info = subprocess.check_output(["pdfinfo", str(physical)], text=True)
    assert any(line.split() == ["Pages:", "2"] for line in info.splitlines())
    pages = subprocess.check_output(["pdftotext", "-layout", str(physical), "-"], text=True).split("\f")
    assert len(pages) >= 2 and all("RMSE" in page for page in pages[:2])
    morphology_info = subprocess.check_output(["pdfinfo", str(report.parent / "figures/morphology.pdf")], text=True)
    assert any(line.split() == ["Pages:", "2"] for line in morphology_info.splitlines())
