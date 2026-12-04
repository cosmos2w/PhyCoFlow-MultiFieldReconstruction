"""Cached Round 9 summaries retain field, score and epoch semantics."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.analysis import car_round9_learning_readout as readout
from scripts.posttraining import assess_car_round9 as assessment


def test_trailing_window_is_causal_and_keeps_available_prefix():
    assert readout._trailing([1., 2., 3., 4.], window=2) == [1., 1.5, 2.5, 3.5]


def test_fixed_probe_contrast_uses_only_common_ages_and_keeps_observed_peaks(tmp_path, monkeypatch):
    import json
    if hasattr(np, "trapezoid"):
        monkeypatch.delattr(np, "trapz", raising=False)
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


def test_online_area_uses_saved_changing_draw_epochs(monkeypatch):
    if hasattr(np, "trapezoid"):
        monkeypatch.delattr(np, "trapz", raising=False)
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


def test_quality_benchmark_observed_crossings_censoring_and_lower_bounds(tmp_path):
    import json
    decision = tmp_path / "startup_decision.json"
    decision.write_text(json.dumps({"schema": "car_round9_startup_decision_v1", "test_locked": True,
        "final_relative_allowance": 0.1, "time_to_quality_benchmarks": {
            "morphology": "all five point member ratios<=1.10, PH fair improves>=5%, directPH nonworsening",
            "broader_SSS": "morphology benchmark plus nonworsening State and complete expanded Scale fair scores; position reported separately"}}))

    def endpoint(arm, age, *, ratio=1.1, ph_direct=12., ph_fair=9.5, source_ph_fair=10.,
                 state_fair=3., scale_fair=4.):
        def triplet(attraction, score):
            return [attraction, attraction-score, score]
        return {"arm": arm, "epoch": age, "metrics": {
            "field": [{"member_ratio": ratio}] * 5,
            "families": {"PH Shape": {"source_mean": triplet(12., source_ph_fair),
                                       "candidate_mean": triplet(ph_direct, ph_fair)},
                         "State": {"source_mean": triplet(4., 3.), "candidate_mean": triplet(4., state_fair)},
                         "Complete expanded Scale": {"source_mean": triplet(5., 4.),
                                                     "candidate_mean": triplet(5., scale_fair)}}}}
    endpoints = [endpoint("Base", 100), endpoint("Base", 200, ph_direct=12.1, ph_fair=9.),
                 endpoint("Base", 300, state_fair=3.1),
                 endpoint("Spatial", 100, ratio=1.10001), endpoint("Spatial", 300, ph_fair=9.51),
                 endpoint("Single", 200), endpoint("Zero", 100, ph_fair=0., source_ph_fair=0.)]
    histories = {arm: {"complete_epoch_times": [{"epoch": 1, "wall_seconds": 10.},
                                                 {"epoch": 100, "wall_seconds": 20.},
                                                 {"epoch": 200, "wall_seconds": 30.},
                                                 {"epoch": 300, "wall_seconds": 40.}]}
                 for arm in ("Base", "Spatial", "Single", "Zero")}
    result = readout.quality_benchmarks(endpoints, histories, decision, [100, 200, 300, 400, 500])
    base = result["arms"]["Base"]["benchmarks"]
    assert base["morphology"]["qualifying_observed_ages"] == [100, 300]
    assert base["morphology"]["first_observed_age"] == 100
    assert base["morphology"]["persists_at_all_later_observed_ages"] is False
    assert base["morphology"]["measured_training_seconds_lower_bound"] == 30
    assert base["morphology"]["timed_complete_epochs"] == 2
    assert base["broader_SSS"]["qualifying_observed_ages"] == [100]
    spatial = result["arms"]["Spatial"]
    assert spatial["unobserved_scheduled_ages"] == [200]
    assert spatial["benchmarks"]["morphology"]["right_censored_at_age"] == 300
    assert spatial["benchmarks"]["morphology"]["measured_training_seconds_lower_bound"] == 100
    assert result["arms"]["Single"]["unobserved_scheduled_ages"] == [100]
    assert result["arms"]["Single"]["benchmarks"]["morphology"]["persists_at_all_later_observed_ages"] is None
    assert result["arms"]["Zero"]["benchmarks"]["morphology"]["status"] == "indeterminate"
    base["morphology"]["attributable_gpu_occupation"] = {"status": "bounded", "lower_seconds": 3600,
                                                       "upper_seconds": 7200}
    from scripts.analysis import report_car_round9
    report_data = {"engineering": {"qualifications": [], "round8_executor_benchmark": None},
        "validation": {"field_order": ["one", "two", "three", "four", "five"]}, "endpoints": [],
        "histories": {}, "time_to_quality": result, "train64": {"arms": {}}, "online_early_area": {},
        "cost": {}, "tasks": []}
    text = report_car_round9.report_text(report_data, [f"figure_{index}.pdf" for index in range(5)])
    assert "right-censored at 300" in text and "unobserved scheduled ages [200]" in text
    assert "no later observation" in text and "at least 0.008333 h" in text
    assert "excludes diagnosis, evaluation and unknown historical work" in text
    assert "| 1–2 h |" in text and "must not be added across arms" in text


def test_attributable_quality_bounds_include_failed_attempts_and_shared_leases(tmp_path):
    import json
    campaign, prior = tmp_path / "round_9", tmp_path / "round_8"
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return path
    def stage(action, seconds, attempt=None, exit_code=0):
        command = ["assess_car_round9.py", action] if attempt else ["other.py", action]
        if attempt: command += ["--attempt", str(attempt)]
        return {"command": command, "seconds": seconds, "exit_code": exit_code}
    def attempt(arm, name, token, stages, milestones, *, previous=None, start=100, end=110, status="completed"):
        path = campaign / "operations/trajectories" / arm / name / "receipt.json"
        return write(path, {"schema": "car_round9_trajectory_v2", "arm": arm, "lease_token": token,
            "status": status, "test_locked": True, "start_unix": start, "end_unix": end, "stages": stages,
            "milestones": milestones, "previous_trajectory": readout.ref(previous) if previous else None})
    def assessment(arm, age, *, reused=False):
        folder = campaign / "assessment" / f"{arm}_{age}"
        path = write(folder / ("reused_control.json" if reused else "round9_assessment.json"),
                     {"arm": arm, "epoch": age})
        return folder, readout.ref(path)
    base, spatial, static = "ProgressiveBudget_BaseShape", "ProgressiveBudget_SpatialShape", "StaticBudget_BaseShape"
    parent = write(prior / "parent.json", {"lease_token": "historical"})
    write(prior / "operations/gpu_ledger.json", {"closed": [{"token": "historical", "seconds": 12,
        "cost_lower_bound_seconds": 9, "cost_upper_bound_seconds": 12}]})
    write(campaign / "configs/run_matrix.json", {"arms": {base: {"initial_age": 0}, spatial: {"initial_age": 0},
        static: {"initial_age": 100, "parent_result": readout.ref(parent)}}})
    ledger_path = write(campaign / "operations/gpu_ledger.json", {"closed": [
        {"token": "prep", "phase": "preparation", "seconds": 8, "cost_lower_bound_seconds": 4,
         "cost_upper_bound_seconds": 8, "end_unix": 90},
        {"token": "later", "phase": "assessment", "seconds": 50, "end_unix": 120},
        {"token": "failed", "phase": "learning", "seconds": 20, "start_unix": 100},
        {"token": "owner", "phase": "learning", "seconds": 40, "start_unix": 120},
        {"token": "shared", "phase": "learning", "seconds": 20, "start_unix": 130},
        {"token": "static", "phase": "learning", "seconds": 20, "start_unix": 150}]})
    first, first_ref = assessment(base, 100)
    second, second_ref = assessment(base, 200)
    milestones = {"100": {"assessment": first_ref}, "200": {"assessment": second_ref}}
    failed = attempt(base, "Failed", "failed", [stage("train", 10), stage("generate", 5, exit_code=1)], {},
                     status="failed_or_paused")
    base_path = attempt(base, "Recovered", "owner", [stage("train", 3), stage("score", 7, first),
        stage("probe", 5), stage("train", 4), stage("score", 8, second), stage("probe", 2)],
        milestones, previous=failed)
    spatial_dir, spatial_ref = assessment(spatial, 100)
    shared_old = attempt(spatial, "Failed", "shared", [stage("train", 3)], {}, start=130, end=132,
                         status="failed_or_paused")
    spatial_path = attempt(spatial, "Recovered", "shared", [stage("score", 5, spatial_dir), stage("probe", 2)],
        {"100": {"assessment": spatial_ref}}, previous=shared_old, start=133, end=139)
    static_dir, static_ref = assessment(static, 100, reused=True)
    static_path = attempt(static, "Control", "static", [stage("probe", 6), stage("reuse-control", 4, static_dir),
        stage("probe", 5)], {"100": {"assessment": static_ref}})
    def benchmark(age, status="observed"):
        return {"time_observation_age": age, "status": status}
    quality = {"status": "completed", "arms": {
        base: {"benchmarks": {"morphology": benchmark(100), "broader_SSS": benchmark(200, "right_censored")}},
        spatial: {"benchmarks": {"morphology": benchmark(100)}}, static: {"benchmarks": {"morphology": benchmark(100)}}}}
    endpoints = [{"arm": base, "epoch": 100, "receipt": first_ref}, {"arm": base, "epoch": 200, "receipt": second_ref},
                 {"arm": spatial, "epoch": 100, "receipt": spatial_ref}, {"arm": static, "epoch": 100, "receipt": static_ref}]
    paths = [base_path, spatial_path, static_path]
    readout.attributable_quality_costs(quality, endpoints, paths, campaign)
    def bounds(arm, name="morphology"):
        value = quality["arms"][arm]["benchmarks"][name]["attributable_gpu_occupation"]
        return value["lower_seconds"], value["upper_seconds"]
    assert bounds(base) == (34, 49)
    assert bounds(base, "broader_SSS") == (51, 66)
    assert bounds(spatial) == (12, 26)  # one shared lease, never charge it twice
    assert bounds(static) == (23, 35)  # includes bounded historical parent lease
    bounded = quality["arms"][static]["benchmarks"]["morphology"]["attributable_gpu_occupation"]
    assert "SOURCE pretraining" in bounded["unknown_costs"]
    assert "must not be summed across arms" in bounded["scope"]

    # A missing successful stage prevents an attributed milestone; later
    # independently recorded endpoints remain available.
    base_receipt = json.loads(base_path.read_text())
    base_receipt["stages"][1]["exit_code"] = 1
    write(base_path, base_receipt)
    readout.attributable_quality_costs(quality, endpoints, paths, campaign)
    assert quality["arms"][base]["benchmarks"]["morphology"]["attributable_gpu_occupation"]["status"] == "unavailable"
    assert bounds(base, "broader_SSS") == (51, 66)
    base_receipt["stages"][1]["exit_code"] = 0
    write(base_path, base_receipt)

    # Aggregate stage wall cannot be added across overlapping attempts.
    spatial_receipt = json.loads(spatial_path.read_text())
    spatial_receipt["start_unix"] = 131
    write(spatial_path, spatial_receipt)
    readout.attributable_quality_costs(quality, endpoints, paths, campaign)
    assert quality["arms"][spatial]["benchmarks"]["morphology"]["attributable_gpu_occupation"]["status"] == "unavailable"
    spatial_receipt["start_unix"] = 133
    write(spatial_path, spatial_receipt)

    ledger = json.loads(ledger_path.read_text())
    owner = next(row for row in ledger["closed"] if row["token"] == "owner")
    # Do not inflate a closed lease's upper bound with invented clock slack.
    owner["seconds"] = 28.5
    write(ledger_path, ledger)
    readout.attributable_quality_costs(quality, endpoints, paths, campaign)
    assert quality["arms"][base]["benchmarks"]["morphology"]["attributable_gpu_occupation"]["status"] == "unavailable"
    owner["seconds"] = 40
    write(ledger_path, ledger)

    # Missing closed evidence invalidates cost attribution, not the observed benchmark.
    ledger["closed"] = [row for row in ledger["closed"] if row["token"] != "owner"]
    write(ledger_path, ledger)
    readout.attributable_quality_costs(quality, endpoints, paths, campaign)
    base_benchmark = quality["arms"][base]["benchmarks"]["morphology"]
    assert base_benchmark["status"] == "observed"
    assert base_benchmark["attributable_gpu_occupation"]["status"] == "unavailable"
    assert bounds(spatial) == (12, 26)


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

    from phycoflow_reconstruction.training.run_store import file_sha256
    from scripts.analysis import report_car_round9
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
    assert any(line.split() == ["Pages:", "3"] for line in morphology_info.splitlines())
    morphology_text = subprocess.check_output(["pdftotext", "-layout", str(report.parent / "figures/morphology.pdf"), "-"], text=True)
    assert all(label in morphology_text for label in ("PH self: finite", "PH self: essential", "PH mutual: finite", "PH mutual: essential"))
    state_scale_info = subprocess.check_output(["pdfinfo", str(report.parent / "figures/state_scale.pdf")], text=True)
    assert any(line.split() == ["Pages:", "3"] for line in state_scale_info.splitlines())
    state_scale_text = subprocess.check_output(["pdftotext", "-layout", str(report.parent / "figures/state_scale.pdf"), "-"], text=True)
    assert all(label in state_scale_text for label in ("State subspaces", "Marginal", "Mixed", "Scale blocks", "Log-power self", "Third order"))
