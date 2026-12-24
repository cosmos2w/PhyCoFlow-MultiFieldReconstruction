"""Numerical-report fixtures must keep failed regimes visible, without model claims."""

import json
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def test_regime_audit_report_retains_failure_and_all_trajectory_rows(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    paths = []
    for reynolds, error in ((30, 0.0001), (60, 0.5)):
        rows = [
            {
                "comparison": comparison,
                "trajectory": trajectory,
                "initial_seed": 60000 + reynolds * 100 + trajectory,
                "frame": frame,
                "time": 40.0 + frame * 0.5,
                "reynolds": reynolds,
                "velocity_relative_l2": error,
                "vorticity_relative_l2": 2 * error,
                "energy_spectrum_relative_l1": error / 2,
            }
            for comparison in ("time_step", "spatial_grid")
            for trajectory in range(2)
            for frame in range(3)
        ]
        data = {
            "rows": rows,
            "thresholds": {"mean_relative_l2": 0.01, "maximum_relative_l2": 0.05},
            "passed_numerical_screen": reynolds == 30,
            "stored_arrays_finite": True,
            "reconstruction_evaluated": False,
            "files": [{"metadata": {"Re": reynolds, "n": 16, "seeds": [1, 2]}}],
        }
        path = tmp_path / f"Re{reynolds}.json"
        path.write_text(json.dumps(data))
        paths.append(path)
    output = tmp_path / "report"
    load_case_module("regime_audit_report").make_report(paths, output)
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF")
    prose = (output / "manuscript.md").read_text()
    assert "Re=30: PASS" in prose and "Re=60: FAIL" in prose
    assert "not reconstruction" in prose
    assert len((output / "all_refinement_rows.csv").read_text().splitlines()) == 25
    assert (output / "refinement_time.pdf").exists()
    assert (output / "refinement_trajectories.pdf").exists()
    changed = json.loads(paths[1].read_text())
    changed["passed_numerical_screen"] = True
    paths[1].write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="outcome disagrees"):
        load_case_module("regime_audit_report").make_report(paths, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_report_distinguishes_two_refinements_of_same_regime(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    paths = []
    for version, error in (("v1", 0.7), ("v2", 0.06)):
        record = {
            "rows": [
                {
                    "comparison": comparison,
                    "trajectory": 0,
                    "initial_seed": 62000,
                    "frame": frame,
                    "time": 40.0 + frame,
                    "reynolds": 60,
                    "velocity_relative_l2": error,
                    "vorticity_relative_l2": error,
                }
                for comparison in ("time_step", "spatial_grid")
                for frame in (0, 1)
            ],
            "thresholds": {"mean_relative_l2": 0.01, "maximum_relative_l2": 0.05},
            "passed_numerical_screen": False,
            "stored_arrays_finite": True,
            "reconstruction_evaluated": False,
            "files": [{"metadata": {"Re": 60, "n": 256}}],
        }
        path = tmp_path / f"{version}.json"
        path.write_text(json.dumps(record))
        paths.append(path)
    report = load_case_module("regime_audit_report")
    output = tmp_path / "report"
    result = report.make_report(paths, output, labels=["v1", "v2"])
    prose = (output / "manuscript.md").read_text()
    assert "Re=60 / v1: FAIL" in prose and "Re=60 / v2: FAIL" in prose
    assert "outcome is not included" not in prose
    assert result["audits"][1]["label"] == "Re=60 / v2"
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF")
    import csv

    with (output / "all_refinement_rows.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert {row["audit_label"] for row in rows} == {"Re=60 / v1", "Re=60 / v2"}
    with pytest.raises(ValueError, match="unique|label"):
        report.make_report(paths, tmp_path / "duplicate", labels=["v1", "v1"])
    with pytest.raises(ValueError, match="label"):
        report.make_report(paths, tmp_path / "missing", labels=["v1"])
