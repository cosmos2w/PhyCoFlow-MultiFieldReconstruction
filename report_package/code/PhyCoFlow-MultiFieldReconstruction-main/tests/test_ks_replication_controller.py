"""Exercise the successful controller with synthetic engineering source-screen rows.

Source models, calibration, all available recipe training and post evaluations
are real tiny CPU executions. Only the two Base source-screen endpoints are
synthetic favorable inputs, explicitly recorded below; they are not findings.
"""

import json
from pathlib import Path

import pytest
import torch
from test_canonical_matched_execution import residual_fixture


def test_complete_controller_keeps_all_recipes_and_full_available_budgets(tmp_path, monkeypatch):
    docs = Path(__file__).resolve().parents[3] / "docs/ks-residual-replication-v1"
    monkeypatch.syspath_prepend(str(docs))
    from cohort import prepare_cohort, run_cohort_source

    from cases.canonical_extension.data import file_sha256
    from cases.canonical_extension.training import write_json
    from cases.canonical_replication.ks_source import acquire_source
    from cases.canonical_residual.training import ResidualExperiment

    parent, settings = residual_fixture(tmp_path)
    torch.set_num_threads(1)
    configurations = []
    try:
        for seed in (143, 144, 145, 146):
            cfg = {
                k: v
                for k, v in parent.cfg.items()
                if k not in {"native_retention", "residual_scale", "residual_adapter"}
            }
            cfg["seed"] = seed
            source = ResidualExperiment(cfg, parent.data, tmp_path / f"seed{seed}")
            acquisition = acquire_source(source)
            assert acquisition["engineering_only"] is True
            path = tmp_path / f"cfg{seed}.json"
            write_json(
                path,
                {
                    "training": cfg,
                    "output": str(source.output),
                    "data": {
                        "path": str(parent.data.path),
                        "case": "ks",
                        "temporal_ratio": 2,
                        "engineering_only": True,
                    },
                },
            )
            configurations.append({"seed": seed, "path": str(path), "sha256": file_sha256(path)})

            # Explicit synthetic branch inputs, never a production result.
            base = acquisition["evaluations"]["Base"]
            interpolation = acquisition["evaluations"]["Interpolation"]
            for row, control in zip(base["rows"], interpolation["rows"], strict=True):
                for metric in ("normalized_mse", "derivative_composite_error"):
                    row["metrics"][metric] = 0.5 * control["metrics"][metric]
            evaluation = source.output / "validation_v1/Base.json"
            write_json(evaluation, base)
            write_json(evaluation.with_suffix(".sha256.json"), {"sha256": file_sha256(evaluation)})
            write_json(source.output / "source_status.json", acquisition)
            status = source.output / "acquisition_status.json"
            state = json.loads(status.read_text())
            state["source_status_sha256"] = file_sha256(source.output / "source_status.json")
            write_json(status, state)
        write_json(
            tmp_path / "synthetic_gating_fixture.json",
            {
                "engineering_only": True,
                "synthetic_fields": ["Base normalized_mse", "Base derivative_composite_error"],
                "purpose": "Exercise successful cohort control flow; no source competitiveness claim",
                "configurations": configurations,
                "settings": settings,
            },
        )
        output = tmp_path / "cohort"
        ready = prepare_cohort(configurations, settings, output)
        assert ready["proceed"] and ready["engineering_only"]
        gate_path = output / "activity_gate.json"
        gate = json.loads(gate_path.read_text())
        assert set(gate["sources"]) == {"143", "144", "145", "146"}
        assert gate["production_ready"] is False

        # A different source's missing calibration blocks this source too.
        calibration = Path(gate["sources"]["146"]["calibrations"][str(2e-5)]["path"])
        original_calibration = calibration.read_bytes()
        calibration.unlink()
        with pytest.raises(RuntimeError, match="activity gate calibration"):
            run_cohort_source(configurations, settings, output, 143)
        assert not list((tmp_path / "seed143/replication_post_v1").rglob("resume.pt"))
        calibration.write_bytes(original_calibration)

        base_path = tmp_path / "seed143/Base/best.pt"
        base_sha = file_sha256(base_path)
        result = run_cohort_source(configurations, settings, output, 143)
        assert result["complete"] and result["engineering_only"]
        assert len(result["recipes"]) == 10
        available = [r for r in result["recipes"].values() if r["available"]]
        assert available and result["total_updates"] == 300 * len(available)
        for record in result["recipes"].values():
            if record["available"]:
                assert record["status"] == "complete" and record["training"]["steps"] == 300
                assert record["pilot"]["step"] == 1
                assert len(record["evaluation"]["rows"]) == 2
                assert len(record["evaluation"]["rows"][0]["metrics"]) == 15
            else:
                assert record["status"] == "unavailable" and record["updates"] == 0
        assert file_sha256(base_path) == base_sha
        with pytest.raises(ValueError, match="resume review"):
            run_cohort_source(configurations, settings, output, 143)
        assert all(
            not list((tmp_path / f"seed{s}/replication_post_v1").rglob("resume.pt"))
            for s in (144, 145, 146)
        )
    finally:
        parent.data.close()
