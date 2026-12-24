"""A stress report reads complete pinned evidence without running or selecting models."""

import json
from itertools import product
from pathlib import Path

import pytest
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def stress_fixture(tmp_path, monkeypatch):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    root = tmp_path / "stress"
    seed = exp.cfg["seed"]
    folder = root / f"seed{seed}" / "canonical"
    rows = load_case_module("stress_evaluate").evaluate_condition(
        exp.output, ["Base/best.pt"], exp.cfg["dataset"], folder
    )
    sha, write = canonical.file_sha256, canonical.write_json
    protocol = json.loads((folder / "protocol.json").read_text())
    condition = {
        "name": "canonical",
        "sensors": exp.cfg["sensors"],
        "layout": "on_reference",
        "noise_std": 0.0,
        "layout_seed": 2027,
    }
    selection = tmp_path / "selection.json"
    write(selection, {"status": "selected_on_validation_only"})
    runtime = {
        str(Path(exp.output) / "resolved_config.json"): sha(exp.output / "resolved_config.json")
    }
    manifest = {
        "status": "fixed_before_production_stress_outcomes",
        "sources": [
            {
                "seed": seed,
                "run": str(exp.output),
                "dataset": str(exp.cfg["dataset"]),
                "resolved_config_sha256": sha(exp.output / "resolved_config.json"),
                "checkpoints": {
                    "Base": {
                        "path": "Base/best.pt",
                        "sha256": sha(exp.output / "Base/best.pt"),
                        "selected_step": rows[0]["selected_step"],
                    }
                },
            }
        ],
        "conditions": [condition],
        "selected_labels": ["Base"],
        "runtime_files": runtime,
        "dataset_hashes": {protocol["dataset"]: protocol["dataset_sha256"]},
        "selection_path": str(selection),
        "selection_sha256": sha(selection),
        "protocol_path": str(folder / "protocol.json"),
        "protocol_sha256": sha(folder / "protocol.json"),
        "expected_rows_per_checkpoint_condition_source": len(rows),
        "expected_total_rows": len(rows),
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
    }
    write(root / "manifest.json", manifest)
    write(
        root / "progress.json",
        {
            "completed_conditions": [
                {
                    "seed": seed,
                    "condition": "canonical",
                    "rows": len(rows),
                    "artifacts": {p.name: sha(p) for p in folder.iterdir()},
                }
            ]
        },
    )
    write(
        root / "complete.json",
        {
            "status": "completed_development_stress_evaluation",
            "manifest_sha256": sha(root / "manifest.json"),
            "rows": len(rows),
            "condition_source_blocks": 1,
            "fresh_confirmation_evaluated": False,
            "scientific_goal_complete": False,
        },
    )
    metadata = {
        "arm",
        "seed",
        "trajectory",
        "frame",
        "draw",
        "selected_step",
        "native_grid",
        "sensor_layout",
        "sensor_count",
        "noise_std_training_units",
        "layout_seed",
    }
    audit = tmp_path / "audit.json"
    write(
        audit,
        {
            "status": "complete_cache_and_provenance_audit_passed",
            "rows": len(rows),
            "condition_source_blocks": 1,
            "metrics": sorted(set(rows[0]) - metadata),
            **{
                f"{name}_sha256": sha(root / f"{name}.json")
                for name in ("manifest", "progress", "complete")
            },
            "fresh_confirmation_evaluated": False,
        },
    )
    return (
        root,
        {
            "manifest_sha256": sha(root / "manifest.json"),
            "audit_path": audit,
            "audit_sha256": sha(audit),
            "engineering_only": True,
        },
        rows,
    )


def test_collector_reads_real_complete_cache_without_mutating_evidence(tmp_path, monkeypatch):
    root, pins, expected = stress_fixture(tmp_path, monkeypatch)
    module = load_case_module("stress_report")
    before = {str(p): p.read_bytes() for p in root.rglob("*.json")}
    evidence = module.collect_stress(root, **pins)
    assert evidence["rows_by_condition"]["canonical"][0]["arm"] == "Base"
    assert evidence["rows_by_condition"]["canonical"][0]["checkpoint_path"] == "Base/best.pt"
    assert len(evidence["rows_by_condition"]["canonical"]) == len(expected)
    assert (
        evidence["rows_by_condition"]["canonical"][0]["normalized_mse"]
        == expected[0]["normalized_mse"]
    )
    assert evidence["fresh_confirmation_evaluated"] is False
    assert {str(p): p.read_bytes() for p in root.rglob("*.json")} == before


def test_collector_cannot_present_engineering_design_as_production(tmp_path, monkeypatch):
    root, pins, _ = stress_fixture(tmp_path, monkeypatch)
    module = load_case_module("stress_report")
    with pytest.raises(ValueError, match="production"):
        module.collect_stress(root, **{**pins, "engineering_only": False})


@pytest.mark.parametrize("corruption", ["cache", "checkpoint", "missing", "audit"])
def test_collector_rejects_changed_pinned_evidence_without_repair(
    tmp_path, monkeypatch, corruption
):
    root, pins, _ = stress_fixture(tmp_path, monkeypatch)
    module = load_case_module("stress_report")
    manifest = json.loads((root / "manifest.json").read_text())
    source = manifest["sources"][0]
    cache = root / f"seed{source['seed']}" / "canonical/Base_best.pt.json"
    target = {
        "cache": cache,
        "missing": cache,
        "audit": pins["audit_path"],
        "checkpoint": Path(source["run"]) / "Base/best.pt",
    }[corruption]
    if corruption == "missing":
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises((ValueError, FileNotFoundError)):
        module.collect_stress(root, **pins)
    assert not target.exists() if corruption == "missing" else target.read_bytes().endswith(b" ")


def summary_fixture(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    cells = list(product([142, 145], [0, 1], [1], [0]))
    metrics = [
        "normalized_mse",
        "vorticity_relative_l2",
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
        "common64_vorticity_relative_l2",
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
        "vorticity_correlation",
        "sensor_clean_rms_model_units",
        "sensor_noisy_rms_model_units",
        "measurement_noise_rms_model_units",
        "pressure_relative_l2",
    ]
    labels = ["Base", "Data", "A", "B", "C", "AB", "AC", "BC", "ABC", "PDE_assisted", "PDE_static"]
    conditions = [
        {
            "name": "canonical",
            "sensors": 32,
            "layout": "on_reference",
            "noise_std": 0.0,
            "layout_seed": 2027,
        },
        {
            "name": "n16_off_reference_noise05",
            "sensors": 16,
            "layout": "off_reference",
            "noise_std": 0.05,
            "layout_seed": 20270017,
        },
    ]
    rows = {}
    for condition in conditions:
        rows[condition["name"]] = []
        for label in labels:
            for seed, trajectory, frame, draw in cells:
                value = (1 + trajectory) * (
                    1.2 if condition["noise_std"] and label == "B" else 0.9 if label == "B" else 1.0
                )
                rows[condition["name"]].append(
                    {
                        **{metric: value for metric in metrics},
                        "vorticity_correlation": -0.2 if label == "B" else 0.1,
                        "sensor_noisy_rms_model_units": 0.0,
                        "sensor_clean_rms_model_units": condition["noise_std"],
                        "measurement_noise_rms_model_units": condition["noise_std"],
                        "arm": label,
                        "checkpoint_path": label + "/best.pt",
                        "seed": seed,
                        "trajectory": trajectory,
                        "frame": frame,
                        "draw": draw,
                        "selected_step": 0 if label == "A" else 150,
                        "native_grid": 256,
                        "sensor_layout": condition["layout"],
                        "sensor_count": condition["sensors"],
                        "noise_std_training_units": condition["noise_std"],
                        "layout_seed": condition["layout_seed"],
                    }
                )
    return {
        "manifest": {
            "conditions": conditions,
            "selected_labels": labels,
            "sources": [{"seed": s} for s in (142, 145)],
        },
        "audit": {"metrics": metrics},
        "expected_cells": {c["name"]: cells for c in conditions},
        "rows_by_condition": rows,
        "verified_files": {},
        "engineering_only": True,
    }


def test_summary_keeps_adverse_conditions_signed_metrics_zero_ratios_and_noops(monkeypatch):
    evidence = summary_fixture(monkeypatch)
    summary = load_case_module("stress_report").summarize_stress(evidence, draws=200)
    clean = summary["conditions"]["canonical"]
    noisy = summary["conditions"]["n16_off_reference_noise05"]
    assert clean["contrasts"]["B"]["normalized_mse"]["relative_change"] == pytest.approx(-0.1)
    assert noisy["contrasts"]["B"]["normalized_mse"]["relative_change"] == pytest.approx(0.2)
    signed = clean["contrasts"]["B"]["vorticity_correlation"]
    assert signed["relative_status"] == "not_requested" and signed[
        "absolute_difference"
    ] == pytest.approx(-0.3)
    assert (
        clean["contrasts"]["B"]["sensor_noisy_rms_model_units"]["relative_status"]
        == "zero_reference_mean"
    )
    assert clean["selected_steps"]["A"] == {"142": 0, "145": 0}
    assert set(clean["means"]) == set(evidence["audit"]["metrics"])
    assert set(clean["per_source_means"]) == {"142", "145"}
    assert clean["means"]["pressure_relative_l2"]["B"] == pytest.approx(1.35)
    assert summary["fresh_confirmation_evaluated"] is summary["scientific_goal_complete"] is False
    assert "development" in summary["interpretation"].lower()


def test_report_renders_all_conditions_and_exports_all_metrics_without_overwrite(
    tmp_path, monkeypatch
):
    evidence = summary_fixture(monkeypatch)
    module = load_case_module("stress_report")
    summary = module.summarize_stress(evidence, draws=200)
    output = tmp_path / "paper"
    module.render_stress_report(summary, output)
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF-")
    text = (output / "manuscript.md").read_text()
    assert "Engineering fixture" in text and "not fresh confirmation" in text
    assert "n16_off_reference_noise05" in (output / "contrasts.csv").read_text()
    assert "pressure_relative_l2" in (output / "means.csv").read_text()
    assert "zero-step" in text
    assert "-10.00%" in text and "+20.00%" in text
    assert all(
        (output / f"{name}.png").is_file()
        for name in (
            "coherence_stress",
            "field_accuracy",
            "integral_tradeoffs",
            "support_and_pressure",
            "observation_consistency",
        )
    )
    assert json.loads((output / "report.json").read_text())["scientific_goal_complete"] is False
    with pytest.raises(FileExistsError):
        module.render_stress_report(summary, output)


@pytest.mark.parametrize(
    "corruption", ["duplicate", "condition", "step", "nonfinite", "missing_block"]
)
def test_collector_checks_semantics_even_in_newly_hashed_evidence(
    tmp_path, monkeypatch, corruption
):
    root, pins, _ = stress_fixture(tmp_path, monkeypatch)
    module = load_case_module("stress_report")
    canonical = load_case_module("canonical_benchmark")
    write, sha = canonical.write_json, canonical.file_sha256
    progress = json.loads((root / "progress.json").read_text())
    record = progress["completed_conditions"][0]
    cache = root / f"seed{record['seed']}" / "canonical/Base_best.pt.json"
    content = json.loads(cache.read_text())
    if corruption == "duplicate":
        content["rows"][1] = dict(content["rows"][0])
    elif corruption == "missing_block":
        progress["completed_conditions"] = []
    else:
        key, value = {
            "condition": ("sensor_layout", "off_reference"),
            "step": ("selected_step", 999),
            "nonfinite": ("normalized_mse", float("nan")),
        }[corruption]
        content["rows"][0][key] = value
    # This represents a newly supplied, structurally invalid upstream receipt, not bypassing a production pin.
    cache.write_text(json.dumps(content))
    record["artifacts"][cache.name] = sha(cache)
    write(root / "progress.json", progress)
    audit = json.loads(pins["audit_path"].read_text())
    audit["progress_sha256"] = sha(root / "progress.json")
    write(pins["audit_path"], audit)
    pins["audit_sha256"] = sha(pins["audit_path"])
    with pytest.raises(ValueError, match="stress"):
        module.collect_stress(root, **pins)
