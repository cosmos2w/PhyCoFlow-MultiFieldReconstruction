"""Fresh model evaluation requires an explicit, unchanged analysis/source/data lock."""

import json
from copy import deepcopy
from pathlib import Path

import h5py
import pytest
import torch
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def heldout_fixture(tmp_path, monkeypatch):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    target = tmp_path / "fresh.h5"
    load_case_module("confirmation_dataset").generate_confirmation_dataset(
        target,
        exp.cfg["dataset"],
        seeds=[60000, 60001],
        batch_size=2,
        burn_in=0.02,
        duration=0.04,
        save_dt=0.02,
        dt=0.01,
        device="cpu",
    )
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    with h5py.File(target, "r") as h:
        metadata = json.loads(h["metadata/json"][()])
    canonical.write_json(
        target.with_suffix(".manifest.json"),
        {
            "sha256": canonical.file_sha256(target),
            "metadata": metadata,
            "checks": {
                name: True
                for name in (
                    "all_stored_arrays_finite",
                    "seeds_disjoint",
                    "normalization_exactly_copied",
                    "coordinates_exactly_copied",
                    "confirmation_only_splits",
                    "source_snapshot_verified",
                )
            },
            "reconstruction_outcomes_evaluated": False,
        },
    )
    analysis = {
        "status": "frozen",
        "unresolved": [],
        "source_seeds": [exp.cfg["seed"]],
        "primary_contrasts": [{"candidate": "Base", "reference": "Base"}],
        "margins": {"mse": 0.05, "vorticity": 0.1},
        "uncertainty": {"method": "paired_crossed_bootstrap", "draws": 20000},
        "secondary_policy": "descriptive",
        "no_op_policy": "report_all",
        "scope": "engineering fixture, not scientific confirmation evidence",
    }
    canonical.write_json(tmp_path / "analysis.json", analysis)
    canonical.write_json(
        tmp_path / "selection.json",
        {
            "selection": {"status": "selected_on_validation_only"},
            "fixture": True,
        },
    )

    def artifact(path):
        path = Path(path).resolve()
        return {"path": str(path), "sha256": canonical.file_sha256(path)}

    module = load_case_module("heldout_evaluate")
    lock = {
        "schema_version": 1,
        "status": "frozen_before_confirmation",
        "analysis": artifact(tmp_path / "analysis.json"),
        "selection": artifact(tmp_path / "selection.json"),
        "source_files": module.evaluation_sources(),
        "datasets": {
            "confirmation": {
                **artifact(target),
                "manifest": artifact(target.with_suffix(".manifest.json")),
                "reynolds": 40,
                "role": "confirmation_only",
                "expected_trajectories": 2,
            }
        },
        "conditions": {
            "canonical": {
                "sensors": 8,
                "layout": "on_reference",
                "noise_std": 0.0,
                "layout_seed": 2027,
            }
        },
        "runs": [
            {
                "path": str(exp.output.resolve()),
                "seed": exp.cfg["seed"],
                "resolved_config": artifact(exp.output / "resolved_config.json"),
                "source_audit": artifact(tmp_path / "dns_audit.json"),
                "checkpoints": {
                    "Base": {
                        **artifact(exp.output / "Base/best.pt"),
                        "complete": artifact(exp.output / "Base/complete.json"),
                    }
                },
            }
        ],
    }
    path = tmp_path / "lock.json"
    canonical.write_json(path, lock)
    return exp, module, path, lock, canonical


def test_heldout_lock_rejects_draft_and_changed_analysis_before_output(tmp_path, monkeypatch):
    exp, module, path, lock, canonical = heldout_fixture(tmp_path, monkeypatch)
    result = module.validate_lock(
        path, exp.output, dataset_key="confirmation", condition_key="canonical"
    )
    assert result["dataset"]["reynolds"] == 40
    assert result["checkpoints"].keys() == {"Base"}
    draft = deepcopy(lock)
    draft["status"] = "draft"
    canonical.write_json(path, draft)
    with pytest.raises(ValueError, match="frozen"):
        module.validate_lock(
            path, exp.output, dataset_key="confirmation", condition_key="canonical"
        )
    canonical.write_json(path, lock)
    analysis_path = Path(lock["analysis"]["path"])
    changed = json.loads(analysis_path.read_text())
    changed["margins"]["mse"] = 0.5
    canonical.write_json(analysis_path, changed)
    with pytest.raises(ValueError, match="checksum"):
        module.validate_lock(
            path, exp.output, dataset_key="confirmation", condition_key="canonical"
        )


def test_locked_fresh_reconstruction_matches_manual_sampling_and_noisy_clamping(
    tmp_path, monkeypatch
):
    exp, module, path, lock, canonical = heldout_fixture(tmp_path, monkeypatch)
    lock["conditions"]["noisy"] = {
        "sensors": 8,
        "layout": "off_reference",
        "noise_std": 0.05,
        "layout_seed": 20270017,
    }
    canonical.write_json(path, lock)
    dataset = lock["datasets"]["confirmation"]["path"]
    before = {p: canonical.file_sha256(p) for p in (dataset, exp.output / "Base/best.pt")}
    data = load_case_module("confirmation_reader").ConfirmationData(
        dataset,
        exp.cfg["dataset"],
        device="cpu",
        sensors=8,
        reference_lattice=8,
    )
    batch = next(
        data.evaluation_batches("test", seed=2027, snapshots=1, batch_size=exp.cfg["batch_size"])
    )
    model = exp.make_model()
    canonical.load_checkpoint(exp.output / "Base/best.pt", model, exp.config_hash)
    model.eval()
    with torch.no_grad():
        prediction = model.differentiable_reconstruct(
            canonical.model_inputs(batch),
            steps=exp.cfg["sampling_steps"],
            generator=torch.Generator().manual_seed(2027),
        )
    physical = load_case_module("scale_evaluate").physical
    expected = load_case_module("regime_metrics").regime_measures(
        physical(data, prediction),
        physical(data, batch.target_fields),
        data.normalizer,
        reynolds=40,
    )
    output = tmp_path / "evaluation"
    rows = module.evaluate_locked(exp.output, path, output)
    assert len(rows) == 2 and {row["arm"] for row in rows} == {"Base"}
    for j, row in enumerate(rows):
        for metric, values in expected.items():
            assert row[metric] == float(values[j])
        assert row["sensor_noisy_rms_model_units"] == row["sensor_clean_rms_model_units"] == 0
    assert module.evaluate_locked(exp.output, path, output) == rows
    noisy = module.evaluate_locked(exp.output, path, tmp_path / "noisy", condition_key="noisy")
    for row in noisy:
        assert row["sensor_noisy_rms_model_units"] == 0
        assert row["sensor_clean_rms_model_units"] == row["measurement_noise_rms_model_units"] > 0
    assert before == {p: canonical.file_sha256(p) for p in before}


def test_heldout_cache_rejects_omitted_secondary_metrics_and_unpaired_rows(tmp_path, monkeypatch):
    exp, module, path, _, _ = heldout_fixture(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    module.evaluate_locked(exp.output, path, output)
    cache = output / "Base.json"
    original = json.loads(cache.read_text())
    omitted = deepcopy(original)
    for row in omitted["rows"]:
        row.pop("energy_injection_relative_error")
    partial = deepcopy(original)
    partial["rows"].pop()
    invalid = [omitted, partial]
    for key, value in (
        ("selected_step", 999),
        ("initial_seed", 999),
        ("enstrophy_relative_error", float("nan")),
    ):
        changed = deepcopy(original)
        changed["rows"][0][key] = value
        invalid.append(changed)
    for changed in invalid:
        cache.write_text(json.dumps(changed))  # Deliberately corrupt even the nonfinite JSON case.
        with pytest.raises(ValueError, match="held-out cache"):
            module.evaluate_locked(exp.output, path, output)


def test_lock_covers_underlying_model_operators_and_rejects_pending_decisions(
    tmp_path, monkeypatch
):
    exp, module, path, lock, canonical = heldout_fixture(tmp_path, monkeypatch)
    assert {
        "package/contracts.py",
        "package/data/normalization.py",
        "package/data/observations.py",
        "package/models/generative/diffusion_pde.py",
        "package/physics/operators.py",
    } <= lock["source_files"].keys()
    analysis_path = Path(lock["analysis"]["path"])
    analysis = json.loads(analysis_path.read_text())
    analysis["unresolved"] = ["integral-error guardrail"]
    canonical.write_json(analysis_path, analysis)
    lock["analysis"]["sha256"] = canonical.file_sha256(analysis_path)
    canonical.write_json(path, lock)
    with pytest.raises(ValueError, match="unresolved"):
        module.evaluate_locked(exp.output, path, tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


def test_shifted_evaluation_uses_actual_reynolds_and_refuses_failed_dns_screen(
    tmp_path, monkeypatch
):
    exp, module, path, lock, canonical = heldout_fixture(tmp_path, monkeypatch)
    paths = []
    generate = load_case_module("regime_dataset").generate_regime_dataset
    for name, n, dt in (("primary", 16, 0.001), ("half", 16, 0.0005), ("fine", 32, 0.0005)):
        target = tmp_path / f"Re30_{name}.h5"
        generate(
            target,
            exp.cfg["dataset"],
            reynolds=30,
            n=n,
            seeds=[61000, 61001],
            batch_size=2,
            burn_in=0.002,
            duration=0.004,
            save_dt=0.002,
            dt=dt,
            device="cpu",
        )
        with h5py.File(target, "r") as h:
            metadata = json.loads(h["metadata/json"][()])
        canonical.write_json(
            target.with_suffix(".manifest.json"),
            {
                "sha256": canonical.file_sha256(target),
                "metadata": metadata,
                "generation_complete": True,
            },
        )
        paths.append(target)
    audit_path = tmp_path / "Re30_audit.json"
    audit = load_case_module("regime_audit").audit_regime(
        *paths, audit_path, reynolds=30, device="cpu"
    )
    assert audit["passed_numerical_screen"] is True

    def artifact(p):
        return {"path": str(p.resolve()), "sha256": canonical.file_sha256(p)}

    lock["datasets"]["Re30"] = {
        **artifact(paths[0]),
        "manifest": artifact(paths[0].with_suffix(".manifest.json")),
        "numerical_audit": artifact(audit_path),
        "reynolds": 30,
        "role": "regime_confirmation_only",
        "expected_trajectories": 2,
    }
    canonical.write_json(path, lock)
    rows = module.evaluate_locked(exp.output, path, tmp_path / "shifted", dataset_key="Re30")
    data = load_case_module("regime_data").RegimeData(
        paths[0],
        exp.cfg["dataset"],
        reynolds=30,
        device="cpu",
        sensors=8,
        reference_lattice=8,
    )
    batch = next(data.evaluation_batches("test", snapshots=1, batch_size=exp.cfg["batch_size"]))
    model = exp.make_model()
    canonical.load_checkpoint(exp.output / "Base/best.pt", model, exp.config_hash)
    model.eval()
    with torch.no_grad():
        prediction = model.differentiable_reconstruct(
            canonical.model_inputs(batch),
            steps=exp.cfg["sampling_steps"],
            generator=torch.Generator().manual_seed(2027),
        )
    physical = load_case_module("scale_evaluate").physical
    default = load_case_module("scale_metrics").static_measures(
        physical(data, prediction),
        physical(data, batch.target_fields),
        data.normalizer,
    )
    for j, row in enumerate(rows):
        assert row["reynolds"] == 30
        assert row["energy_dissipation_absolute_error"] == pytest.approx(
            float(default["energy_dissipation_absolute_error"][j]) * 40 / 30, rel=1e-12
        )
    audit["passed_numerical_screen"] = False
    canonical.write_json(audit_path, audit)
    lock["datasets"]["Re30"]["numerical_audit"] = artifact(audit_path)
    canonical.write_json(path, lock)
    with pytest.raises(ValueError, match="passed.*numerical screen"):
        module.evaluate_locked(exp.output, path, tmp_path / "forbidden_shift", dataset_key="Re30")
    assert not (tmp_path / "forbidden_shift").exists()


def test_changed_runtime_cannot_reuse_fresh_cache(tmp_path, monkeypatch):
    exp, module, path, _, _ = heldout_fixture(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    module.evaluate_locked(exp.output, path, output)
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["runtime"]["torch"] == torch.__version__
    monkeypatch.setattr(module.torch, "__version__", "changed-runtime-fixture")
    with pytest.raises(ValueError, match="protocol changed"):
        module.evaluate_locked(exp.output, path, output)


def test_locked_sources_cannot_use_different_candidate_paths_under_one_arm(tmp_path, monkeypatch):
    exp, module, path, lock, canonical = heldout_fixture(tmp_path, monkeypatch)
    second = load_case_module("scale_experiment").ScaleExperiment(
        {**exp.cfg, "seed": 143},
        exp.data,
        tmp_path / "second_run",
    )
    checkpoint = second.output / "DifferentMethod/best.pt"
    checkpoint.parent.mkdir()
    canonical.save_checkpoint(
        checkpoint, second.make_model(), step=1, config_hash=second.config_hash
    )
    canonical.write_json(checkpoint.with_name("complete.json"), {"fixture": True})

    def artifact(p):
        return {"path": str(p.resolve()), "sha256": canonical.file_sha256(p)}

    lock["runs"].append(
        {
            "path": str(second.output.resolve()),
            "seed": 143,
            "resolved_config": artifact(second.output / "resolved_config.json"),
            "source_audit": lock["runs"][0]["source_audit"],
            "checkpoints": {
                "Base": {
                    **artifact(checkpoint),
                    "complete": artifact(checkpoint.with_name("complete.json")),
                }
            },
        }
    )
    analysis_path = Path(lock["analysis"]["path"])
    analysis = json.loads(analysis_path.read_text())
    analysis["source_seeds"].append(143)
    canonical.write_json(analysis_path, analysis)
    lock["analysis"] = artifact(analysis_path)
    canonical.write_json(path, lock)
    with pytest.raises(ValueError, match="candidate paths"):
        module.evaluate_locked(exp.output, path, tmp_path / "forbidden_cohort")
    assert not (tmp_path / "forbidden_cohort").exists()
    valid = second.output / "Base/best.pt"
    valid.parent.mkdir()
    canonical.save_checkpoint(valid, second.make_model(), step=1, config_hash=second.config_hash)
    canonical.write_json(valid.with_name("complete.json"), {"fixture": True})
    lock["runs"][1]["checkpoints"]["Base"] = {
        **artifact(valid),
        "complete": artifact(valid.with_name("complete.json")),
    }
    canonical.write_json(path, lock)
    rows = module.evaluate_locked(second.output, path, tmp_path / "second_valid")
    assert len(rows) == 2 and {r["seed"] for r in rows} == {143}
