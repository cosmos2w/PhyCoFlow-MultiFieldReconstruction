"""Frozen-model stress evaluation uses matched sampling and immutable provenance."""

import json
from copy import deepcopy

import pytest
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_zero_stress_evaluation_reproduces_original_metrics_and_reuses_exact_cache(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    names = ["Base/best.pt"]
    original = load_case_module("scale_evaluate").evaluate(exp.output, names, cpu_storage=True)
    evaluate = load_case_module("stress_evaluate").evaluate_condition
    output = tmp_path / "stress"
    first = evaluate(exp.output, names, exp.cfg["dataset"], output)
    assert len(first) == len(original) == 2
    for actual, expected in zip(first, original):
        for key, value in expected.items():
            assert actual[key] == value
        assert actual["sensor_noisy_rms_model_units"] == 0
        assert actual["sensor_clean_rms_model_units"] == 0
    assert evaluate(exp.output, names, exp.cfg["dataset"], output) == first
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["dataset_sha256"] and protocol["source_files"]
    with pytest.raises(ValueError, match="protocol"):
        evaluate(exp.output, names, exp.cfg["dataset"], output, noise_std=0.05)


def test_stress_cache_rejects_missing_cells_wrong_steps_and_nonfinite_metrics(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    evaluate = load_case_module("stress_evaluate").evaluate_condition
    output = tmp_path / "stress"
    evaluate(
        exp.output,
        ["Base/best.pt"],
        exp.cfg["dataset"],
        output,
        noise_std=0.05,
        layout="off_reference",
    )
    cache = output / "Base_best.pt.json"
    original = json.loads(cache.read_text())
    partial = deepcopy(original)
    partial["rows"].pop()
    invalid = [partial]
    for key, value in (
        ("selected_step", 999),
        ("sensor_clean_rms_model_units", float("nan")),
        ("sensor_layout", "on_reference"),
    ):
        record = deepcopy(original)
        record["rows"][0][key] = value
        invalid.append(record)
    for record in invalid:
        cache.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="stress"):
            evaluate(
                exp.output,
                ["Base/best.pt"],
                exp.cfg["dataset"],
                output,
                noise_std=0.05,
                layout="off_reference",
            )


def test_stress_refuses_changed_normalization_and_sealed_confirmation_data(tmp_path, monkeypatch):
    import shutil

    import h5py

    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    evaluate = load_case_module("stress_evaluate").evaluate_condition
    changed = tmp_path / "changed.h5"
    shutil.copyfile(exp.cfg["dataset"], changed)
    with h5py.File(changed, "r+") as handle:
        handle["statistics/train_std"][0] *= 2
    with pytest.raises(ValueError, match="normalization"):
        evaluate(exp.output, ["Base/best.pt"], changed, tmp_path / "forbidden_norm")
    assert not (tmp_path / "forbidden_norm").exists()
    sealed = tmp_path / "sealed.h5"
    shutil.copyfile(exp.cfg["dataset"], sealed)
    with h5py.File(sealed, "r+") as handle:
        metadata = json.loads(handle["metadata/json"][()])
        metadata["role"] = "confirmation_only"
        handle["metadata/json"][()] = json.dumps(metadata)
    with pytest.raises(ValueError, match="confirmation"):
        evaluate(exp.output, ["Base/best.pt"], sealed, tmp_path / "forbidden_test")
    assert not (tmp_path / "forbidden_test").exists()
