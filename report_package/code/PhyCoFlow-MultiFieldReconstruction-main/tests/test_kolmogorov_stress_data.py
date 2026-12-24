"""Sensor stress changes observations, not dense targets or the frozen normalizer."""

import pytest
import torch
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_zero_noise_reference_layout_matches_original_batches_and_noise_is_paired(
    tmp_path, monkeypatch
):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    cls = load_case_module("stress_data").StressData
    clean = cls(exp.cfg["dataset"], device="cpu", sensors=8, reference_lattice=8)
    noisy = cls(exp.cfg["dataset"], device="cpu", sensors=8, reference_lattice=8, noise_std=0.05)
    original = exp.data.batch([8, 9], [1, 2], seed=2027)
    actual = clean.batch([8, 9], [1, 2], seed=2027)
    for key in ("obs_values", "obs_coords", "obs_indices", "target_fields"):
        torch.testing.assert_close(getattr(actual, key), getattr(original, key), rtol=0, atol=0)
    first = noisy.batch([8, 9], [1, 2], seed=2027)
    second = noisy.batch([8, 9], [1, 2], seed=2027)
    torch.testing.assert_close(first.obs_values, second.obs_values, rtol=0, atol=0)
    assert not torch.equal(first.obs_values, actual.obs_values)
    torch.testing.assert_close(first.obs_indices, actual.obs_indices)
    torch.testing.assert_close(first.target_fields, actual.target_fields, rtol=0, atol=0)
    torch.testing.assert_close(noisy.normalizer.scale, clean.normalizer.scale, rtol=0, atol=0)
    inputs = load_case_module("canonical_benchmark").model_inputs(first)
    assert inputs.target_fields is None and "sample_context" not in inputs.metadata


def test_off_reference_sensors_are_unique_paired_nested_and_sample_correct_physical_points(
    tmp_path, monkeypatch
):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    cls = load_case_module("stress_data").StressData
    previous = None
    for count in (4, 8, 16):
        data = cls(
            exp.cfg["dataset"],
            device="cpu",
            sensors=count,
            reference_lattice=8,
            layout="off_reference",
        )
        batch = data.batch([8, 9], [1, 2], seed=2027)
        ids = batch.obs_indices[:, :count]
        assert all(len(set(row.tolist())) == count for row in ids)
        assert not (((ids // 16) % 2 == 0) & (ids % 16 % 2 == 0)).any()
        torch.testing.assert_close(batch.obs_indices[:, count:], ids, rtol=0, atol=0)
        assert torch.all(batch.obs_field_ids[:, :count] == 0)
        assert torch.all(batch.obs_field_ids[:, count:] == 1)
        torch.testing.assert_close(
            batch.obs_coords,
            batch.query_coords.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2)),
            rtol=0,
            atol=0,
        )
        rows = torch.arange(2)[:, None]
        torch.testing.assert_close(
            batch.obs_values[..., 0],
            batch.target_fields[rows, batch.obs_indices, batch.obs_field_ids],
            rtol=0,
            atol=0,
        )
        if previous is not None:
            torch.testing.assert_close(ids[:, : previous.shape[1]], previous, rtol=0, atol=0)
        previous = ids
    with pytest.raises(ValueError, match="off-reference"):
        cls(exp.cfg["dataset"], device="cpu", reference_lattice=16, layout="off_reference")
    with pytest.raises(ValueError, match="layout"):
        cls(exp.cfg["dataset"], device="cpu", reference_lattice=8, layout="silently_random")


def test_noisy_hard_clamping_is_reported_separately_from_clean_sensor_error(tmp_path, monkeypatch):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    module = load_case_module("stress_data")
    data = module.StressData(
        exp.cfg["dataset"],
        device="cpu",
        sensors=8,
        reference_lattice=8,
        noise_std=0.05,
        layout="off_reference",
    )
    batch = data.batch([8, 9], [1, 2], seed=2027)
    inputs = load_case_module("canonical_benchmark").model_inputs(batch)
    model = exp.make_model().eval()
    with torch.no_grad():
        prediction = model.differentiable_reconstruct(
            inputs, steps=2, generator=torch.Generator().manual_seed(123)
        )
    result = module.observation_discrepancies(prediction, batch)
    assert torch.all(result["sensor_noisy_rms_model_units"] == 0)
    assert torch.all(result["sensor_clean_rms_model_units"] > 0)
    torch.testing.assert_close(
        result["sensor_clean_rms_model_units"],
        result["measurement_noise_rms_model_units"],
        rtol=0,
        atol=0,
    )
    perfect = module.observation_discrepancies(batch.target_fields, batch)
    assert torch.all(perfect["sensor_clean_rms_model_units"] == 0)
    torch.testing.assert_close(
        perfect["sensor_noisy_rms_model_units"],
        result["measurement_noise_rms_model_units"],
        rtol=0,
        atol=0,
    )


def test_noise_scale_is_in_frozen_training_standard_deviation_units(tmp_path, monkeypatch):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    cls = load_case_module("stress_data").StressData
    noisy = cls(exp.cfg["dataset"], device="cpu", sensors=64, reference_lattice=8, noise_std=0.05)
    batch = noisy.batch([8] * 128, [1] * 128, seed=9876)
    rows = torch.arange(128)[:, None]
    clean = batch.target_fields[rows, batch.obs_indices, batch.obs_field_ids]
    perturbation = batch.obs_values[..., 0] - clean
    assert abs(float(perturbation.mean())) < 0.002
    assert float(perturbation.std()) == pytest.approx(0.05, abs=0.002)
    for level in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise"):
            cls(exp.cfg["dataset"], device="cpu", reference_lattice=8, noise_std=level)


def test_shared_sensor_locations_keep_the_same_noise_when_density_changes(tmp_path, monkeypatch):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    cls = load_case_module("stress_data").StressData
    batches = []
    for count in (4, 8):
        data = cls(
            exp.cfg["dataset"],
            device="cpu",
            sensors=count,
            reference_lattice=8,
            noise_std=0.05,
            layout="off_reference",
        )
        batches.append(data.batch([8, 9], [1, 2], seed=2027))
    small, large = batches
    torch.testing.assert_close(small.obs_values[:, :4], large.obs_values[:, :4], rtol=0, atol=0)
    torch.testing.assert_close(small.obs_values[:, 4:], large.obs_values[:, 8:12], rtol=0, atol=0)
