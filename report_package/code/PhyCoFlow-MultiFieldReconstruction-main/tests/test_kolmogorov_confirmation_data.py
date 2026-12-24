"""Fresh confirmation trajectories cannot supply training splits or normalization."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_confirmation_uses_only_fresh_seeds_and_copies_development_normalization(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    donor = Path(exp.cfg["dataset"])
    donor_hash = canonical.file_sha256(donor)
    output = tmp_path / "confirmation.h5"
    module = load_case_module("confirmation_dataset")
    result = module.generate_confirmation_dataset(
        output,
        donor,
        seeds=[60000, 60001],
        batch_size=2,
        burn_in=0.02,
        duration=0.04,
        save_dt=0.02,
        dt=0.01,
        device="cpu",
    )
    assert result["complete"] and result["completed_trajectories"] == 2
    with h5py.File(output, "r") as h, h5py.File(donor, "r") as original:
        assert h["splits/train"].size == h["splits/validation"].size == 0
        np.testing.assert_array_equal(h["splits/test"][:], [0, 1])
        np.testing.assert_array_equal(h["seed"][:], [60000, 60001])
        for name in ("train_mean", "train_std"):
            np.testing.assert_array_equal(
                h[f"statistics/{name}"][:], original[f"statistics/{name}"][:]
            )
        metadata = json.loads(h["metadata/json"][()])
        assert metadata["role"] == "confirmation_only"
        assert metadata["statistics_source"] == str(donor.resolve())
        assert np.isfinite(h["fields"][:]).all()
        assert np.isfinite(h["velocity_time_derivative"][:]).all()
    data = load_case_module("scale_streaming").CPUStagedScaleData(
        output, device="cpu", sensors=8, sensor_lattice=8
    )
    with pytest.raises(ValueError, match="distinct trajectories"):
        data.training_batch(1, seed=4)
    batches = list(data.evaluation_batches("test", snapshots=1, batch_size=2))
    assert len(batches) == 1 and batches[0].target_fields.shape == (2, 256, 3)
    assert canonical.file_sha256(donor) == donor_hash


def test_confirmation_rejects_reused_duplicate_or_invalid_seeds_and_unaligned_times(
    tmp_path, monkeypatch
):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    donor = Path(exp.cfg["dataset"])
    module = load_case_module("confirmation_dataset")
    earlier = tmp_path / "earlier.h5"
    with h5py.File(earlier, "x") as h:
        h.create_dataset("seed", data=[60003])
    defaults = {
        "batch_size": 2,
        "burn_in": 0.02,
        "duration": 0.04,
        "save_dt": 0.02,
        "dt": 0.01,
        "device": "cpu",
    }
    for i, seeds in enumerate(([], [60000, 60000], [30000], [60003], [60000.5], [-1])):
        target = tmp_path / f"invalid_seeds_{i}.h5"
        with pytest.raises(ValueError, match="seed"):
            module.generate_confirmation_dataset(
                target, donor, seeds=seeds, excluded_datasets=[earlier], **defaults
            )
        assert not target.exists() and not target.with_suffix(".partial.h5").exists()
    for i, change in enumerate(
        ({"dt": 0}, {"save_dt": 0.03}, {"duration": 0.01}, {"burn_in": float("nan")})
    ):
        target = tmp_path / f"invalid_time_{i}.h5"
        with pytest.raises(ValueError, match="time"):
            module.generate_confirmation_dataset(
                target, donor, seeds=[60000], **(defaults | change)
            )
        assert not target.exists() and not target.with_suffix(".partial.h5").exists()


def test_confirmation_resume_is_exact_and_refuses_changed_contract_or_completed_output(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    donor = Path(exp.cfg["dataset"])
    module = load_case_module("confirmation_dataset")
    output = tmp_path / "resumed.h5"
    config = {
        "seeds": [60000, 60001, 60002, 60003],
        "batch_size": 2,
        "burn_in": 0.02,
        "duration": 0.04,
        "save_dt": 0.02,
        "dt": 0.01,
        "device": "cpu",
    }
    partial_result = module.generate_confirmation_dataset(output, donor, max_batches=1, **config)
    assert not partial_result["complete"] and partial_result["completed_trajectories"] == 2
    assert not output.exists()
    partial = output.with_suffix(".partial.h5")
    digest = canonical.file_sha256(partial)
    with pytest.raises(ValueError, match="contract"):
        module.generate_confirmation_dataset(output, donor, **(config | {"dt": 0.005}))
    assert canonical.file_sha256(partial) == digest
    with h5py.File(donor, "r+") as h:
        original_mean = h["statistics/train_mean"][:]
        h["statistics/train_mean"][...] = original_mean + 1
    with pytest.raises(ValueError, match="contract"):
        module.generate_confirmation_dataset(output, donor, **config)
    assert canonical.file_sha256(partial) == digest
    with h5py.File(donor, "r+") as h:
        h["statistics/train_mean"][...] = original_mean
    result = module.generate_confirmation_dataset(output, donor, **config)
    assert result["complete"] and not partial.exists()
    full = tmp_path / "uninterrupted.h5"
    module.generate_confirmation_dataset(full, donor, **config)
    with h5py.File(output, "r") as a, h5py.File(full, "r") as b:
        for name in ("fields", "velocity_time_derivative", "time", "seed"):
            np.testing.assert_array_equal(a[name][:], b[name][:])
    with pytest.raises(FileExistsError, match="completed"):
        module.generate_confirmation_dataset(output, donor, **config)


def test_confirmation_refuses_impossible_partial_batch_progress(tmp_path, monkeypatch):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    module = load_case_module("confirmation_dataset")
    output = tmp_path / "bad_progress.h5"
    config = {
        "seeds": [60000, 60001, 60002, 60003],
        "batch_size": 2,
        "burn_in": 0.02,
        "duration": 0.04,
        "save_dt": 0.02,
        "dt": 0.01,
        "device": "cpu",
    }
    module.generate_confirmation_dataset(output, exp.cfg["dataset"], max_batches=1, **config)
    with h5py.File(output.with_suffix(".partial.h5"), "r+") as h:
        h.attrs["completed_trajectories"] = 3
    with pytest.raises(ValueError, match="progress"):
        module.generate_confirmation_dataset(output, exp.cfg["dataset"], **config)
    assert not output.exists()
