"""The fresh-data reader binds the donor and never supplies training batches."""

import json

import h5py
import pytest
import torch
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_confirmation_reader_preserves_batches_and_rejects_changed_donor_contract(
    tmp_path, monkeypatch
):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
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
    reader = load_case_module("confirmation_reader").ConfirmationData
    options = {"device": "cpu", "sensors": 8, "reference_lattice": 8}
    data = reader(target, exp.cfg["dataset"], **options)
    original = load_case_module("stress_data").StressData(target, **options)
    actual = data.batch([0, 1], [1, 1], seed=2027)
    expected = original.batch([0, 1], [1, 1], seed=2027)
    for key in ("target_fields", "obs_values", "obs_coords", "obs_indices"):
        assert torch.equal(getattr(actual, key), getattr(expected, key))
    assert len(list(data.evaluation_batches("test", snapshots=1, batch_size=2))) == 1
    with pytest.raises(ValueError, match="held-out"):
        data.training_batch(1, seed=1)
    with pytest.raises(ValueError, match="confirmation"):
        reader(exp.cfg["dataset"], exp.cfg["dataset"], **options)
    with h5py.File(target, "r+") as h:
        original_mean = h["statistics/train_mean"][:]
        h["statistics/train_mean"][...] = original_mean + 1
    with pytest.raises(ValueError, match="normalization"):
        reader(target, exp.cfg["dataset"], **options)
    with h5py.File(target, "r+") as h:
        h["statistics/train_mean"][...] = original_mean
        h["seed"][0] = 30000
        metadata = json.loads(h["metadata/json"][()])
        metadata["seeds"][0] = 30000
        h["metadata/json"][()] = json.dumps(metadata)
    with pytest.raises(ValueError, match="overlap"):
        reader(target, exp.cfg["dataset"], **options)
