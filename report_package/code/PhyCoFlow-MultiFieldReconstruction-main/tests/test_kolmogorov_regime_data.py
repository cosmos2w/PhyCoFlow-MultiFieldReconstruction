"""Shifted DNS keeps source normalization and cannot become an adaptation training set."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_shifted_generator_records_actual_Re_copies_normalization_and_disables_training(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    reference = Path(exp.cfg["dataset"])
    before = canonical.file_sha256(reference)
    generate = load_case_module("regime_dataset").generate_regime_dataset
    for reynolds in (30.0, 60.0):
        output = tmp_path / f"regime_{reynolds:g}.h5"
        result = generate(
            output,
            reference,
            seeds=[61000, 61001],
            reynolds=reynolds,
            batch_size=2,
            burn_in=0.02,
            duration=0.04,
            save_dt=0.02,
            dt=0.01,
            device="cpu",
        )
        assert result["complete"]
        with h5py.File(output, "r") as h, h5py.File(reference, "r") as donor:
            assert h["splits/train"].size == h["splits/validation"].size == 0
            np.testing.assert_array_equal(h["splits/test"][:], [0, 1])
            np.testing.assert_array_equal(h["conditions"][:], [[reynolds, 1, 4]] * 2)
            assert json.loads(h["metadata/json"][()])["Re"] == reynolds
            for key in ("statistics/train_mean", "statistics/train_std"):
                np.testing.assert_array_equal(h[key][:], donor[key][:])
            assert np.isfinite(h["fields"][:]).all()
        reader = load_case_module("regime_data").RegimeData
        data = reader(
            output, reference, reynolds=reynolds, device="cpu", sensors=8, reference_lattice=8
        )
        batch = next(data.evaluation_batches("test", snapshots=1, batch_size=2))
        assert batch.target_fields.shape == (2, 256, 3)
        assert (batch.metadata["sample_context"]["conditions"][:, 0] == reynolds).all()
        with pytest.raises(ValueError, match="training"):
            data.training_batch(1, seed=4)
        with pytest.raises(ValueError, match="Reynolds"):
            reader(output, reference, reynolds=40, device="cpu", sensors=8, reference_lattice=8)
    assert canonical.file_sha256(reference) == before


def test_regime_generation_resumes_exactly_and_keeps_refinement_normalization(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    generate = load_case_module("regime_dataset").generate_regime_dataset
    reference = Path(exp.cfg["dataset"])
    config = {
        "seeds": [61000, 61001, 61002, 61003],
        "reynolds": 30.0,
        "batch_size": 2,
        "burn_in": 0.02,
        "duration": 0.04,
        "save_dt": 0.02,
        "dt": 0.01,
        "device": "cpu",
    }
    output = tmp_path / "resumed.h5"
    partial = output.with_suffix(".partial.h5")
    result = generate(output, reference, max_batches=1, **config)
    assert result["complete"] is False and result["completed_trajectories"] == 2
    digest = canonical.file_sha256(partial)
    for change in ({"reynolds": 60.0}, {"n": 32}, {"dt": 0.005}):
        with pytest.raises(ValueError, match="contract"):
            generate(output, reference, **(config | change))
        assert canonical.file_sha256(partial) == digest
    generate(output, reference, **config)
    uninterrupted = tmp_path / "uninterrupted.h5"
    generate(uninterrupted, reference, **config)
    with h5py.File(output, "r") as a, h5py.File(uninterrupted, "r") as b:
        for key in ("fields", "velocity_time_derivative", "time", "conditions", "seed"):
            np.testing.assert_array_equal(a[key][:], b[key][:])
    with pytest.raises(FileExistsError, match="completed"):
        generate(output, reference, **config)
    refined = tmp_path / "refined.h5"
    generate(refined, reference, **(config | {"n": 32}))
    data = load_case_module("regime_data").RegimeData(
        refined, reference, reynolds=30, device="cpu", sensors=8, reference_lattice=8
    )
    assert data.n == 32
    torch.testing.assert_close(data.normalizer.scale, exp.data.normalizer.scale, rtol=0, atol=0)
    solver = load_case_module("simulation").KolmogorovSolver(32, dt=0.01, reynolds=30, device="cpu")
    state = solver.initial(config["seeds"][:2])
    for _ in range(2):
        state = solver.step(state)
    expected = solver.fields(state).permute(0, 2, 3, 1).float().reshape(2, 1024, 3)
    torch.testing.assert_close(data.fields[:2, 0], expected, rtol=0, atol=0)
    rhs = solver.nonlinear(state) - solver.k2 / 30 * state
    expected_dt = (
        torch.stack(solver.velocity(rhs), 1).permute(0, 2, 3, 1).float().reshape(2, 1024, 2)
    )
    torch.testing.assert_close(data.velocity_derivatives[:2, 0], expected_dt, rtol=0, atol=0)


def test_regime_contract_rejects_bad_seeds_parameters_progress_and_mislabeled_conditions(
    tmp_path, monkeypatch
):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    generate = load_case_module("regime_dataset").generate_regime_dataset
    config = {
        "seeds": [61000, 61001, 61002, 61003],
        "reynolds": 30.0,
        "batch_size": 2,
        "burn_in": 0.02,
        "duration": 0.04,
        "save_dt": 0.02,
        "dt": 0.01,
        "device": "cpu",
    }
    for index, change in enumerate(
        (
            {"seeds": [30000]},
            {"seeds": [61000, 61000]},
            {"reynolds": 0},
            {"reynolds": float("nan")},
            {"n": 17},
            {"dt": 0.003},
        )
    ):
        output = tmp_path / f"bad_{index}.h5"
        with pytest.raises(ValueError):
            generate(output, exp.cfg["dataset"], **(config | change))
        assert not output.exists() and not output.with_suffix(".partial.h5").exists()
    partial_output = tmp_path / "progress.h5"
    generate(partial_output, exp.cfg["dataset"], **config, max_batches=1)
    with h5py.File(partial_output.with_suffix(".partial.h5"), "r+") as h:
        h.attrs["completed_trajectories"] = 3
    with pytest.raises(ValueError, match="progress"):
        generate(partial_output, exp.cfg["dataset"], **config)
    mislabeled = tmp_path / "mislabeled.h5"
    generate(mislabeled, exp.cfg["dataset"], **config)
    with h5py.File(mislabeled, "r+") as h:
        h["conditions"][0, 0] = 40
    with pytest.raises(ValueError, match="conditions"):
        load_case_module("regime_data").RegimeData(
            mislabeled,
            exp.cfg["dataset"],
            reynolds=30,
            device="cpu",
            sensors=8,
            reference_lattice=8,
        )
