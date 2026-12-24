"""Independent analytic and refinement checks for the new canonical datasets."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch


def case_module(case, name="numerics"):
    path = Path(__file__).resolve().parents[1] / "cases" / case / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"extension_{case}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ks_preserves_constant_solution_and_matches_continuous_initial_fields():
    Solver = case_module("ks").KSSolver
    coarse, fine = Solver(64, dt=0.025), Solver(128, dt=0.025)
    left, right = coarse.initial([810, 811]), fine.initial([810, 811])
    torch.testing.assert_close(
        coarse.fields(left), fine.fields(right)[..., ::2], atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(coarse.initial([811, 810]), left.flip(0))
    constant = torch.fft.fft(torch.full((1, 64), 0.7, dtype=torch.float64))
    for _ in range(20):
        constant = coarse.step(constant)
    torch.testing.assert_close(
        coarse.fields(constant), torch.full((1, 1, 64), 0.7, dtype=torch.float64)
    )


def test_ks_rhs_matches_analytic_wave_and_energy_balance():
    solver = case_module("ks").KSSolver(64)
    k = 4 * 2 * math.pi / 60
    u = torch.sin(k * solver.x)[None, None]
    actual = solver.rhs(u)
    expected = (k * k - k**4) * u - 0.5 * k * torch.sin(2 * k * solver.x)[None, None]
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    energy_rate = (u * actual).mean()
    balance = ((k * torch.cos(k * solver.x)).square() - (k * k * u).square()).mean()
    torch.testing.assert_close(energy_rate, balance, atol=1e-12, rtol=1e-12)


def test_brusselator_preserves_equilibrium_and_matches_initial_fields_across_grids():
    Solver = case_module("brusselator").BrusselatorSolver
    coarse, fine = Solver(32), Solver(64)
    a, b = coarse.initial([10, 11]), fine.initial([10, 11])
    torch.testing.assert_close(a, b[..., ::2, ::2], atol=1e-12, rtol=1e-12)
    assert not torch.equal(a[0], a[1])
    torch.testing.assert_close(coarse.initial([11, 10]), a.flip(0))
    equilibrium = torch.ones(1, 2, 32, 32, dtype=torch.float64)
    equilibrium[:, 1] = 3
    torch.testing.assert_close(coarse.rhs(equilibrium), torch.zeros_like(equilibrium))
    torch.testing.assert_close(
        coarse.fields(coarse.step(equilibrium)), equilibrium, atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize(
    "case,n,steps", [("ks", 64, (0.1, 0.05, 0.025)), ("brusselator", 32, (0.04, 0.02, 0.01))]
)
def test_timestep_refinement_reduces_short_time_error(case, n, steps):
    module = case_module(case)
    Solver = module.KSSolver if case == "ks" else module.BrusselatorSolver
    duration = 2.0 if case == "ks" else 0.4
    fields = []
    for dt in steps:
        solver = Solver(n, dt=dt)
        state = solver.initial([900, 901])
        for _ in range(round(duration / dt)):
            state = solver.step(state)
        fields.append(solver.fields(state))
    coarse_error = (fields[0] - fields[2]).square().mean().sqrt()
    fine_error = (fields[1] - fields[2]).square().mean().sqrt()
    assert fine_error < 0.4 * coarse_error


def test_generated_dataset_uses_existing_reader_and_training_only_statistics(tmp_path):
    from phycoflow_reconstruction.data.h5_dataset import H5FieldDataset

    generate = case_module("canonical_extension", "data").generate_dataset
    path = tmp_path / "ks_engineering.h5"
    result = generate(
        path,
        case="ks",
        n=64,
        seeds=list(range(100, 106)),
        splits={"train": [0, 1, 2, 3], "validation": [4], "test": [5]},
        batch_size=2,
        burn_in=0,
        duration=0.1,
        save_dt=0.05,
        dt=0.025,
        device="cpu",
    )
    assert result["complete"] is True
    with h5py.File(path) as h:
        assert h["fields"].shape == (6, 3, 64, 1, 1, 1)
        values = h["fields"][:4].reshape(-1, 1)
        np.testing.assert_allclose(
            h["statistics/train_mean"][:], values.mean(0, dtype=np.float64), atol=1e-12
        )
        np.testing.assert_allclose(
            h["statistics/train_std"][:], values.std(0, dtype=np.float64), atol=1e-12
        )
        assert h.attrs["complete"]
    reader = H5FieldDataset(path, split="test", reconstruction_unit="space_time_trajectory")
    assert len(reader) == 1 and reader.data_spec.logical_shape == (3, 64)
    assert torch.isfinite(reader[0].values).all()
    reader.close()


def test_generation_resumes_exactly_and_preserves_completed_files(tmp_path):
    generate = case_module("canonical_extension", "data").generate_dataset
    settings = {
        "case": "brusselator",
        "n": 32,
        "seeds": list(range(300, 306)),
        "splits": {"train": [0, 1, 2, 3], "validation": [4], "test": [5]},
        "batch_size": 2,
        "burn_in": 0.02,
        "duration": 0.04,
        "save_dt": 0.02,
        "dt": 0.01,
        "device": "cpu",
    }
    resumed, uninterrupted = tmp_path / "resumed.h5", tmp_path / "uninterrupted.h5"
    first = generate(resumed, max_batches=1, **settings)
    assert first["complete"] is False and first["completed_trajectories"] == 2
    assert not resumed.exists()
    with pytest.raises(ValueError, match="identity"):
        generate(resumed, **{**settings, "seeds": list(range(400, 406))})
    generate(resumed, **settings)
    generate(uninterrupted, **settings)
    with h5py.File(resumed) as a, h5py.File(uninterrupted) as b:
        np.testing.assert_array_equal(a["fields"][:], b["fields"][:])
        np.testing.assert_array_equal(a["statistics/train_mean"][:], b["statistics/train_mean"][:])
    before = resumed.read_bytes()
    with pytest.raises(FileExistsError):
        generate(resumed, **settings)
    assert resumed.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"seeds": [1, 1, 2, 3, 4, 5]},
        {"splits": {"train": [0, 1, 2, 3], "validation": [3], "test": [5]}},
        {"splits": {"train": [], "validation": [0, 1, 2, 3, 4], "test": [5]}},
        {"dt": 0.03},
        {"save_dt": 0},
        {"duration": float("nan")},
        {"batch_size": 0},
        {"max_batches": 0},
        {"n": 64.5},
    ],
)
def test_invalid_generation_contract_fails_before_creating_artifacts(tmp_path, change):
    settings = {
        "case": "ks",
        "n": 64,
        "seeds": list(range(100, 106)),
        "splits": {"train": [0, 1, 2, 3], "validation": [4], "test": [5]},
        "batch_size": 2,
        "burn_in": 0,
        "duration": 0.1,
        "save_dt": 0.05,
        "dt": 0.025,
        "device": "cpu",
    }
    generate = case_module("canonical_extension", "data").generate_dataset
    with pytest.raises(ValueError):
        generate(tmp_path / "new" / "invalid.h5", **{**settings, **change})
    assert not (tmp_path / "new").exists()


def test_numerical_audit_preserves_failures_and_authenticates_fixed_settings(tmp_path):
    audit = case_module("canonical_extension", "audit").audit_case
    settings = {
        "case": "ks",
        "n": 64,
        "dt": 0.025,
        "burn_in": 0,
        "duration": 0.1,
        "save_dt": 0.05,
        "seeds": [501, 502],
        "device": "cpu",
    }
    good = audit(tmp_path / "good.json", **settings)
    assert good["passed"] and good["engineering_only"]
    assert set(good["comparisons"]) == {"time_refinement", "space_refinement"}
    assert good["saved_frames"] == 3
    failed = audit(tmp_path / "strict.json", **settings, mean_tolerance=0, max_tolerance=0)
    assert failed["passed"] is False
    assert (tmp_path / "strict.json").is_file()
    with pytest.raises(FileExistsError):
        audit(tmp_path / "good.json", **settings)


def test_generator_archives_executed_source_and_rejects_changed_resume_archive(tmp_path):
    generate = case_module("canonical_extension", "data").generate_dataset
    path = tmp_path / "source_bound.h5"
    settings = {
        "case": "ks",
        "n": 64,
        "seeds": list(range(600, 606)),
        "splits": {"train": [0, 1, 2, 3], "validation": [4], "test": [5]},
        "batch_size": 2,
        "burn_in": 0,
        "duration": 0.1,
        "save_dt": 0.05,
        "dt": 0.025,
        "device": "cpu",
    }
    generate(path, **settings, max_batches=1)
    archive = path.with_suffix(".sources.json")
    contents = archive.read_bytes()
    assert "ks/numerics.py" in json.loads(contents)
    archive.write_bytes(contents + b" ")
    with pytest.raises(ValueError, match="source archive"):
        generate(path, **settings)
    archive.write_bytes(contents)
    receipt = generate(path, **settings)
    assert receipt["source_archive_sha256"] == hashlib.sha256(contents).hexdigest()
