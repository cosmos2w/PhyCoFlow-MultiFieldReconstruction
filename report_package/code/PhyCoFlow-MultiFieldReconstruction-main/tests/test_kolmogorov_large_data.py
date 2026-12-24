"""Large DNS generation is bounded, resumable, and training-normalized."""

import json

import h5py
import numpy as np
import pytest

from test_kolmogorov_physics import load_case_module


def test_large_dns_resumes_batches_and_fits_statistics_on_training_only(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("large_dataset")
    path = tmp_path / "dns.h5"
    settings = dict(
        n=16,
        trajectories=12,
        batch_size=4,
        burn_in=0.02,
        duration=0.04,
        save_dt=0.02,
        dt=0.01,
        seed=30000,
        device="cpu",
    )
    first = module.generate_large_dataset(path, **settings, max_batches=1)
    assert first["completed_trajectories"] == 4
    assert not path.exists()
    with pytest.raises(ValueError, match="configuration"):
        module.generate_large_dataset(path, **{**settings, "seed": 30001})
    module.generate_large_dataset(path, **settings)
    with h5py.File(path) as h:
        fields = h["fields"][:]
        assert fields.shape == (12, 3, 256, 1, 1, 3)
        ids = h["splits/train"][:]
        np.testing.assert_allclose(
            h["statistics/train_mean"][:], fields[ids].mean((0, 1, 2, 3, 4), dtype=np.float64)
        )
        np.testing.assert_allclose(
            h["statistics/train_std"][:], fields[ids].std((0, 1, 2, 3, 4), dtype=np.float64)
        )
        assert np.isfinite(h["velocity_time_derivative"][:]).all()
        assert (
            json.loads(h["metadata/json"][()])["temporal_derivative_source"]
            == "DNS_instantaneous_vorticity_RHS"
        )
        assert h.attrs["complete"]
    with pytest.raises(FileExistsError):
        module.generate_large_dataset(path, **settings)


def test_scale_batches_keep_sensor_information_fixed_and_label_dns_derivatives(
    tmp_path, monkeypatch
):
    from pathlib import Path
    import torch

    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    module = load_case_module("large_dataset")
    path = tmp_path / "dns.h5"
    module.generate_large_dataset(
        path,
        n=16,
        trajectories=12,
        batch_size=4,
        burn_in=0.02,
        duration=0.04,
        save_dt=0.02,
        dt=0.01,
        device="cpu",
    )
    scale = load_case_module("scale_data")
    data = scale.ScaleData(path, device="cpu", sensors=8, sensor_lattice=8)
    batch = data.training_batch(4, seed=11)
    assert torch.equal(batch.obs_indices[:, :8], batch.obs_indices[:, 8:])
    assert bool((batch.obs_indices % 2 == 0).all())
    assert bool(((batch.obs_indices // 16) % 2 == 0).all())
    assert batch.metadata["temporal_derivative_source"] == "DNS_instantaneous_vorticity_RHS"
    assert batch.metadata["sample_context"]["physics"]["temporal_derivative"].shape == (4, 256, 3)
    assert batch.obs_field_ids.max() == 1
