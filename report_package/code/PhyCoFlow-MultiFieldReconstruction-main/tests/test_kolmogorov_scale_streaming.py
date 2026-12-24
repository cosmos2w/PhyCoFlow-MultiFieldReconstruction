"""CPU-staged storage must not change the scientific experiment's batches."""

from pathlib import Path

import torch
from test_kolmogorov_physics import load_case_module


def test_cpu_staging_preserves_all_observations_targets_and_assisted_labels(tmp_path, monkeypatch):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    path = tmp_path / "dns.h5"
    load_case_module("large_dataset").generate_large_dataset(
        path,
        n=16,
        trajectories=12,
        batch_size=4,
        burn_in=0.02,
        duration=0.08,
        save_dt=0.02,
        dt=0.01,
        device="cpu",
    )
    original = load_case_module("scale_data")
    staged = load_case_module("scale_streaming")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    left = original.ScaleData(path, device=device, sensors=8, sensor_lattice=8)
    right = staged.CPUStagedScaleData(path, device=device, sensors=8, sensor_lattice=8)
    assert right.fields.device.type == "cpu"
    assert right.velocity_derivatives.device.type == "cpu"
    for seed in (142, 143, 200142):
        a, b = left.training_batch(4, seed=seed), right.training_batch(4, seed=seed)
        for key in (
            "obs_values",
            "obs_coords",
            "obs_indices",
            "obs_field_ids",
            "obs_valid_mask",
            "query_coords",
            "query_valid_mask",
            "target_fields",
        ):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), rtol=0, atol=0)
        assert a.sample_ids == b.sample_ids
        for key in ("frames", "trajectory_ids", "temporal_derivative_source"):
            assert a.metadata[key] == b.metadata[key]
        torch.testing.assert_close(
            a.metadata["sample_context"]["physics"]["temporal_derivative"],
            b.metadata["sample_context"]["physics"]["temporal_derivative"],
            rtol=0,
            atol=0,
        )
