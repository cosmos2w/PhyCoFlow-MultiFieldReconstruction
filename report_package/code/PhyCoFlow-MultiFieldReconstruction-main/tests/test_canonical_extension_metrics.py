"""Independent physical characterization, per trajectory, in physical units."""

import pytest
import torch
from test_canonical_extension_numerics import case_module
from test_canonical_extension_training import engineering_dataset


def test_ks_metrics_distinguish_equal_energy_wrong_dynamics_without_time_wrap():
    metrics = case_module("canonical_extension", "metrics").ks_metrics
    t = torch.linspace(0, 2, 17, dtype=torch.float64)
    x = torch.arange(64, dtype=torch.float64) * 60 / 64
    ref = torch.sin(2 * torch.pi * x[None] / 60 - 0.8 * t[:, None])[None]
    same = metrics(ref, ref, times=t, domain_length=60.0, field_scale=1.0)
    for key, value in same.items():
        assert value.shape == (1,) and torch.isfinite(value).all()
        if key.endswith("error") or key == "normalized_mse":
            assert value.abs().max() < 1e-20, key
    pred = torch.sin(2 * torch.pi * x[None] / 60 + 0.8 * t[:, None])[None]
    result = metrics(pred, ref, times=t, domain_length=60.0, field_scale=1.0)
    assert result["energy_relative_error"] < 1e-12
    assert result["spectrum_relative_error"] < 1e-12
    assert result["derivative_composite_error"] > 0.1
    assert result["temporal_derivative_error"] > 0.1
    assert result["normalized_mse"] > 0.1


def test_brusselator_metrics_detect_unobserved_field_and_reaction_errors():
    metrics = case_module("canonical_extension", "metrics").brusselator_metrics
    x = torch.arange(32, dtype=torch.float64) * 20 / 32
    y, x = torch.meshgrid(x, x, indexing="ij")
    ref = torch.stack(
        (1 + 0.1 * torch.sin(2 * torch.pi * x / 20), 3 + 0.2 * torch.cos(2 * torch.pi * y / 20))
    )[None]
    temporal = torch.zeros_like(ref)
    same = metrics(
        ref, ref, temporal_derivative=temporal, domain_length=20.0, field_scales=[1.0, 1.0]
    )
    for key, value in same.items():
        assert value.shape == (1,) and torch.isfinite(value).all()
        if key.endswith(("error", "normalized_mse")):
            assert value.abs().max() < 1e-20, key
    pred = ref.clone()
    pred[:, 1] = 3 + 0.2 * torch.cos(4 * torch.pi * y / 20)
    result = metrics(
        pred, ref, temporal_derivative=temporal, domain_length=20.0, field_scales=[1.0, 1.0]
    )
    assert result["u_normalized_mse"] == 0
    assert result["v_gradient_error"] > 1
    assert result["reaction_rate_error"] > 0
    assert result["mean_concentration_error"] < 1e-20
    assert result["positivity_violation_fraction"] == 0


@pytest.mark.parametrize("case", ["ks", "brusselator"])
def test_batch_metrics_use_native_physical_fields_and_trajectory_units(tmp_path, case):
    Data = case_module("canonical_extension", "training_data").CanonicalData
    data = Data(engineering_dataset(tmp_path, case), case=case, engineering_only=True, sensors=8)
    batch = data.training_batch(3, seed=44)
    metrics = case_module("canonical_extension", "metrics").batch_metrics(
        data, batch.target_fields, batch
    )
    assert metrics["normalized_mse"].shape == (3,)
    assert metrics["normalized_mse"].sum() == 0
    assert all(torch.isfinite(value).all() for value in metrics.values())
    data.close()
