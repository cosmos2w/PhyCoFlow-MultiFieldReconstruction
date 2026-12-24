"""Stronger non-neural interpolation and explicitly labeled smoothing checks."""

import torch
from test_canonical_extension_numerics import case_module
from test_canonical_extension_physics import trajectory_batch


def test_fourier_cubic_interpolation_uses_sensors_only_and_nonperiodic_time():
    reconstruct = case_module("canonical_extension", "supplement").fourier_cubic_reconstruct
    Model = case_module("canonical_extension", "model").CanonicalDiffusion
    times = torch.linspace(0, 1, 17)
    x = torch.arange(64) * 2 * torch.pi / 64
    fields = (times[:, None] ** 3 * torch.cos(3 * x)[None])[None]
    batch = trajectory_batch(fields, times)
    model = Model(
        "ks",
        (17, 64),
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=[],
        training_timesteps=16,
    )
    expected = batch.target_fields.clone()
    batch.target_fields.fill_(float("nan"))
    pred = reconstruct(model, batch, times=times)
    torch.testing.assert_close(pred, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        pred.gather(1, batch.obs_indices[..., None]), batch.obs_values, atol=0, rtol=0
    )


def test_spatial_smoothing_preserves_observations_and_common_band_exposes_noise():
    from types import SimpleNamespace

    from phycoflow_reconstruction.data.normalization import FieldNormalizer

    module = case_module("canonical_extension", "supplement")
    Model = case_module("canonical_extension", "model").CanonicalDiffusion
    t = torch.linspace(0, 1, 17)
    x = torch.arange(64) * 2 * torch.pi / 64
    truth = torch.cos(3 * x)[None, None].expand(1, 17, 64)
    batch = trajectory_batch(truth, t)
    model = Model(
        "ks",
        (17, 64),
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=[],
        training_timesteps=16,
    )
    prediction = (truth + 0.1 * torch.cos(20 * x)[None, None]).reshape(1, -1, 1)
    smoothed = module.smooth_reconstruct(model, batch, prediction, grid=32)
    torch.testing.assert_close(smoothed, batch.target_fields, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        smoothed.gather(1, batch.obs_indices[..., None]), batch.obs_values, atol=0, rtol=0
    )
    data = SimpleNamespace(
        case="ks",
        normalizer=FieldNormalizer.identity(1),
        logical_shape=(17, 64),
        spec=SimpleNamespace(field_names=("u",)),
        times=t,
        metadata={"domain_length": 60.0},
    )
    metrics = module.common_band_metrics(data, prediction, batch, grids=[32])
    assert metrics["common32_normalized_mse"] < 1e-12
    assert metrics["common32_curvature_error"] < 1e-9
    assert metrics["tail32_power_fraction"] > 0.005


def test_supplement_retains_native_metrics_and_authenticates_resolution_choices(tmp_path):
    import pytest
    from test_canonical_extension_post import source_experiment

    evaluate = case_module("canonical_extension", "supplement_evaluation").evaluate_supplement
    ordinary = case_module("canonical_extension", "evaluation").evaluate_checkpoint
    exp = source_experiment(tmp_path)
    result = evaluate(
        exp,
        "Base/best.pt",
        tmp_path / "extra.json",
        split="test",
        mode="raw",
        common_grids=[16, 32],
        draws=1,
        batch_size=2,
    )
    original = ordinary(
        exp, "Base/best.pt", tmp_path / "native.json", split="test", draws=1, batch_size=2
    )
    assert result["complete"] is True
    for a, b in zip(result["rows"], original["rows"]):
        for key, value in b["metrics"].items():
            assert a["metrics"][key] == value
        assert "common32_curvature_error" in a["metrics"]
    with pytest.raises(ValueError, match="identity"):
        evaluate(
            exp,
            "Base/best.pt",
            tmp_path / "extra.json",
            split="test",
            mode="raw",
            common_grids=[16],
            draws=1,
            batch_size=2,
        )
    exp.data.close()


def test_brusselator_common_band_metrics_keep_both_fields_and_paired_context(tmp_path):
    from test_canonical_extension_training import engineering_dataset

    Data = case_module("canonical_extension", "training_data").CanonicalData
    module = case_module("canonical_extension", "supplement")
    data = Data(
        engineering_dataset(tmp_path, "brusselator"),
        case="brusselator",
        engineering_only=True,
        sensors=8,
    )
    batch = data.training_batch(3, seed=3)
    values = module.common_band_metrics(data, batch.target_fields, batch, grids=[8, 16])
    assert values["common16_v_gradient_error"].sum() == 0
    assert values["common8_u_normalized_mse"].sum() == 0
    assert all(torch.isfinite(v).all() and v.shape == (3,) for v in values.values())
    data.close()
