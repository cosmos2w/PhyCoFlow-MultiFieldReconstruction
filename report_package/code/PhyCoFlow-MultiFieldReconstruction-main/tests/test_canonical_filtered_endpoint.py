"""Trainable filtered endpoints retain the archived observation contract."""

import pytest
import torch
from test_canonical_extension_numerics import case_module
from test_canonical_extension_training import engineering_dataset


def problem(tmp_path):
    data = case_module("canonical_extension", "training_data").CanonicalData(
        engineering_dataset(tmp_path, "brusselator"),
        case="brusselator",
        device="cpu",
        engineering_only=True,
        sensors=8,
    )
    model = case_module("canonical_extension", "model").CanonicalDiffusion(
        "brusselator",
        data.logical_shape,
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=[],
        training_timesteps=16,
    )
    return data, model, data.training_batch(2, seed=333)


def test_trainable_filter_matches_archived_control_and_restores_sensors(tmp_path):
    endpoint = case_module("canonical_filtered", "endpoint").filtered_endpoint
    reference = case_module("canonical_extension", "supplement").smooth_reconstruct
    data, model, batch = problem(tmp_path)
    try:
        prediction = torch.randn(
            batch.target_fields.shape, generator=torch.Generator().manual_seed(41)
        )
        actual = endpoint(model, batch, prediction, grid=8)
        expected = reference(model, batch, prediction, grid=8)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        observed = actual.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2))[:, :, :1]
        torch.testing.assert_close(observed, batch.obs_values, atol=0, rtol=0)
    finally:
        data.close()


def test_filter_gradient_matches_directional_difference_and_observed_loss_is_constant(tmp_path):
    endpoint = case_module("canonical_filtered", "endpoint").filtered_endpoint
    data, model, batch = problem(tmp_path)
    try:
        generator = torch.Generator().manual_seed(42)
        prediction = torch.randn(
            batch.target_fields.shape, generator=generator, dtype=torch.float64
        )
        prediction.requires_grad_()
        direction = torch.randn(prediction.shape, generator=generator, dtype=torch.float64)
        weights = torch.randn(prediction.shape, generator=generator, dtype=torch.float64)
        actual = endpoint(model, batch, prediction, grid=8)
        derivative = torch.autograd.grad((actual * weights).sum(), prediction, retain_graph=True)[0]
        assert torch.isfinite(derivative).all() and derivative.norm() > 0
        eps = 1e-5
        plus = endpoint(model, batch, prediction + eps * direction, grid=8)
        minus = endpoint(model, batch, prediction - eps * direction, grid=8)
        numeric = ((plus - minus) * weights).sum() / (2 * eps)
        torch.testing.assert_close((derivative * direction).sum(), numeric, atol=1e-8, rtol=1e-8)
        observed = actual.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2))[:, :, :1]
        sensor_derivative = torch.autograd.grad(observed.sum(), prediction)[0]
        assert torch.count_nonzero(sensor_derivative) == 0
    finally:
        data.close()


def test_filter_rejects_undeclared_case_grid_and_endpoint_shape(tmp_path):
    endpoint = case_module("canonical_filtered", "endpoint").filtered_endpoint
    data, model, batch = problem(tmp_path)
    try:
        for grid in (True, 0, 3, 8.5, 64):
            with pytest.raises(ValueError, match="grid"):
                endpoint(model, batch, batch.target_fields, grid=grid)
        with pytest.raises(ValueError, match="shape"):
            endpoint(model, batch, batch.target_fields[:, :, :1], grid=8)
        model.case = "ks"
        with pytest.raises(ValueError, match="Brusselator"):
            endpoint(model, batch, batch.target_fields, grid=8)
    finally:
        data.close()


def test_filtered_ddim_endpoint_reaches_denoiser_and_excludes_dense_conditioning(tmp_path):
    from dataclasses import replace

    endpoint = case_module("canonical_filtered", "endpoint").filtered_endpoint
    model_inputs = case_module("canonical_extension", "model").model_inputs
    data, model, batch = problem(tmp_path)
    try:

        def reconstruct(value):
            prediction = model.differentiable_reconstruct(
                model_inputs(value), steps=2, generator=torch.Generator().manual_seed(43)
            )
            return endpoint(model, value, prediction, grid=8)

        actual = reconstruct(batch)
        changed = replace(
            batch,
            target_fields=torch.full_like(batch.target_fields, float("nan")),
            metadata={
                "query_indices": batch.metadata["query_indices"],
                "physics": "excluded",
                "dense_context": "excluded",
            },
        )
        torch.testing.assert_close(reconstruct(changed), actual, atol=0, rtol=0)
        loss = (actual - batch.target_fields).square().mean()
        derivatives = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
        active = [value for value in derivatives if value is not None]
        assert active and all(torch.isfinite(value).all() for value in active)
        assert sum(value.square().sum() for value in active) > 0
    finally:
        data.close()


def test_native_256_filter_preserves_low_modes_and_removes_high_mode_gradient():
    from phycoflow_reconstruction.contracts import FieldSample
    from phycoflow_reconstruction.data.sensor_protocols import (
        SensorProtocol,
        build_observation_batch,
    )

    endpoint = case_module("canonical_filtered", "endpoint").filtered_endpoint
    reference = case_module("canonical_extension", "supplement").smooth_reconstruct
    axis = torch.arange(256, dtype=torch.float64) / 256
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    low = torch.cos(2 * torch.pi * (5 * x + 3 * y))
    high = torch.cos(2 * torch.pi * 40 * x)
    fields = torch.stack((torch.sin(2 * torch.pi * x), low), -1).reshape(-1, 2)
    coordinates = torch.stack((y, x), -1).reshape(-1, 2)
    sample = FieldSample(
        fields,
        coordinates,
        coordinates,
        torch.tensor(0.0),
        "analytic",
        0,
        torch.ones(1),
        ("u", "v"),
        (256, 256),
    )
    batch = build_observation_batch(
        [sample], SensorProtocol(name="random_uniform", field_counts={"u": 128}, seed=42)
    )
    model = case_module("canonical_extension", "model").CanonicalDiffusion(
        "brusselator",
        (256, 256),
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=[],
        training_timesteps=16,
    )
    amplitudes = torch.tensor([1.0, 0.3], dtype=torch.float64, requires_grad=True)
    prediction = torch.stack(
        (fields[:, 0], (amplitudes[0] * low + amplitudes[1] * high).flatten()), -1
    )[None]
    actual = endpoint(model, batch, prediction)
    torch.testing.assert_close(actual, reference(model, batch, prediction, grid=32), atol=0, rtol=0)
    torch.testing.assert_close(actual[0, :, 1], low.flatten(), atol=1e-13, rtol=1e-13)
    derivative = torch.autograd.grad(actual[:, :, 1].square().mean(), amplitudes)[0]
    torch.testing.assert_close(
        derivative, torch.tensor([1.0, 0.0], dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
