"""Observation-only residual diffusion; strong interpolation remains a control."""

from dataclasses import replace

import pytest
import torch
from test_canonical_extension_physics import trajectory_batch


def example():
    times = torch.arange(9, dtype=torch.float32) * 0.25
    x = torch.arange(64) * (2 * torch.pi / 64)
    fields = ((1 + times[:, None] ** 3) * x.sin())[None]
    return times, trajectory_batch(fields, times)


def make_model(times, scale=0.01):
    from cases.canonical_residual.model import KSResidualDiffusion

    return KSResidualDiffusion(
        (len(times), 64),
        times=times,
        residual_scale=scale,
        base_channels=4,
        channel_multipliers=(1, 2),
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=(),
        training_timesteps=16,
    )


def test_zero_residual_is_exact_strong_interpolation_without_target_access():
    from cases.canonical_extension.model import CanonicalDiffusion
    from cases.canonical_extension.supplement import fourier_cubic_reconstruct

    times, batch = example()
    model = make_model(times)
    control_model = CanonicalDiffusion(
        "ks",
        (9, 64),
        base_channels=4,
        channel_multipliers=(1, 2),
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=(),
        training_timesteps=16,
    )
    expected = fourier_cubic_reconstruct(control_model, batch, times=times)
    poisoned = replace(
        batch,
        target_fields=torch.full_like(batch.target_fields, float("nan")),
        metadata={**batch.metadata, "dense_context": torch.full_like(expected, float("nan"))},
    )
    result = model.decode_residual(poisoned, torch.zeros_like(expected))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        result.gather(1, batch.obs_indices[..., None]), batch.obs_values, rtol=0, atol=0
    )


def test_native_training_and_seeded_sampling_have_finite_gradients_and_exact_sensors():
    times, batch = example()
    model = make_model(times)
    native = model.training_loss(batch).total
    prediction = model.differentiable_reconstruct(
        batch, steps=2, generator=torch.Generator().manual_seed(22)
    )
    poisoned = replace(batch, target_fields=torch.full_like(batch.target_fields, float("nan")))
    replay = model.differentiable_reconstruct(
        poisoned, steps=2, generator=torch.Generator().manual_seed(22)
    )
    torch.testing.assert_close(prediction, replay, rtol=0, atol=0)
    torch.testing.assert_close(
        prediction.gather(1, batch.obs_indices[..., None]), batch.obs_values, rtol=0, atol=0
    )
    (native + (prediction - batch.target_fields).square().mean()).backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_residual_scale_must_be_positive_and_finite(scale):
    times, _ = example()
    with pytest.raises(ValueError, match="scale"):
        make_model(times, scale)
