"""Observation conditioning must respect periodicity and never use dense targets."""

import torch
from test_kolmogorov_physics import load_case_module


def test_periodic_context_preserves_constants_and_translates_across_seams():
    module = load_case_module("scale_model")
    values = torch.zeros(2, 3, 32, 32)
    mask = torch.zeros_like(values)
    mask[:, :2, [0, 8, 24], [0, 9, 25]] = 1
    values[:, 0] = mask[:, 0] * 2
    values[:, 1] = mask[:, 1] * -3
    context = module.periodic_observation_context(values, mask, bandwidth=0.8)
    torch.testing.assert_close(
        context[:, 0], torch.full_like(context[:, 0], 2), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        context[:, 1], torch.full_like(context[:, 1], -3), atol=1e-4, rtol=1e-4
    )
    assert torch.count_nonzero(context[:, 2]) == 0
    shifted = module.periodic_observation_context(
        values.roll(7, -1), mask.roll(7, -1), bandwidth=0.8
    )
    torch.testing.assert_close(shifted, context.roll(7, -1), atol=1e-4, rtol=1e-4)


def test_periodic_diffusion_inference_is_target_free_and_exact_at_sensors():
    from dataclasses import replace

    from test_kolmogorov_physics import laminar_batch

    torch.set_num_threads(2)
    module = load_case_module("scale_model")
    model = module.PeriodicContextDiffusion(
        3,
        (32, 32),
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=8,
        attention_levels=[],
    )
    batch = laminar_batch()
    batch.target_fields = batch.target_fields.float()
    a = model.differentiable_reconstruct(
        replace(batch, target_fields=None), steps=3, generator=torch.Generator().manual_seed(19)
    )
    b = model.differentiable_reconstruct(
        replace(batch, target_fields=torch.randn_like(batch.target_fields)),
        steps=3,
        generator=torch.Generator().manual_seed(19),
    )
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(
        a[0, batch.obs_indices[0], batch.obs_field_ids[0]], batch.obs_values[0, :, 0]
    )
    loss = model.training_loss(batch).total
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(
        m.padding_mode == "circular" for m in model.modules() if isinstance(m, torch.nn.Conv2d)
    )
