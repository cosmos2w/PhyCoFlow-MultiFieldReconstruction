"""Velocity parameterization stays bounded at the low-SNR sampling endpoint."""

from dataclasses import replace

import torch
from test_kolmogorov_physics import laminar_batch

from phycoflow_reconstruction.models.generative.diffusion_pde import DiffusionPDEModel


def test_zero_velocity_predictor_has_bounded_clean_reconstruction_and_clamps_sensors():
    model = DiffusionPDEModel(3, (32, 32), hidden_channels=8, prediction_type="v")
    for parameter in model.parameters():
        parameter.data.zero_()
    batch = laminar_batch()
    batch.target_fields = batch.target_fields.float()
    pred = model.differentiable_reconstruct(
        replace(batch, target_fields=None), steps=1, generator=torch.Generator().manual_seed(19)
    )
    noise = torch.randn((1, 3, 32, 32), generator=torch.Generator().manual_seed(19))
    expected = (model.alpha_bar[-1].sqrt() * noise).reshape(1, 3, -1).transpose(1, 2)
    for i in range(batch.obs_indices.shape[1]):
        expected[0, batch.obs_indices[0, i], batch.obs_field_ids[0, i]] = batch.obs_values[0, i, 0]
    assert torch.allclose(pred, expected, atol=1e-6)
    loss = model.training_loss(batch).total
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
