"""Periodic, observation-conditioned diffusion for the high-resolution study."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from phycoflow_reconstruction.contracts import LossBundle
from phycoflow_reconstruction.data.observations import rasterize_observations, reshape_full_target
from phycoflow_reconstruction.models.generative.diffusion_pde import DiffusionPDEModel


def periodic_observation_context(values, mask, *, bandwidth=0.35):
    """Normalized periodic Gaussian interpolation using observed values only.

    Bandwidth is in physical radians on [0,2pi)^2, not in grid pixels. Unobserved
    channels remain exactly zero. This is conditioning, not a recovered target.
    """
    if bandwidth <= 0 or values.shape != mask.shape or values.ndim != 4:
        raise ValueError("context needs [B,C,H,W] values/mask and positive bandwidth")
    h, w = values.shape[-2:]
    ky = torch.fft.fftfreq(h, d=1 / h, device=values.device, dtype=values.dtype)
    kx = torch.fft.rfftfreq(w, d=1 / w, device=values.device, dtype=values.dtype)
    kernel = torch.exp(-0.5 * bandwidth**2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    numerator = torch.fft.irfft2(torch.fft.rfft2(values * mask) * kernel, s=(h, w))
    denominator = torch.fft.irfft2(torch.fft.rfft2(mask) * kernel, s=(h, w))
    return numerator / denominator.clamp_min(1e-8)


class PeriodicContextDiffusion(DiffusionPDEModel):
    """v-prediction U-Net with periodic boundaries and dense observation context.

    Sampling imposes forward-noised observations at each intermediate noise level,
    and exact clean observations at the final endpoint. The original pilot adapter
    and its checkpoint semantics remain untouched.
    """

    def __init__(self, num_fields, logical_shape, *, context_bandwidth=0.35, **settings):
        super().__init__(
            num_fields, logical_shape, backbone="conditional_unet", prediction_type="v", **settings
        )
        self.context_bandwidth = float(context_bandwidth)
        if self.context_bandwidth <= 0:
            raise ValueError("context bandwidth must be positive")
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                module.padding_mode = "circular"

    def conditioning(self, batch):
        values, mask = rasterize_observations(batch, self.num_fields)
        context = periodic_observation_context(values, mask, bandwidth=self.context_bandwidth)
        return values, mask, context

    def training_loss(self, batch):
        target = reshape_full_target(batch)
        _, mask, context = self.conditioning(batch)
        timestep = torch.randint(self.training_timesteps, (target.shape[0],), device=target.device)
        alpha = self.alpha_bar[timestep].to(target)[:, None, None, None]
        noise = torch.randn_like(target)
        state = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        prediction = self.denoiser(
            state, context, mask, timestep.to(target.dtype) / (self.training_timesteps - 1)
        )
        objective = alpha.sqrt() * noise - (1 - alpha).sqrt() * target
        loss = F.mse_loss(prediction, objective)
        return LossBundle(loss, {"diffusion_v_mse": loss})

    def differentiable_reconstruct(self, batch, *, steps=8, generator=None):
        if steps < 1:
            raise ValueError("sampling steps must be positive")
        values, mask, context = self.conditioning(batch)
        initial_noise = torch.randn(
            values.shape, device=values.device, dtype=values.dtype, generator=generator
        )
        state = initial_noise
        schedule = (
            torch.linspace(self.training_timesteps - 1, 0, steps, device=values.device)
            .round()
            .long()
            .unique_consecutive()
        )
        for index, timestep in enumerate(schedule):
            alpha = self.alpha_bar[timestep].to(state)
            state = (
                state * (1 - mask)
                + (alpha.sqrt() * values + (1 - alpha).sqrt() * initial_noise) * mask
            )
            time = torch.full(
                (state.shape[0],),
                float(timestep) / (self.training_timesteps - 1),
                device=state.device,
            )
            prediction = self.denoiser(state, context, mask, time)
            clean = alpha.sqrt() * state - (1 - alpha).sqrt() * prediction
            noise = (1 - alpha).sqrt() * state + alpha.sqrt() * prediction
            if index + 1 < len(schedule):
                previous = self.alpha_bar[schedule[index + 1]].to(state)
                state = previous.sqrt() * clean + (1 - previous).sqrt() * noise
            else:
                state = clean * (1 - mask) + values * mask
        return state.flatten(2).transpose(1, 2)
