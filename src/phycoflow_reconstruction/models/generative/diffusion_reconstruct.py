"""Spatially aware cross-attention diffusion for sparse native-grid snapshots.

The Voronoi conditioning, field/mask FiLM and EDM training/sampling follow
tonyzyl/DiffusionReconstruct, commit 36ae40fe2f72507ac2a9d0625d3ac5752e6cde01.
See DIFFUSION_RECONSTRUCT_UPSTREAM_LICENSE.txt and docs/diffusion_reconstruct.md.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ...contracts import LossBundle, ModelCapabilities, ObservationBatch, ReconstructionBatch
from ...data.observations import rasterize_observations
from ..flows.pointcloud.runtime.ema import ModelEMA


@dataclass(frozen=True)
class DiffusionReconstructSettings:
    block_out_channels: Sequence[int] = (32, 64, 128, 128)
    layers_per_block: int = 1
    cross_attention_levels: Sequence[int] = (2, 3)
    attention_heads: int = 4
    norm_groups: int = 8
    condition_width: int = 128
    condition_layers: int = 2
    patch_size: int = 8
    training_timesteps: int = 1000
    sigma_data: float = 0.5
    p_mean: float = -1.2
    p_std: float = 1.2
    train_microbatch_size: int = 4
    precision: str = "fp32"
    model_ema_enabled: bool = True
    model_ema_decay: float = 0.9999
    model_ema_eval: bool = True

    def __post_init__(self) -> None:
        for key in (
            "layers_per_block",
            "attention_heads",
            "norm_groups",
            "condition_width",
            "condition_layers",
            "patch_size",
            "training_timesteps",
            "train_microbatch_size",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"model.{key} must be a positive integer")
        widths = self.block_out_channels
        if (
            not isinstance(widths, (tuple, list))
            or not widths
            or any(
                type(width) is not int
                or width < 1
                or width % self.norm_groups
                or width % self.attention_heads
                for width in widths
            )
        ):
            raise ValueError(
                "model.block_out_channels must be divisible by norm_groups and attention_heads"
            )
        levels = self.cross_attention_levels
        if (
            not isinstance(levels, (tuple, list))
            or any(type(level) is not int or not 0 <= level < len(widths) for level in levels)
            or len(set(levels)) != len(levels)
        ):
            raise ValueError(
                "model.cross_attention_levels must list distinct U-Net levels, starting at zero"
            )
        if self.condition_width % math.lcm(4, self.attention_heads):
            raise ValueError("model.condition_width must be divisible by four and attention_heads")
        if self.training_timesteps < 2:
            raise ValueError("model.training_timesteps must be at least two")
        for key in ("sigma_data", "p_mean", "p_std", "model_ema_decay"):
            value = getattr(self, key)
            if type(value) not in {int, float} or not math.isfinite(value):
                raise ValueError(f"model.{key} must be a finite number")
        if self.sigma_data <= 0 or self.p_std <= 0:
            raise ValueError("model.sigma_data and model.p_std must be positive")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("model.precision must be fp32 or bf16")
        if type(self.model_ema_enabled) is not bool or type(self.model_ema_eval) is not bool:
            raise ValueError("model_ema_enabled and model_ema_eval must be boolean")
        if not 0 <= self.model_ema_decay < 1:
            raise ValueError("model_ema_decay must be in [0, 1)")


class _FieldConditionEncoder(nn.Module):
    """The upstream patch FiLM and CLIP encoder, with one mask per field."""

    def __init__(self, fields: int, shape: tuple[int, int], settings: DiffusionReconstructSettings):
        super().__init__()
        from diffusers.models.embeddings import get_2d_sincos_pos_embed
        from transformers import CLIPVisionConfig, CLIPVisionModel

        width = settings.condition_width
        self.patch_size = patch = settings.patch_size
        self.field_patch = nn.Conv2d(fields, width, patch, stride=patch)
        self.mask_patch = nn.Conv2d(fields, 2 * width, patch, stride=patch)
        for projection in (self.field_patch, self.mask_patch):
            nn.init.normal_(projection.weight, std=0.02)
            nn.init.zeros_(projection.bias)
        patches = (shape[0] // patch, shape[1] // patch)
        positions = get_2d_sincos_pos_embed(width, patches, base_size=patches[0])
        self.register_buffer(
            "positions", torch.from_numpy(positions).float()[None], persistent=False
        )
        vision = CLIPVisionModel(
            CLIPVisionConfig(
                hidden_size=width,
                intermediate_size=4 * width,
                num_hidden_layers=settings.condition_layers,
                num_attention_heads=settings.attention_heads,
                # Only the norm and encoder are retained, never CLIP pixel embeddings.
                image_size=patch,
                patch_size=patch,
                attn_implementation="eager",
            )
        ).vision_model
        self.pre_norm = vision.pre_layrnorm
        self.encoder = vision.encoder

    def forward(self, voronoi, observed, valid):
        fields = self.field_patch(voronoi).flatten(2).transpose(1, 2)
        scale, shift = (
            self.mask_patch(observed.to(voronoi.dtype)).flatten(2).transpose(1, 2).chunk(2, -1)
        )
        features = self.pre_norm(fields * (1 + scale) + shift + self.positions)
        keep = F.max_pool2d(valid.float(), self.patch_size).flatten(1).bool()
        bias = torch.zeros_like(keep, dtype=features.dtype).masked_fill(
            ~keep,
            torch.finfo(features.dtype).min,
        )
        bias = bias[:, None, None, :].expand(-1, 1, features.shape[1], -1)
        return self.encoder(inputs_embeds=features, attention_mask=bias, return_dict=False)[0], keep


class DiffusionReconstruct(nn.Module):
    capabilities = ModelCapabilities("grid", True, True, True, True)

    def __init__(self, num_fields: int, logical_shape: tuple[int, ...], **settings) -> None:
        super().__init__()
        if len(logical_shape) != 2 or min(logical_shape) < 2 or num_fields < 1:
            raise ValueError(
                "DiffusionReconstruct requires a nonempty multi-field 2D snapshot grid"
            )
        self.settings = spec = DiffusionReconstructSettings(**settings)
        try:
            from diffusers import EDMDPMSolverMultistepScheduler, UNet2DConditionModel

            alignment = math.lcm(spec.patch_size, 2 ** (len(spec.block_out_channels) - 1))
            self.logical_shape = height, width = tuple(logical_shape)
            self.padding = (0, -width % alignment, 0, -height % alignment)
            padded = (height + self.padding[3], width + self.padding[1])
            self.condition_encoder = _FieldConditionEncoder(num_fields, padded, spec)
        except ImportError as error:
            raise ImportError("Install phycoflow-reconstruction[diffusion-reconstruct]") from error
        self.num_fields = num_fields
        self.denoiser = UNet2DConditionModel(
            sample_size=padded,
            in_channels=num_fields,
            out_channels=num_fields,
            block_out_channels=tuple(spec.block_out_channels),
            layers_per_block=spec.layers_per_block,
            down_block_types=tuple(
                "CrossAttnDownBlock2D" if level in spec.cross_attention_levels else "DownBlock2D"
                for level in range(len(spec.block_out_channels))
            ),
            up_block_types=tuple(
                "CrossAttnUpBlock2D" if level in spec.cross_attention_levels else "UpBlock2D"
                for level in reversed(range(len(spec.block_out_channels)))
            ),
            cross_attention_dim=spec.condition_width,
            attention_head_dim=spec.attention_heads,  # Diffusers 0.29 uses this key for the head count.
            norm_num_groups=spec.norm_groups,
            resnet_time_scale_shift="scale_shift",
        )
        self.noise_scheduler = EDMDPMSolverMultistepScheduler(
            num_train_timesteps=spec.training_timesteps,
            sigma_data=spec.sigma_data,
        )
        self.register_buffer(
            "training_sigmas", self.noise_scheduler.sigmas[:-1].clone(), persistent=False
        )
        rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        self.register_buffer(
            "grid_xy",
            torch.stack((columns, rows), dim=-1).reshape(-1, 2).float(),
            persistent=False,
        )
        self._ema = None
        self._ema_eval = spec.model_ema_eval

    def _autocast(self, device):
        if self.settings.precision == "bf16" and device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _conditions(self, batch: ObservationBatch):
        points = self.grid_xy.shape[0]
        size = len(batch.sample_ids)
        if (
            batch.query_coords.shape[1] != points
            or batch.logical_shapes != (self.logical_shape,) * size
        ):
            raise ValueError("DiffusionReconstruct requires complete native-grid queries")
        query_indices = batch.metadata.get("query_indices")
        if query_indices is not None and not bool(
            (
                query_indices
                == torch.arange(
                    points,
                    device=batch.query_coords.device,
                )
            ).all()
        ):
            raise ValueError("DiffusionReconstruct requires native grid query order")
        if (
            batch.obs_indices is None
            or batch.metadata.get("protocol", {}).get("name") == "structured_block_mean"
        ):
            raise ValueError("DiffusionReconstruct requires indexed point measurements")
        active = batch.obs_valid_mask
        indices = batch.obs_indices.long().masked_fill(~active, 0)
        if bool(((indices < 0) | (indices >= points)).any()):
            raise ValueError("observation index outside the native grid")
        if bool((active & ~batch.query_valid_mask.gather(1, indices)).any()):
            raise ValueError("observation outside the valid physical domain")
        active_fields = batch.obs_field_ids[active]
        if bool(((active_fields < 0) | (active_fields >= self.num_fields)).any()):
            raise ValueError("observation field ID outside the configured field order")
        values, observed = rasterize_observations(batch, self.num_fields)
        valid = batch.query_valid_mask.reshape(size, 1, *self.logical_shape)

        # Upstream resolves ties by the first raster site. Sensor batches can arrive in any order.
        order = batch.obs_indices.masked_fill(~active, points).argsort(dim=1, stable=True)
        sensor_xy = self.grid_xy[indices.gather(1, order)]
        sensor_values = batch.obs_values.squeeze(-1).gather(1, order)
        sensor_fields = batch.obs_field_ids.gather(1, order)
        active = active.gather(1, order)
        supports = {
            field: active & (sensor_fields == field) for field in active_fields.unique().tolist()
        }
        voronoi = values.new_zeros(size, self.num_fields, points)
        for start in range(0, points, 2048):
            query = self.grid_xy[start : start + 2048]
            distance = torch.cdist(query, sensor_xy, compute_mode="donot_use_mm_for_euclid_dist")
            for field, eligible in supports.items():
                closest = distance.masked_fill(~eligible[:, None], torch.inf).argmin(-1)
                voronoi[:, field, start : start + len(query)] = sensor_values.gather(
                    1,
                    closest,
                ).masked_fill(~eligible.any(dim=1, keepdim=True), 0)
        return (
            values,
            observed.bool(),
            voronoi.reshape_as(values).masked_fill(~valid, 0),
            valid,
        )

    def _context(self, voronoi, observed, valid):
        with self._autocast(voronoi.device):
            scaled = voronoi * self.settings.sigma_data
            return self.condition_encoder(
                *(F.pad(value, self.padding) for value in (scaled, observed, valid))
            )

    def _predict(self, state, timestep, context):
        encoder_states, keep = context
        with self._autocast(state.device):
            prediction = self.denoiser(
                F.pad(state, self.padding),
                timestep,
                encoder_states,
                encoder_attention_mask=keep,
                return_dict=False,
            )[0]
        height, width = self.logical_shape
        return prediction[..., :height, :width].float()

    def _training_inputs(self, batch):
        values, observed, voronoi, valid = self._conditions(batch)
        if batch.target_fields is None or batch.target_fields.shape[-1] != self.num_fields:
            raise ValueError(
                "DiffusionReconstruct training requires native targets in the configured field order"
            )
        target = batch.target_fields.transpose(1, 2).reshape_as(values).float()
        target = target.masked_fill(~valid, 0) * self.settings.sigma_data
        # Keep the upstream lognormal draw and nearest lookup on its Karras training schedule.
        log_sigma = torch.randn(len(target), 1, device=target.device) * self.settings.p_std
        sampled_sigma = (log_sigma + self.settings.p_mean).exp()
        indices = (self.training_sigmas[None] - sampled_sigma).abs().argmin(dim=1)
        sigma = self.training_sigmas[indices, None, None, None]
        noise = torch.randn_like(target)
        noisy = torch.where(
            observed,
            values * self.settings.sigma_data,
            (target + sigma * noise).masked_fill(~valid, 0),
        )
        return target, noisy, observed, voronoi, valid, sigma

    def _loss(self, target, noisy, observed, voronoi, valid, sigma):
        edm = self.noise_scheduler
        context = self._context(voronoi, observed, valid)
        prediction = self._predict(
            edm.precondition_inputs(noisy, sigma), edm.precondition_noise(sigma.flatten()), context
        )
        clean = edm.precondition_outputs(noisy, prediction, sigma)
        squared = (clean - target).square().masked_fill(~valid, 0)
        per_sample = squared.flatten(1).sum(1) / (valid.flatten(1).sum(1) * self.num_fields)
        data_scale = self.settings.sigma_data
        weight = (sigma.flatten().square() + data_scale**2) / (
            sigma.flatten() * data_scale
        ).square()
        loss = (weight * per_sample).mean()
        return LossBundle(
            loss, {"edm_weighted_mse": loss, "edm_clean_mse": per_sample.mean() / data_scale**2}
        )

    def training_loss(self, batch: ObservationBatch) -> LossBundle:
        return self._loss(*self._training_inputs(batch))

    def training_backward(self, batch, *, loss_scale=1.0, start_phase=None, end_phase=None):
        if loss_scale != 1:
            raise ValueError("DiffusionReconstruct requires backward_loss_scale=1")
        if start_phase:
            start_phase("forward_native_loss")
        inputs = self._training_inputs(batch)
        if end_phase:
            end_phase("forward_native_loss")
        size = len(batch.sample_ids)
        total = inputs[0].new_zeros(())
        clean = total.clone()
        for start in range(0, size, self.settings.train_microbatch_size):
            stop = min(size, start + self.settings.train_microbatch_size)
            weight = (stop - start) / size
            if start_phase:
                start_phase("forward_native_loss")
            result = self._loss(*(value[start:stop] for value in inputs))
            if end_phase:
                end_phase("forward_native_loss")
            if not bool(torch.isfinite(result.total)):
                raise FloatingPointError("non-finite DiffusionReconstruct microbatch loss")
            if start_phase:
                start_phase("backward")
            (weight * result.total).backward()
            if end_phase:
                end_phase("backward")
            total += weight * result.total.detach()
            clean += weight * result.components["edm_clean_mse"].detach()
        return LossBundle(total, {"edm_weighted_mse": total, "edm_clean_mse": clean})

    def differentiable_reconstruct(self, batch, *, steps=20, generator=None):
        if type(steps) is not int or not 1 <= steps <= self.settings.training_timesteps:
            raise ValueError("generation_steps must lie between one and model.training_timesteps")
        values, observed, voronoi, valid = self._conditions(batch)
        context = self._context(voronoi, observed, valid)
        scheduler = self.noise_scheduler.from_config(self.noise_scheduler.config)
        scheduler.set_timesteps(steps, device=values.device)
        # Match the official conditional pipeline's unit-normal start and clean observation anchoring.
        scaled_values = values * self.settings.sigma_data
        state = torch.randn(
            values.shape, device=values.device, dtype=values.dtype, generator=generator
        )
        for timestep in scheduler.timesteps:
            state = torch.where(observed, scaled_values, state.masked_fill(~valid, 0))
            prediction = self._predict(
                scheduler.scale_model_input(state, timestep), timestep, context
            )
            state = scheduler.step(prediction, timestep, state, return_dict=False)[0]
        prediction = (state / self.settings.sigma_data).masked_fill(~valid, 0)
        return torch.where(observed, values, prediction).flatten(2).transpose(1, 2)

    @torch.no_grad()
    def reconstruct(self, batch, *, steps=20, generator=None, **_):
        prediction = self.differentiable_reconstruct(batch, steps=steps, generator=generator)
        return ReconstructionBatch(
            prediction,
            diagnostics={
                "sampler": "edm_dpm_solver",
                "sampling_steps": steps,
                "denoiser_calls": steps,
            },
        )

    def after_optimizer_step(self):
        if not self.settings.model_ema_enabled:
            return
        if self._ema is None:
            self._ema = ModelEMA(self, decay=self.settings.model_ema_decay)
            self._ema.num_updates = 1
        else:
            self._ema.decay = min(
                self.settings.model_ema_decay, 1 - (1 + self._ema.num_updates) ** -0.75
            )
            self._ema.update(self)

    @contextmanager
    def evaluation_weight_context(self) -> Iterator[None]:
        if self._ema is None or not self._ema_eval:
            yield
        else:
            with self._ema.average_parameters(self):
                yield

    def training_aux_state_dict(self):
        return {"model_ema": None if self._ema is None else self._ema.state_dict()}

    def load_training_aux_state_dict(self, state):
        payload = state["model_ema"]
        if payload is None:
            self._ema = None
        elif self.settings.model_ema_enabled:
            self._ema = ModelEMA(self, decay=self.settings.model_ema_decay)
            self._ema.load_state_dict(payload)
        else:
            raise ValueError("DiffusionReconstruct checkpoint has EMA but model_ema_enabled=false")
