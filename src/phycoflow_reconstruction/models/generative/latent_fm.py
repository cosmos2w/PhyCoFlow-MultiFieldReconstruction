"""Two-stage convolutional autoencoder and latent rectified-flow model.

Stage 1 learns reconstruction. Stage 2 explicitly loads and freezes the Stage-1
autoencoder, then learns conditional latent flow; checkpoint lineage records
that prerequisite source. The compact implementation supports 2-D physical or
`(time,x)` grids.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ...contracts import LossBundle, ModelCapabilities, ObservationBatch, ReconstructionBatch
from ...data.observations import rasterize_observations, reshape_full_target


def _pad_even_grid(fields: torch.Tensor) -> torch.Tensor:
    """Keep every physical cell through the stride-two encoder."""
    height, width = fields.shape[-2:]
    if height % 2 or width % 2:
        return F.pad(fields, (0, width % 2, 0, height % 2))
    return fields


class _Autoencoder(nn.Module):
    def __init__(self, channels: int, latent_channels: int, hidden_channels: int) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("autoencoder_channels must be positive")
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, latent_channels, 4, stride=2, padding=1),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, hidden_channels, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, 3, padding=1),
        )

    def encode(self, fields: torch.Tensor) -> torch.Tensor:
        return self.encoder(_pad_even_grid(fields))

    def decode(self, latent: torch.Tensor, logical_shape: tuple[int, int]) -> torch.Tensor:
        height, width = logical_shape
        return self.decoder(latent)[..., :height, :width]


class _LatentVelocity(nn.Module):
    def __init__(
        self, latent_channels: int, condition_channels: int, width: int, depth: int
    ) -> None:
        super().__init__()
        if width < 1 or depth < 2:
            raise ValueError("latent velocity requires positive width and depth >= 2")
        layers = []
        current = latent_channels + condition_channels + 1
        for _ in range(depth - 1):
            layers.extend((nn.Conv2d(current, width, 3, padding=1), nn.GELU()))
            current = width
        layers.append(nn.Conv2d(current, latent_channels, 3, padding=1))
        self.network = nn.Sequential(*layers)

    def forward(
        self, state: torch.Tensor, condition: torch.Tensor, time: torch.Tensor
    ) -> torch.Tensor:
        time_map = time[:, None, None, None].expand(-1, 1, state.shape[-2], state.shape[-1])
        return self.network(torch.cat((state, condition, time_map), 1))


class _GlobalSensorCondition(nn.Module):
    """Read the full sparse sensor set on a coarse latent grid."""

    def __init__(
        self,
        num_fields: int,
        coordinate_dim: int,
        width: int,
        heads: int,
        query_stride: int,
    ) -> None:
        super().__init__()
        self.num_fields = num_fields
        self.heads = heads
        self.head_width = width // heads
        self.query_stride = query_stride
        self.query = nn.Sequential(
            nn.Linear(coordinate_dim, width), nn.GELU(), nn.Linear(width, width)
        )
        self.sensor_key_value = nn.Sequential(
            nn.Linear(coordinate_dim + 1 + num_fields, width),
            nn.GELU(),
            nn.Linear(width, 2 * width),
        )
        self.output = nn.Linear(width, 2 * num_fields, bias=False)

    def forward(
        self, batch: ObservationBatch, local_condition: torch.Tensor
    ) -> torch.Tensor:
        valid = batch.obs_valid_mask
        if valid.shape[-1] == 0:
            return torch.zeros_like(local_condition)
        batch_size = valid.shape[0]
        latent_shape = local_condition.shape[-2:]
        coarse_shape = tuple(
            (size + self.query_stride - 1) // self.query_stride for size in latent_shape
        )
        height, width = batch.logical_shapes[0]
        if batch.query_coords.shape[1] != height * width:
            raise ValueError("global latent conditioning requires the full canonical query grid")
        coordinate_grid = batch.query_coords.unflatten(1, (height, width)).permute(0, 3, 1, 2)
        coordinate_queries = F.adaptive_avg_pool2d(coordinate_grid, coarse_shape).flatten(2)
        query = self.query(coordinate_queries.transpose(1, 2))

        # Erase masked values and coordinates before the projections, even when
        # a padded slot contains a sentinel. Field identity accompanies each value.
        field_ids = batch.obs_field_ids.masked_fill(~valid, 0).long()
        field_identity = F.one_hot(field_ids, num_classes=self.num_fields).to(query.dtype)
        sensor_tokens = torch.cat((batch.obs_coords, batch.obs_values, field_identity), dim=-1)
        sensor_tokens = sensor_tokens.masked_fill(~valid.unsqueeze(-1), 0)
        key, value = self.sensor_key_value(sensor_tokens).chunk(2, dim=-1)
        query = query.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)
        key = key.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)
        value = value.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)
        # Provide a finite softmax for empty rows, then discard those rows.
        has_sensor = valid.any(dim=-1, keepdim=True)
        keep = valid | (~has_sensor & (torch.arange(valid.shape[1], device=valid.device) == 0))
        logits = (query @ key.transpose(-2, -1)) * self.head_width**-0.5
        weights = logits.masked_fill(~keep[:, None, None], -torch.inf).softmax(dim=-1)
        context = weights @ value
        context = context.transpose(1, 2).flatten(-2)
        features = self.output(context).masked_fill(~has_sensor.unsqueeze(-1), 0)
        coarse = features.transpose(1, 2).reshape(batch_size, -1, *coarse_shape)
        return F.interpolate(coarse, size=latent_shape, mode="nearest")


class LatentFlowModel(nn.Module):
    supports_native_step_observer = True
    rollout_checkpointing = False
    capabilities = ModelCapabilities(
        "grid",
        True,
        True,
        True,
        True,
        ("base_training", "latent_stage1", "latent_stage2", "post_training"),
    )

    def __init__(
        self,
        num_fields: int,
        logical_shape: tuple[int, ...],
        latent_channels: int = 16,
        stage: int = 1,
        stage1_checkpoint: str | None = None,
        stage1_checkpoint_sha256: str | None = None,
        coordinate_dim: int = 2,
        conditioning_mode: str = "local_raster",
        condition_attention_width: int = 64,
        condition_attention_heads: int = 4,
        condition_query_stride: int = 8,
        native_velocity_limit: float | None = None,
        autoencoder_channels: int = 32,
        velocity_width: int = 64,
        velocity_depth: int = 3,
    ) -> None:
        super().__init__()
        if len(logical_shape) != 2:
            raise ValueError("LatentFlowModel currently requires a 2-D logical grid")
        self.num_fields = num_fields
        self.logical_shape = logical_shape
        self.latent_channels = latent_channels
        self.stage = int(stage)
        if self.stage not in {1, 2}:
            raise ValueError("latent flow stage must be 1 or 2")
        if native_velocity_limit is not None and (
            self.stage != 2
            or isinstance(native_velocity_limit, bool)
            or not isinstance(native_velocity_limit, (int, float))
            or not math.isfinite(native_velocity_limit)
            or native_velocity_limit <= 0
        ):
            raise ValueError("native_velocity_limit requires stage 2 and a positive finite value")
        self.native_velocity_limit = native_velocity_limit
        if conditioning_mode not in {"local_raster", "global_sensor_attention"}:
            raise ValueError("invalid LatentFM conditioning_mode")
        if conditioning_mode == "global_sensor_attention" and self.stage != 2:
            raise ValueError("global latent conditioning requires native stage 2")
        if self.stage == 1:
            self.capabilities = ModelCapabilities(
                "grid",
                True,
                False,
                True,
                False,
                ("base_training", "latent_stage1"),
            )
        self.autoencoder = _Autoencoder(num_fields, latent_channels, autoencoder_channels)
        self.condition_encoder = nn.Sequential(
            nn.Conv2d(2 * num_fields, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 2 * num_fields, 4, stride=2, padding=1),
            nn.GELU(),
        )
        self.velocity = _LatentVelocity(
            latent_channels, 2 * num_fields, velocity_width, velocity_depth
        )
        self.global_condition = None
        if conditioning_mode == "global_sensor_attention":
            if (
                min(condition_attention_width, condition_attention_heads, condition_query_stride) < 1
                or condition_attention_width % condition_attention_heads
            ):
                raise ValueError("invalid LatentFM global conditioning width, heads or stride")
            self.global_condition = _GlobalSensorCondition(
                num_fields, coordinate_dim, condition_attention_width,
                condition_attention_heads, condition_query_stride,
            )
        self.stage1_checkpoint = stage1_checkpoint
        if self.stage == 2:
            if stage1_checkpoint is None:
                raise ValueError("latent_fm stage 2 requires model.stage1_checkpoint")
            self._load_stage1_autoencoder(stage1_checkpoint, stage1_checkpoint_sha256)
            for parameter in self.autoencoder.parameters():
                parameter.requires_grad_(False)

    def _load_stage1_autoencoder(
        self, checkpoint_path: str | Path, expected_sha256: str | None
    ) -> None:
        """Load only the Stage-1 autoencoder and reject incompatible lineage."""
        path = Path(checkpoint_path).expanduser().resolve()
        with path.open("rb") as checkpoint:
            if expected_sha256 is not None:
                digest = hashlib.sha256()
                for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                    digest.update(chunk)
                actual_sha256 = digest.hexdigest()
                if actual_sha256 != expected_sha256.lower():
                    raise ValueError(
                        f"Stage-1 checkpoint SHA-256 mismatch for {path}: "
                        f"expected {expected_sha256}, got {actual_sha256}"
                    )
                checkpoint.seek(0)
            try:
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            except TypeError:  # PyTorch before weights_only support
                checkpoint.seek(0)
                payload = torch.load(checkpoint, map_location="cpu")
        if (
            payload.get("model_name") != "latent_fm"
            or int(payload.get("model_config", {}).get("stage", 0)) != 1
        ):
            raise ValueError(f"{path} is not a latent_fm Stage-1 checkpoint")
        prefix = "autoencoder."
        source = {
            key.removeprefix(prefix): value
            for key, value in payload["model"].items()
            if key.startswith(prefix)
        }
        result = self.autoencoder.load_state_dict(source, strict=True)
        if result.missing_keys or result.unexpected_keys:  # defensive; strict=True already raises
            raise RuntimeError(f"Stage-1 autoencoder mismatch: {result}")

    def training_loss(self, batch: ObservationBatch) -> LossBundle:
        target = reshape_full_target(batch)
        latent = self.autoencoder.encode(target)
        reconstruction = self.autoencoder.decode(latent, target.shape[-2:])
        reconstruction_loss = F.mse_loss(reconstruction, target)
        if self.stage == 1:
            return LossBundle(reconstruction_loss, {"autoencoder_mse": reconstruction_loss})

        values, mask = rasterize_observations(batch, self.num_fields)
        condition = self._encode_condition(batch, values, mask)
        noise = torch.randn_like(latent)
        time = torch.rand(latent.shape[0], device=latent.device)
        state = (1 - time[:, None, None, None]) * noise + time[
            :, None, None, None
        ] * latent.detach()
        velocity = self._limit_native_velocity(self.velocity(state, condition, time))
        flow_loss = F.mse_loss(velocity, latent.detach() - noise)
        return LossBundle(
            flow_loss,
            {"latent_flow_mse": flow_loss, "autoencoder_mse": reconstruction_loss.detach()},
        )

    def _encode_condition(
        self, batch: ObservationBatch, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        local = self.condition_encoder(_pad_even_grid(torch.cat((values, mask), 1)))
        if self.global_condition is None:
            return local
        return local + self.global_condition(batch, local)

    def _decode_conditioned(
        self, latent: torch.Tensor, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        state = self.autoencoder.decode(latent, self.logical_shape)
        state = state * (1 - mask) + values * mask
        return state.flatten(2).transpose(1, 2)

    def _limit_native_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        """Keep the learned drift in band and smoothly bound sparse velocity tails."""
        limit = self.native_velocity_limit
        if limit is None:
            return velocity
        magnitude = velocity.abs()
        outside = (magnitude > limit) & torch.isfinite(velocity)
        # The tail has unit slope at the join and approaches twice the limit.
        tail = limit + limit * torch.tanh((magnitude - limit) / limit)
        return torch.where(outside, velocity.sign() * tail, velocity)

    @torch.no_grad()
    def reconstruct_codec(self, batch: ObservationBatch) -> ReconstructionBatch:
        """Measure codec distortion with a complete field as the codec input."""
        target = reshape_full_target(batch)
        state = self.autoencoder.decode(self.autoencoder.encode(target), target.shape[-2:])
        return ReconstructionBatch(state.flatten(2).transpose(1, 2), diagnostics={"stage": self.stage})

    def differentiable_reconstruct(
        self,
        batch: ObservationBatch,
        *,
        steps: int = 8,
        generator: torch.Generator | None = None,
        step_observer=None,
    ) -> torch.Tensor:
        if self.stage == 1:
            raise ValueError(
                "latent_fm stage 1 is an autoencoder prerequisite, not a sparse-reconstruction source"
            )
        if steps < 1:
            raise ValueError("reconstruction steps must be at least one")
        values, mask = rasterize_observations(batch, self.num_fields)
        condition = self._encode_condition(batch, values, mask)
        state_latent = torch.randn(
            values.shape[0],
            self.latent_channels,
            *condition.shape[-2:],
            device=values.device,
            dtype=values.dtype,
            generator=generator,
        )
        if step_observer is not None:
            step_observer(0, state_latent.detach())
        for step in range(steps):
            time = torch.full(
                (values.shape[0],),
                step / steps,
                device=values.device,
                dtype=values.dtype,
            )
            if self.rollout_checkpointing and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                velocity = checkpoint(
                    self.velocity, state_latent, condition, time, use_reentrant=False
                )
            else:
                velocity = self.velocity(state_latent, condition, time)
            state_latent = state_latent + self._limit_native_velocity(velocity) / steps
            if step_observer is not None:
                step_observer(step + 1, state_latent.detach())
        return self._decode_conditioned(state_latent, values, mask)

    @torch.no_grad()
    def reconstruct(
        self,
        batch: ObservationBatch,
        *,
        steps: int = 8,
        generator: torch.Generator | None = None,
        **_: Any,
    ) -> ReconstructionBatch:
        if self.stage == 1:
            values, mask = rasterize_observations(batch, self.num_fields)
            prediction = self._decode_conditioned(self.autoencoder.encode(values), values, mask)
        else:
            prediction = self.differentiable_reconstruct(batch, steps=steps, generator=generator)
        return ReconstructionBatch(
            prediction, diagnostics={"stage": self.stage, "sampling_steps": steps}
        )
