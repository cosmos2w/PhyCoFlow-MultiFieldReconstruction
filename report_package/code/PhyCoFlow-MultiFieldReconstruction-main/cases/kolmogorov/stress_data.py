"""Inference-only observation stress on unchanged dense DNS targets and normalization."""

import math

import torch
from scale_streaming import CPUStagedScaleData


class StressData(CPUStagedScaleData):
    def __init__(
        self,
        path,
        *,
        device="cuda:0",
        sensors=32,
        reference_lattice=64,
        noise_std=0.0,
        layout="on_reference",
    ):
        if not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError("noise standard deviation must be finite and nonnegative")
        if layout not in {"on_reference", "off_reference"}:
            raise ValueError("unknown sensor layout")
        super().__init__(path, device=device, sensors=sensors, sensor_lattice=reference_lattice)
        self.noise_std = float(noise_std)
        self.layout = layout
        if layout == "off_reference" and self.n**2 - reference_lattice**2 < sensors:
            raise ValueError("not enough off-reference grid points for the requested sensors")

    def batch(self, trajectories, frames, *, seed):
        batch = super().batch(trajectories, frames, seed=seed)
        if self.layout == "off_reference":
            factor = self.n // self.sensor_lattice
            candidates = torch.arange(self.n**2, device=self.device)
            excluded = ((candidates // self.n) % factor == 0) & (
                (candidates % self.n) % factor == 0
            )
            generator = torch.Generator(device=self.device).manual_seed(seed)
            scores = torch.rand(
                len(trajectories), self.n**2, device=self.device, generator=generator
            )
            positions = scores.masked_fill(excluded[None], float("inf")).argsort(1)[
                :, : self.sensors
            ]
            batch.obs_indices = positions.repeat(1, 2)
            batch.obs_coords = self.coords[batch.obs_indices] / (2 * math.pi)
            rows = torch.arange(len(trajectories), device=self.device)[:, None]
            batch.obs_values = batch.target_fields[rows, batch.obs_indices, batch.obs_field_ids][
                ..., None
            ]
        if self.noise_std:
            # No diffusion-draw or model/source seed enters the measurement noise.
            generator = torch.Generator(device=self.device).manual_seed(seed + 917000)
            noise_field = torch.randn(
                len(trajectories),
                self.n**2,
                2,
                device=self.device,
                dtype=batch.obs_values.dtype,
                generator=generator,
            )
            rows = torch.arange(len(trajectories), device=self.device)[:, None]
            noise = noise_field[rows, batch.obs_indices, batch.obs_field_ids]
            batch.obs_values = batch.obs_values + self.noise_std * noise[..., None]
        batch.metadata["observation_noise_std_training_units"] = self.noise_std
        batch.metadata["sensor_layout"] = self.layout
        return batch


def observation_discrepancies(prediction, batch):
    """Return per-snapshot errors in source training-normalized velocity units."""
    if batch.target_fields is None or prediction.shape != batch.target_fields.shape:
        raise ValueError(
            "matched dense prediction and reference fields are required for evaluation"
        )
    valid = batch.obs_valid_mask
    counts = valid.sum(1)
    if bool((counts == 0).any()):
        raise ValueError("each snapshot needs at least one valid measurement")
    rows = torch.arange(prediction.shape[0], device=prediction.device)[:, None]
    predicted = prediction[rows, batch.obs_indices, batch.obs_field_ids]
    clean = batch.target_fields[rows, batch.obs_indices, batch.obs_field_ids]
    measured = batch.obs_values[..., 0]

    def rms(difference):
        masked = difference.masked_fill(~valid, 0)
        if not torch.isfinite(masked).all():
            raise ValueError("nonfinite valid sensor discrepancy")
        return (masked.square().sum(1) / counts).sqrt()

    return {
        "sensor_noisy_rms_model_units": rms(predicted - measured),
        "sensor_clean_rms_model_units": rms(predicted - clean),
        "measurement_noise_rms_model_units": rms(measured - clean),
    }
