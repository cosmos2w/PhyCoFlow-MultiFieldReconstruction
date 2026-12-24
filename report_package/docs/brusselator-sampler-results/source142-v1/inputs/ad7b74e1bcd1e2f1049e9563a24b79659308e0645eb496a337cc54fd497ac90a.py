"""High-resolution batches with fixed physical sensor locations and DNS labels."""

from __future__ import annotations

import json

import h5py
import numpy as np
import torch
from canonical_benchmark import PilotData
from torch.nn import functional as F


class ScaleData(PilotData):
    def __init__(self, path, *, device="cuda:0", sensors=32, sensor_lattice=64, train_limit=None):
        super().__init__(path, device=device, sensors=sensors)
        if self.n % sensor_lattice or not 0 < sensors <= sensor_lattice**2:
            raise ValueError("sensor lattice must divide the DNS grid and contain enough points")
        self.sensor_lattice = sensor_lattice
        with h5py.File(path, "r") as h:
            metadata = json.loads(h["metadata/json"][()])
            if (
                not h.attrs.get("complete", False)
                or metadata.get("temporal_derivative_source") != "DNS_instantaneous_vorticity_RHS"
            ):
                raise ValueError("ScaleData requires a completed DNS derivative-labeled dataset")
            self.velocity_derivatives = torch.tensor(
                h["velocity_time_derivative"][:], device=device
            )
        self.original_train_ids = list(self.splits["train"])
        if train_limit is not None:
            if not 4 <= train_limit <= len(self.original_train_ids):
                raise ValueError("training subset must contain 4 or more available trajectories")
            self.splits["train"] = self.original_train_ids[:train_limit]

    def batch(self, trajectories, frames, *, seed):
        batch = super().batch(trajectories, frames, seed=seed)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        positions = torch.rand(
            len(trajectories), self.sensor_lattice**2, device=self.device, generator=generator
        ).argsort(1)[:, : self.sensors]
        factor = self.n // self.sensor_lattice
        positions = (
            positions // self.sensor_lattice * factor
        ) * self.n + positions % self.sensor_lattice * factor
        obs_ids = positions.repeat(1, 2)
        field_ids = batch.obs_field_ids
        rows = torch.arange(len(trajectories), device=self.device)[:, None]
        batch.obs_indices = obs_ids
        batch.obs_coords = self.coords[obs_ids] / (2 * np.pi)
        batch.obs_values = batch.target_fields[rows, obs_ids, field_ids][..., None]
        ids = torch.as_tensor(trajectories, device=self.device)
        times = torch.as_tensor(frames, device=self.device)
        batch.metadata["sample_context"]["physics"]["temporal_derivative"] = F.pad(
            self.velocity_derivatives[ids, times], (0, 1)
        )
        batch.metadata["temporal_derivative_source"] = "DNS_instantaneous_vorticity_RHS"
        return batch

    def evaluation_batches(self, split, *, seed=2027, snapshots=3, batch_size=4):
        frames = np.linspace(1, self.fields.shape[1] - 2, snapshots).astype(int)
        for frame in frames:
            ids = self.splits[split]
            for start in range(0, len(ids), batch_size):
                cohort = ids[start : start + batch_size]
                yield self.batch(
                    cohort, [int(frame)] * len(cohort), seed=seed + int(frame) + 1009 * start
                )
