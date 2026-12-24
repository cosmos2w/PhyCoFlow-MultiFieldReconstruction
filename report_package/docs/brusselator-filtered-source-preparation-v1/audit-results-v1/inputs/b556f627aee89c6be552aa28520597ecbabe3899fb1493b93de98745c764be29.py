"""Explicit CPU-staged corpus storage with unchanged GPU observation batches."""

import math

import torch
from scale_data import ScaleData
from torch.nn import functional as F

from phycoflow_reconstruction.contracts import ObservationBatch


class CPUStagedScaleData(ScaleData):
    def __init__(self, path, *, device="cuda:0", sensors=32, sensor_lattice=64, train_limit=None):
        super().__init__(
            path,
            device="cpu",
            sensors=sensors,
            sensor_lattice=sensor_lattice,
            train_limit=train_limit,
        )
        self.device = torch.device(device)
        self.coords = self.coords.to(self.device)
        self.conditions = self.conditions.to(self.device)
        self.times = self.times.to(self.device)

    def batch(self, trajectories, frames, *, seed):
        ids = torch.as_tensor(trajectories, device="cpu")
        times = torch.as_tensor(frames, device="cpu")
        if bool((times < 1).any()) or bool((times >= self.fields.shape[1] - 1).any()):
            raise ValueError("benchmark snapshots need valid interior saved frames")
        target = self.normalizer.encode(self.fields[ids, times].to(self.device))
        b, n, _ = target.shape
        gen = torch.Generator(device=self.device).manual_seed(seed)
        positions = torch.rand(
            b, self.sensor_lattice**2, device=self.device, generator=gen
        ).argsort(1)[:, : self.sensors]
        factor = self.n // self.sensor_lattice
        positions = (
            positions // self.sensor_lattice * factor
        ) * self.n + positions % self.sensor_lattice * factor
        obs_ids = positions.repeat(1, 2)
        field_ids = torch.cat((torch.zeros_like(positions), torch.ones_like(positions)), 1)
        rows = torch.arange(b, device=self.device)[:, None]
        normalized_coords = self.coords / (2 * math.pi)
        derivative = F.pad(self.velocity_derivatives[ids, times].to(self.device), (0, 1))
        return ObservationBatch(
            obs_coords=normalized_coords[obs_ids],
            obs_values=target[rows, obs_ids, field_ids][..., None],
            obs_field_ids=field_ids,
            obs_valid_mask=torch.ones_like(obs_ids, dtype=torch.bool),
            query_coords=normalized_coords[None].expand(b, -1, -1),
            query_valid_mask=torch.ones(b, n, device=self.device, dtype=torch.bool),
            target_fields=target,
            sample_ids=tuple(f"trajectory_{int(i)}:{int(t)}" for i, t in zip(trajectories, frames)),
            obs_indices=obs_ids,
            logical_shapes=((self.n, self.n),) * b,
            metadata={
                "query_indices": torch.arange(n, device=self.device)[None].expand(b, -1),
                "trajectory_ids": list(map(int, trajectories)),
                "frames": list(map(int, frames)),
                "temporal_derivative_source": "DNS_instantaneous_vorticity_RHS",
                "sample_context": {
                    "conditions": self.conditions[ids.to(self.device)],
                    "physics": {"temporal_derivative": derivative},
                },
            },
        )


def data_from_config(cfg):
    cls = CPUStagedScaleData if cfg.get("cpu_storage", False) else ScaleData
    return cls(
        cfg["dataset"],
        device=cfg["device"],
        sensors=cfg["sensors"],
        sensor_lattice=cfg["sensor_lattice"],
        train_limit=cfg.get("train_limit"),
    )
