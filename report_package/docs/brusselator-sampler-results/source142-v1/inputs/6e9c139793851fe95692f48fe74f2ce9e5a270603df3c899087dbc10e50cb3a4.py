"""Explicit held-out shifted-regime reader; the historical Re=40 reader stays strict."""

import json
import math
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
import torch
from stress_data import StressData

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


class RegimeData(StressData):
    """Reuse unchanged batch construction after validating a distinct held-out contract."""

    def __init__(
        self,
        path,
        reference,
        *,
        reynolds,
        device="cuda:0",
        sensors=32,
        reference_lattice=64,
        layout="on_reference",
        noise_std=0.0,
    ):
        if not math.isfinite(reynolds) or reynolds <= 0:
            raise ValueError("positive finite Reynolds number required")
        if layout not in {"on_reference", "off_reference"}:
            raise ValueError("unknown sensor layout")
        if not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError("finite nonnegative noise level required")
        self.path, self.device = Path(path), torch.device(device)
        with h5py.File(self.path, "r") as h, h5py.File(reference, "r") as donor:
            metadata = json.loads(h["metadata/json"][()])
            if (
                not h.attrs.get("complete", False)
                or metadata.get("role") != "regime_confirmation_only"
                or metadata.get("temporal_derivative_source") != "DNS_instantaneous_vorticity_RHS"
            ):
                raise ValueError("completed derivative-labeled held-out regime corpus required")
            if metadata.get("Re") != reynolds:
                raise ValueError("requested Reynolds number does not match the dataset")
            n, m = json.loads(h.attrs["grid_shape"])
            if (
                n != m
                or n < 16
                or n % 2
                or tuple(json.loads(h.attrs["field_names"])) != ("u", "v", "p")
            ):
                raise ValueError("even square full-grid u,v,p fields required")
            if (
                not isinstance(sensors, Integral)
                or isinstance(sensors, bool)
                or sensors <= 0
                or not isinstance(reference_lattice, Integral)
                or reference_lattice <= 0
                or n % reference_lattice
                or sensors > reference_lattice**2
            ):
                raise ValueError(
                    "valid paired sensor count and dividing reference lattice required"
                )
            if layout == "off_reference" and n**2 - reference_lattice**2 < sensors:
                raise ValueError("not enough off-reference sensor locations")
            if (
                not donor.attrs.get("complete", False)
                or json.loads(donor["metadata/json"][()]).get("statistics_split") != "train"
            ):
                raise ValueError("normalization donor must be the completed training corpus")
            mean, scale = h["statistics/train_mean"][:], h["statistics/train_std"][:]
            if any(
                not np.array_equal(h[key][:], donor[key][:])
                for key in ("statistics/train_mean", "statistics/train_std")
            ):
                raise ValueError("shifted data must preserve source training normalization")
            self.normalizer = FieldNormalizer(mean, scale)
            self.splits = {
                name: list(map(int, h[f"splits/{name}"][:]))
                for name in ("train", "validation", "test")
            }
            if (
                self.splits["train"]
                or self.splits["validation"]
                or self.splits["test"] != list(range(h["fields"].shape[0]))
            ):
                raise ValueError("shifted corpus must have test-only exhaustive trajectory splits")
            if set(map(int, h["seed"][:])) & set(map(int, donor["seed"][:])):
                raise ValueError("shifted trajectory seeds overlap the development donor")
            self.n, self.sensors, self.sensor_lattice = n, int(sensors), int(reference_lattice)
            self.layout, self.noise_std = layout, float(noise_std)
            self.reynolds, self.original_train_ids = float(reynolds), []
            self.fields = torch.from_numpy(h["fields"][:].reshape(-1, h["time"].size, n * n, 3))
            self.velocity_derivatives = torch.from_numpy(h["velocity_time_derivative"][:])
            self.times = torch.tensor(h["time"][:], dtype=torch.float64, device=self.device)
            self.coords = torch.tensor(
                h["coordinates"][:].reshape(n * n, 3)[:, :2], device=self.device
            )
            self.conditions = torch.tensor(
                h["conditions"][:], device=self.device, dtype=torch.float32
            )
        expected = self.conditions.new_tensor([reynolds, 1.0, 4.0]).expand_as(self.conditions)
        if self.conditions.shape != (self.fields.shape[0], 3) or not torch.equal(
            self.conditions, expected
        ):
            raise ValueError("Reynolds/forcing conditions do not match the declared regime")
        if (
            self.fields.shape[1] < 3
            or not torch.isfinite(self.fields).all()
            or not torch.isfinite(self.velocity_derivatives).all()
        ):
            raise ValueError("finite fields/derivatives and at least three frames required")
        spacing = self.times.diff()
        if (
            not torch.isfinite(self.times).all()
            or not bool((spacing > 0).all())
            or not torch.allclose(spacing, spacing[:1].expand_as(spacing), atol=1e-8)
        ):
            raise ValueError("finite increasing uniformly sampled times required")
        axis = torch.arange(n, device=self.device, dtype=self.coords.dtype) * 2 * math.pi / n
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        if not torch.allclose(
            self.coords, torch.stack((x, y), -1).reshape(n * n, 2), atol=1e-6, rtol=1e-6
        ):
            raise ValueError("canonical endpoint-free 2pi-periodic physical grid required")
        self.spec = DataSpec(
            ("u", "v", "p"), ("dimensionless",) * 3, 2, (n, n), mesh_type="structured_periodic"
        )

    def training_batch(self, batch_size, *, seed):
        raise ValueError("held-out regime data cannot supply training batches")
