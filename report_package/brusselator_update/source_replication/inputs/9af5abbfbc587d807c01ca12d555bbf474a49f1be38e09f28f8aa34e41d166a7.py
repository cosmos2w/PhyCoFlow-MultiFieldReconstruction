"""Batched ETDRK4 solver derived from datagen/navier_stokes/viz.ipynb.

Physical state tensors use [batch, channel, y, x]. The model-facing adapter
converts to the repository's [batch, point, channel] convention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch


class KolmogorovSolver:
    def __init__(
        self,
        n,
        dt=0.01,
        reynolds=40.0,
        amplitude=1.0,
        wavenumber=4,
        device="cpu",
        dtype=torch.float64,
    ):
        if n < 16 or n % 2 or dt <= 0 or reynolds <= 0:
            raise ValueError("solver requires an even grid >=16, positive dt and Re")
        self.n, self.dt = n, dt
        self.reynolds, self.amplitude, self.wavenumber = reynolds, amplitude, wavenumber
        self.device, self.dtype = torch.device(device), dtype
        axis = torch.arange(n, device=device, dtype=dtype) * (2 * math.pi / n)
        self.y, self.x = torch.meshgrid(axis, axis, indexing="ij")
        modes = torch.fft.fftfreq(n, d=1 / n, device=device, dtype=dtype)
        self.ky, self.kx = torch.meshgrid(modes, modes, indexing="ij")
        self.k2 = self.kx.square() + self.ky.square()
        self.inv_k2 = torch.where(self.k2 > 0, 1 / self.k2.clamp_min(1), 0.0)
        self.dealias = (self.kx.abs() < n / 3) & (self.ky.abs() < n / 3)
        self.force_x = amplitude * torch.sin(wavenumber * self.y)
        self.force_hat = torch.fft.fft2(-amplitude * wavenumber * torch.cos(wavenumber * self.y))
        linear = -self.k2 / reynolds
        # Contour-averaged ETDRK4 coefficients, as in the existing notebook.
        roots = torch.exp(1j * math.pi * (torch.arange(16, device=device, dtype=dtype) + 0.5) / 16)
        lr = dt * linear[..., None] + roots
        self.E, self.E2 = torch.exp(dt * linear), torch.exp(0.5 * dt * linear)
        self.Q = dt * ((torch.exp(lr / 2) - 1) / lr).mean(-1).real
        self.f1 = (
            dt * ((-4 - lr + torch.exp(lr) * (4 - 3 * lr + lr.square())) / lr**3).mean(-1).real
        )
        self.f2 = dt * ((2 + lr + torch.exp(lr) * (-2 + lr)) / lr**3).mean(-1).real
        self.f3 = (
            dt * ((-4 - 3 * lr - lr.square() + torch.exp(lr) * (4 - lr)) / lr**3).mean(-1).real
        )

    def derivative(self, value, axis):
        wave = self.kx if axis == "x" else self.ky
        return torch.fft.ifft2(1j * wave * torch.fft.fft2(value)).real

    def velocity(self, omega_hat):
        psi_hat = self.inv_k2 * omega_hat
        return (
            torch.fft.ifft2(1j * self.ky * psi_hat).real,
            torch.fft.ifft2(-1j * self.kx * psi_hat).real,
        )

    def nonlinear(self, state):
        u, v = self.velocity(state)
        wx = torch.fft.ifft2(1j * self.kx * state).real
        wy = torch.fft.ifft2(1j * self.ky * state).real
        return (-torch.fft.fft2(u * wx + v * wy) + self.force_hat) * self.dealias

    def step(self, state):
        nv = self.nonlinear(state)
        a = self.E2 * state + self.Q * nv
        na = self.nonlinear(a)
        b = self.E2 * state + self.Q * na
        nb = self.nonlinear(b)
        c = self.E2 * a + self.Q * (2 * nb - nv)
        nc = self.nonlinear(c)
        result = (
            self.E * state + self.f1 * nv + 2 * self.f2 * (na + nb) + self.f3 * nc
        ) * self.dealias
        return torch.where(self.k2 == 0, 0.0, result)

    def fields(self, state):
        u, v = self.velocity(state)
        au = (
            torch.fft.fft2(u * self.derivative(u, "x") + v * self.derivative(u, "y")) * self.dealias
        )
        av = (
            torch.fft.fft2(u * self.derivative(v, "x") + v * self.derivative(v, "y")) * self.dealias
        )
        pressure = torch.fft.ifft2((1j * self.kx * au + 1j * self.ky * av) * self.inv_k2).real
        return torch.stack((u, v, pressure), dim=-3)

    def initial(self, seeds):
        states = []
        for seed in seeds:
            # An analytic low-mode perturbation permits matched resolution checks.
            rng = np.random.default_rng(seed)
            perturbation = torch.zeros_like(self.x)
            for kx in range(1, 5):
                for ky in range(5):
                    phase, coeff = rng.uniform(0, 2 * math.pi), rng.standard_normal()
                    perturbation += (
                        coeff
                        * math.exp(-0.15 * (kx * kx + ky * ky))
                        * torch.cos(kx * self.x + ky * self.y + phase)
                    )
            perturbation = 0.5 * perturbation / perturbation.square().mean().sqrt()
            laminar = (
                -self.amplitude
                * self.reynolds
                / self.wavenumber
                * torch.cos(self.wavenumber * self.y)
            )
            states.append(torch.fft.fft2(laminar + perturbation) * self.dealias)
        return torch.stack(states)

    def forecast(self, fields, horizon):
        """Project raw velocity to resolved solenoidal modes, then integrate.

        Preserve mean velocities: curl alone loses these physically relevant modes.
        Kolmogorov generation uses zero mean; reconstruction need not do so.
        """
        if horizon < 0 or not math.isclose(
            horizon / self.dt, round(horizon / self.dt), abs_tol=1e-8
        ):
            raise ValueError("forecast horizon must be a nonnegative integer multiple of dt")
        u, v = fields[:, 0], fields[:, 1]
        means = fields[:, :2].mean((-2, -1), keepdim=True)
        state = torch.fft.fft2(self.derivative(v, "x") - self.derivative(u, "y")) * self.dealias
        start = self.fields(state)
        start[:, :2] += means

        # Uniform velocity advects vorticity; include it in every ETDRK4 substage.
        def nonlinear(s):
            return self.nonlinear(s) - 1j * (means[:, 0] * self.kx + means[:, 1] * self.ky) * s

        for _ in range(round(horizon / self.dt)):
            nv = nonlinear(state)
            a = self.E2 * state + self.Q * nv
            na = nonlinear(a)
            b = self.E2 * state + self.Q * na
            nb = nonlinear(b)
            c = self.E2 * a + self.Q * (2 * nb - nv)
            state = (
                self.E * state + self.f1 * nv + 2 * self.f2 * (na + nb) + self.f3 * nonlinear(c)
            ) * self.dealias
        end = self.fields(state)
        end[:, :2] += means
        return start, end


@torch.no_grad()
def generate_dataset(
    path,
    *,
    n=64,
    trajectories=40,
    burn_in=40.0,
    duration=10.0,
    save_dt=0.1,
    dt=0.01,
    seed=19000,
    device="cuda:0",
):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to replace existing dataset {path}")
    if trajectories < 10 or duration <= 0 or burn_in < 0:
        raise ValueError("need >=10 trajectories, nonnegative burn-in, positive duration")
    for value in (burn_in, duration, save_dt):
        if not math.isclose(value / dt, round(value / dt), abs_tol=1e-8):
            raise ValueError("times must be integer multiples of solver dt")
    path.parent.mkdir(parents=True, exist_ok=True)
    solver = KolmogorovSolver(n, dt=dt, device=device)
    seeds = list(range(seed, seed + trajectories))
    state = solver.initial(seeds)
    started = perf_counter()
    for step in range(round(burn_in / dt)):
        state = solver.step(state)
        if (step + 1) % 1000 == 0:
            print(
                f"burn-in {step + 1}/{round(burn_in / dt)}; {perf_counter() - started:.1f}s",
                flush=True,
            )
    snapshots = []
    for step in range(round(duration / dt) + 1):
        if step % round(save_dt / dt) == 0:
            snapshots.append(solver.fields(state).cpu().float())
        if step < round(duration / dt):
            state = solver.step(state)
    fields = torch.stack(snapshots, dim=1)  # B,T,C,H,W
    if not torch.isfinite(fields).all():
        raise FloatingPointError("solver generated nonfinite fields")
    nt = fields.shape[1]
    train_end, val_end = int(0.7 * trajectories), int(0.85 * trajectories)
    splits = {
        "train": np.arange(train_end),
        "validation": np.arange(train_end, val_end),
        "test": np.arange(val_end, trajectories),
    }
    training = fields[:train_end].double()
    mean, std = training.mean((0, 1, 3, 4)), training.std((0, 1, 3, 4), correction=0)
    coords = torch.stack((solver.x, solver.y, torch.zeros_like(solver.x)), -1).cpu().float()
    metadata = {
        "dataset_id": "kolmogorov_generated_pilot_v1",
        "n": n,
        "trajectories": trajectories,
        "burn_in": burn_in,
        "duration": duration,
        "save_dt": save_dt,
        "dt": dt,
        "seeds": seeds,
        "Re": 40.0,
        "forcing": "sin(4y) e_x",
        "solver": "dealiased_ETDRK4_float64",
        "source": "datagen/navier_stokes/viz.ipynb",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - started,
        "statistics_split": "train",
    }
    with h5py.File(path, "x") as h:
        h.attrs.update(
            schema_version="1.0",
            case_name="kolmogorov",
            field_names=json.dumps(["u", "v", "p"]),
            grid_shape=json.dumps([n, n]),
            field_units=json.dumps(["dimensionless"] * 3),
        )
        values = fields.permute(0, 1, 3, 4, 2).reshape(trajectories, nt, n * n, 1, 1, 3)
        h.create_dataset("fields", data=values.numpy(), chunks=(1, 1, n * n, 1, 1, 3))
        h.create_dataset("coordinates", data=coords.reshape(n * n, 1, 1, 3).numpy())
        h.create_dataset("time", data=burn_in + np.arange(nt) * save_dt)
        h.create_dataset("conditions", data=np.tile([40.0, 1.0, 4.0], (trajectories, 1)))
        h.create_dataset("trajectory_id", data=np.arange(trajectories))
        h.create_dataset("seed", data=seeds)
        for name, ids in splits.items():
            h.create_dataset(f"splits/{name}", data=ids)
        h.create_dataset("statistics/train_mean", data=mean.numpy())
        h.create_dataset("statistics/train_std", data=std.numpy())
        h.create_dataset("metadata/json", data=json.dumps(metadata))
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--trajectories", type=int, default=40)
    parser.add_argument("--burn-in", type=float, default=40.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    generate_dataset(
        args.output,
        n=args.n,
        trajectories=args.trajectories,
        burn_in=args.burn_in,
        duration=args.duration,
        device=args.device,
    )
