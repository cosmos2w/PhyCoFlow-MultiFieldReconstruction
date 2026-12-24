"""Resumable high-resolution DNS generation using the existing ETDRK4 solver."""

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

from simulation import KolmogorovSolver


@torch.no_grad()
def generate_large_dataset(
    path,
    *,
    n=256,
    trajectories=192,
    batch_size=8,
    burn_in=40.0,
    duration=30.0,
    save_dt=0.5,
    dt=0.005,
    seed=30000,
    device="cuda:0",
    max_batches=None,
):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to replace completed dataset {path}")
    if trajectories < 12 or batch_size < 1 or duration <= 0 or burn_in < 0:
        raise ValueError("need >=12 trajectories, positive batch/duration, nonnegative burn-in")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    if (
        save_dt <= 0
        or dt <= 0
        or any(
            not math.isclose(t / dt, round(t / dt), abs_tol=1e-8)
            for t in (burn_in, duration, save_dt)
        )
        or not math.isclose(duration / save_dt, round(duration / save_dt), abs_tol=1e-8)
    ):
        raise ValueError("saved times must align with solver steps")
    config = dict(
        n=n,
        trajectories=trajectories,
        batch_size=batch_size,
        burn_in=burn_in,
        duration=duration,
        save_dt=save_dt,
        dt=dt,
        seed=seed,
    )
    source_hash = hashlib.sha256(
        Path(__file__).read_bytes() + Path(__file__).with_name("simulation.py").read_bytes()
    ).hexdigest()
    identity = json.dumps({"config": config, "source_hash": source_hash}, sort_keys=True)
    partial = path.with_suffix(".partial.h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    solver = KolmogorovSolver(n, dt=dt, device=device)
    nt = round(duration / save_dt) + 1
    train_end, val_end = 2 * trajectories // 3, 5 * trajectories // 6
    if not partial.exists():
        with h5py.File(partial, "x") as h:
            h.attrs.update(
                identity=identity,
                completed_trajectories=0,
                elapsed_seconds=0.0,
                complete=False,
                schema_version="1.0",
                case_name="kolmogorov",
                field_names=json.dumps(["u", "v", "p"]),
                grid_shape=json.dumps([n, n]),
                field_units=json.dumps(["dimensionless"] * 3),
            )
            h.create_dataset(
                "fields",
                shape=(trajectories, nt, n * n, 1, 1, 3),
                dtype="f4",
                chunks=(1, 1, n * n, 1, 1, 3),
            )
            h.create_dataset(
                "velocity_time_derivative",
                shape=(trajectories, nt, n * n, 2),
                dtype="f4",
                chunks=(1, 1, n * n, 2),
            )
            coords = torch.stack((solver.x, solver.y, torch.zeros_like(solver.x)), -1)
            h.create_dataset(
                "coordinates", data=coords.cpu().float().reshape(n * n, 1, 1, 3).numpy()
            )
            h.create_dataset("conditions", data=np.tile([40.0, 1.0, 4.0], (trajectories, 1)))
            h.create_dataset("time", data=burn_in + np.arange(nt) * save_dt)
            h.create_dataset("trajectory_id", data=np.arange(trajectories))
            h.create_dataset("seed", data=np.arange(seed, seed + trajectories))
            for name, ids in {
                "train": np.arange(train_end),
                "validation": np.arange(train_end, val_end),
                "test": np.arange(val_end, trajectories),
            }.items():
                h.create_dataset(f"splits/{name}", data=ids)
    with h5py.File(partial, "r+") as h:
        if h.attrs["identity"] != identity:
            raise ValueError("partial dataset configuration or source differs")
        done = int(h.attrs["completed_trajectories"])
        stop = (
            trajectories
            if max_batches is None
            else min(trajectories, done + batch_size * max_batches)
        )
        for start in range(done, stop, batch_size):
            end = min(start + batch_size, trajectories)
            started = perf_counter()
            state = solver.initial(range(seed + start, seed + end))
            for step in range(round(burn_in / dt)):
                state = solver.step(state)
            for step in range(round(duration / dt) + 1):
                if step % round(save_dt / dt) == 0:
                    fields = solver.fields(state)
                    rhs = solver.nonlinear(state) - solver.k2 / solver.reynolds * state
                    velocity_dt = torch.stack(solver.velocity(rhs), 1)
                    if not torch.isfinite(fields).all() or not torch.isfinite(velocity_dt).all():
                        raise FloatingPointError(
                            f"nonfinite DNS batch {start}:{end} at step {step}"
                        )
                    frame = step // round(save_dt / dt)
                    h["fields"][start:end, frame] = (
                        fields.permute(0, 2, 3, 1)
                        .cpu()
                        .float()
                        .reshape(end - start, n * n, 1, 1, 3)
                        .numpy()
                    )
                    h["velocity_time_derivative"][start:end, frame] = (
                        velocity_dt.permute(0, 2, 3, 1)
                        .cpu()
                        .float()
                        .reshape(end - start, n * n, 2)
                        .numpy()
                    )
                if step < round(duration / dt):
                    state = solver.step(state)
            h.flush()
            h.attrs["completed_trajectories"] = end
            h.attrs["elapsed_seconds"] += perf_counter() - started
            h.flush()
            print(
                f"DNS {n}: {end}/{trajectories} trajectories; {h.attrs['elapsed_seconds']:.1f}s",
                flush=True,
            )
        done = int(h.attrs["completed_trajectories"])
        if done < trajectories:
            return {"completed_trajectories": done, "complete": False}
        count, sums, squares = 0, np.zeros(3), np.zeros(3)
        for start in range(0, train_end, batch_size):
            values = h["fields"][start : min(start + batch_size, train_end)].reshape(-1, 3)
            sums += values.sum(0, dtype=np.float64)
            squares += np.einsum("ij,ij->j", values, values, dtype=np.float64)
            count += values.shape[0]
        mean = sums / count
        std = np.sqrt(np.maximum(squares / count - mean**2, 0))
        if np.any(std <= 1e-8):
            raise ValueError("training fields have degenerate normalization")
        # Finalization can be repeated safely after an interrupted statistics pass.
        for key, data in {"statistics/train_mean": mean, "statistics/train_std": std}.items():
            if key in h:
                h[key][...] = data
            else:
                h.create_dataset(key, data=data)
        metadata = {
            **config,
            "dataset_id": f"kolmogorov_scaleup_{n}_v1",
            "source_hash": source_hash,
            "elapsed_seconds": float(h.attrs["elapsed_seconds"]),
            "statistics_split": "train",
            "temporal_derivative_source": "DNS_instantaneous_vorticity_RHS",
            "solver": "dealiased_ETDRK4_float64",
            "Re": 40.0,
            "forcing": "sin(4y) e_x",
        }
        if "metadata/json" in h:
            h["metadata/json"][()] = json.dumps(metadata)
        else:
            h.create_dataset("metadata/json", data=json.dumps(metadata))
        h.attrs["complete"] = True
        h.flush()
    partial.replace(path)
    print(json.dumps(metadata, indent=2), flush=True)
    return {**metadata, "completed_trajectories": trajectories, "complete": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name, default in (("n", 256), ("trajectories", 192), ("batch_size", 8), ("seed", 30000)):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in (("burn_in", 40.0), ("duration", 30.0), ("save_dt", 0.5), ("dt", 0.005)):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-batches", type=int)
    args = vars(parser.parse_args())
    output = args.pop("output")
    torch.set_num_threads(4)
    generate_large_dataset(output, **args)
