"""Shifted-regime held-out DNS using the existing solver and frozen development normalization."""

import argparse
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
from canonical_benchmark import file_sha256, write_json
from simulation import KolmogorovSolver


@torch.no_grad()
def generate_regime_dataset(
    path,
    reference,
    *,
    seeds,
    reynolds,
    n=None,
    batch_size=8,
    burn_in=40.0,
    duration=30.0,
    save_dt=0.5,
    dt=0.005,
    device="cuda:0",
    excluded_datasets=(),
    max_batches=None,
):
    path, reference = Path(path), Path(reference).resolve()
    if path.exists():
        raise FileExistsError(f"refusing to replace completed regime data: {path}")
    seeds = list(seeds)
    if (
        not seeds
        or any(
            not isinstance(s, Integral) or isinstance(s, bool) or not 0 <= s < 2**63 for s in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("regime requires distinct nonnegative integer seeds")
    seeds = list(map(int, seeds))
    if not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("positive integer batch size required")
    if max_batches is not None and (not isinstance(max_batches, Integral) or max_batches < 1):
        raise ValueError("max_batches must be a positive integer")
    if (
        any(not math.isfinite(v) for v in (burn_in, duration, save_dt, dt))
        or dt <= 0
        or save_dt <= 0
        or burn_in < 0
        or duration < 2 * save_dt
        or any(
            not math.isclose(v / dt, round(v / dt), abs_tol=1e-8)
            for v in (burn_in, duration, save_dt)
        )
        or not math.isclose(duration / save_dt, round(duration / save_dt), abs_tol=1e-8)
    ):
        raise ValueError(
            "times must align with positive solver steps and provide three saved frames"
        )
    if not math.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("Reynolds number must be finite and positive")
    with h5py.File(reference, "r") as h:
        metadata = json.loads(h["metadata/json"][()])
        if not h.attrs.get("complete", False) or metadata.get("statistics_split") != "train":
            raise ValueError("normalization donor must be a completed development training corpus")
        reference_n, m = json.loads(h.attrs["grid_shape"])
        if reference_n != m:
            raise ValueError("regime requires the square development grid")
        mean, std = h["statistics/train_mean"][:], h["statistics/train_std"][:]
        development_seeds = list(map(int, h["seed"][:]))
    n = reference_n if n is None else n
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 16 or n % 2:
        raise ValueError("regime grid must be even and at least 16")
    n = int(n)
    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 1e-8).all())
    ):
        raise ValueError("donor normalization must have three finite means and positive scales")
    exclusions = []
    for source in sorted({reference, *(Path(p).resolve() for p in excluded_datasets)}):
        with h5py.File(source, "r") as h:
            prior = list(map(int, h["seed"][:]))
            raw_metadata = h["metadata/json"][()] if "metadata/json" in h else ""
            if isinstance(raw_metadata, bytes):
                raw_metadata = raw_metadata.decode()
            header = {
                "seeds": prior,
                "metadata": raw_metadata,
                "identity": str(h.attrs.get("identity", "")),
                "grid_shape": str(h.attrs.get("grid_shape", "")),
                "complete": bool(h.attrs.get("complete", False)),
            }
        if set(seeds) & set(prior):
            raise ValueError(f"regime seeds overlap excluded corpus {source}")
        exclusions.append(
            {
                "path": str(source),
                "seeds": prior,
                "header_seed_sha256": hashlib.sha256(
                    json.dumps(header, sort_keys=True).encode()
                ).hexdigest(),
            }
        )
    normalization_hash = hashlib.sha256(mean.tobytes() + std.tobytes()).hexdigest()
    snapshot = {
        name: {
            "sha256": file_sha256(Path(__file__).with_name(name)),
            "text": Path(__file__).with_name(name).read_text(),
        }
        for name in ("regime_dataset.py", "simulation.py")
    }
    config = {
        "n": n,
        "reference_grid": reference_n,
        "reynolds": float(reynolds),
        "seeds": seeds,
        "batch_size": batch_size,
        "burn_in": burn_in,
        "duration": duration,
        "save_dt": save_dt,
        "dt": dt,
        "device": str(device),
        "statistics_source": str(reference),
        "normalization_sha256": normalization_hash,
        "development_seeds": development_seeds,
        "exclusions": exclusions,
        "runtime": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
        },
        "source_hashes": {name: v["sha256"] for name, v in snapshot.items()},
    }
    identity = json.dumps(config, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.h5")
    if partial.exists():
        with h5py.File(partial, "r") as h:
            if h.attrs["identity"] != identity:
                raise ValueError("regime resume contract changed")
    source_path = path.with_suffix(".source.json")
    if source_path.exists() and json.loads(source_path.read_text()) != snapshot:
        raise ValueError("regime source contract changed")
    if not source_path.exists():
        write_json(source_path, snapshot)
    solver = KolmogorovSolver(n, dt=dt, reynolds=reynolds, device=device)
    nt, count = round(duration / save_dt) + 1, len(seeds)
    if not partial.exists():
        with h5py.File(partial, "x") as h:
            h.attrs.update(
                identity=identity,
                complete=False,
                completed_trajectories=0,
                elapsed_seconds=0.0,
                schema_version="1.0",
                case_name="kolmogorov",
                field_names=json.dumps(["u", "v", "p"]),
                grid_shape=json.dumps([n, n]),
                field_units=json.dumps(["dimensionless"] * 3),
                role="regime_confirmation_only",
            )
            h.create_dataset(
                "fields",
                shape=(count, nt, n * n, 1, 1, 3),
                dtype="f4",
                chunks=(1, 1, n * n, 1, 1, 3),
            )
            h.create_dataset(
                "velocity_time_derivative",
                shape=(count, nt, n * n, 2),
                dtype="f4",
                chunks=(1, 1, n * n, 2),
            )
            coords = torch.stack((solver.x, solver.y, torch.zeros_like(solver.x)), -1)
            h.create_dataset(
                "coordinates", data=coords.cpu().float().reshape(n * n, 1, 1, 3).numpy()
            )
            h.create_dataset("conditions", data=np.tile([reynolds, 1.0, 4.0], (count, 1)))
            h.create_dataset("time", data=burn_in + np.arange(nt) * save_dt)
            h.create_dataset("trajectory_id", data=np.arange(count))
            h.create_dataset("seed", data=np.asarray(seeds, dtype=np.int64))
            for split in ("train", "validation", "test"):
                h.create_dataset(f"splits/{split}", data=np.arange(count if split == "test" else 0))
            h.create_dataset("statistics/train_mean", data=mean)
            h.create_dataset("statistics/train_std", data=std)
    with h5py.File(partial, "r+") as h:
        done = int(h.attrs["completed_trajectories"])
        if not 0 <= done <= count or (done != count and done % batch_size):
            raise ValueError("invalid completed-batch progress in partial regime data")
        stop = count if max_batches is None else min(count, done + batch_size * max_batches)
        for start in range(done, stop, batch_size):
            started = perf_counter()
            end = min(start + batch_size, count)
            state = solver.initial(seeds[start:end])
            for _ in range(round(burn_in / dt)):
                state = solver.step(state)
            for step in range(round(duration / dt) + 1):
                if step % round(save_dt / dt) == 0:
                    fields = solver.fields(state)
                    rhs = solver.nonlinear(state) - solver.k2 / solver.reynolds * state
                    derivative = torch.stack(solver.velocity(rhs), 1)
                    if not torch.isfinite(fields).all() or not torch.isfinite(derivative).all():
                        raise FloatingPointError(
                            f"nonfinite regime DNS at batch {start}, step {step}"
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
                        derivative.permute(0, 2, 3, 1)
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
            print(f"Confirmation DNS: {end}/{count} trajectories", flush=True)
        if int(h.attrs["completed_trajectories"]) < count:
            return {
                "complete": False,
                "completed_trajectories": int(h.attrs["completed_trajectories"]),
            }
        result = {
            **config,
            "role": "regime_confirmation_only",
            "statistics_split": "external_development_train",
            "temporal_derivative_source": "DNS_instantaneous_vorticity_RHS",
            "solver": "dealiased_ETDRK4_float64",
            "Re": float(reynolds),
            "forcing": "sin(4y) e_x",
            "elapsed_seconds": float(h.attrs["elapsed_seconds"]),
        }
        if "metadata/json" in h:
            h["metadata/json"][()] = json.dumps(result)
        else:
            h.create_dataset("metadata/json", data=json.dumps(result))
        h.attrs["complete"] = True
        h.flush()
    partial.replace(path)
    return {**result, "complete": True, "completed_trajectories": count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--reynolds", type=float, required=True)
    parser.add_argument("--n", type=int)
    parser.add_argument("--excluded-datasets", nargs="*", type=Path, default=[])
    parser.add_argument("--seed-start", type=int, default=60000)
    parser.add_argument("--trajectories", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    for name, default in (("burn_in", 40.0), ("duration", 30.0), ("save_dt", 0.5), ("dt", 0.005)):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-batches", type=int)
    args = vars(parser.parse_args())
    seed_start, count = args.pop("seed_start"), args.pop("trajectories")
    torch.set_num_threads(4)
    result = generate_regime_dataset(**args, seeds=range(seed_start, seed_start + count))
    print(json.dumps(result, indent=2), flush=True)
