"""Versioned KS/Brusselator generation in the existing canonical HDF5 schema."""

import hashlib
import importlib.util
import json
import math
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

CASES = Path(__file__).resolve().parents[1]


def solver_class(case):
    if case not in ("ks", "brusselator"):
        raise ValueError("case must be ks or brusselator")
    path = CASES / case / "numerics.py"
    spec = importlib.util.spec_from_file_location(f"extension_{case}_numerics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KSSolver if case == "ks" else module.BrusselatorSolver


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def generate_dataset(
    path,
    *,
    case,
    n,
    seeds,
    splits,
    batch_size,
    burn_in,
    duration,
    save_dt,
    dt,
    device="cpu",
    max_batches=None,
):
    """Create a new dataset; independent trajectory IDs define the stored splits."""
    path = Path(path).resolve()
    if path.exists() or path.with_suffix(".manifest.json").exists():
        raise FileExistsError(f"refusing to replace completed dataset {path}")
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    for name, value in (("batch_size", batch_size), ("max_batches", max_batches)):
        if name == "max_batches" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        not seeds
        or any(isinstance(s, bool) or not isinstance(s, Integral) or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be distinct nonnegative integers")
    if set(splits) != {"train", "validation", "test"} or any(not ids for ids in splits.values()):
        raise ValueError("nonempty train/validation/test trajectory splits required")
    ids = [i for cohort in splits.values() for i in cohort]
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids) or sorted(ids) != list(
        range(len(seeds))
    ):
        raise ValueError("splits must partition every trajectory exactly once")
    if any(
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        for value in (burn_in, duration, save_dt, dt)
    ):
        raise ValueError("finite numeric time settings required")
    if burn_in < 0 or dt <= 0 or save_dt <= 0 or duration < 2 * save_dt:
        raise ValueError("positive time steps and at least three saved frames required")
    if any(
        not math.isclose(value / dt, round(value / dt), rel_tol=0, abs_tol=1e-8)
        for value in (burn_in, duration, save_dt)
    ) or not math.isclose(duration / save_dt, round(duration / save_dt), rel_tol=0, abs_tol=1e-8):
        raise ValueError("all saved times must align with exact solver steps")
    solver = solver_class(case)(n, dt=dt, device=device)
    config = {
        "case": case,
        "n": n,
        "seeds": list(seeds),
        "splits": splits,
        "batch_size": batch_size,
        "burn_in": burn_in,
        "duration": duration,
        "save_dt": save_dt,
        "dt": dt,
    }
    sources = {
        str(p.relative_to(CASES)): file_sha256(p)
        for p in (Path(__file__), CASES / case / "numerics.py")
    }
    identity = json.dumps({"config": config, "sources": sources}, sort_keys=True)
    partial = path.with_suffix(".partial.h5")
    archive = path.with_suffix(".sources.json")
    source_text = (
        json.dumps({name: (CASES / name).read_text() for name in sources}, indent=2, sort_keys=True)
        + "\n"
    )
    archive_sha = hashlib.sha256(source_text.encode()).hexdigest()
    if archive.exists() and file_sha256(archive) != archive_sha:
        raise ValueError("dataset source archive differs from executing implementation")
    if partial.exists() and not archive.exists():
        raise ValueError("partial dataset is missing its source archive")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        archive.write_text(source_text)
    count, nt, channels = len(seeds), round(duration / save_dt) + 1, 1 if case == "ks" else 2
    points = n if case == "ks" else n * n
    started = perf_counter()
    if not partial.exists():
        with h5py.File(partial, "x") as h:
            h.attrs.update(
                identity=identity,
                complete=False,
                completed_trajectories=0,
                schema_version="1.0",
                case_name=case,
                field_names=json.dumps(["u"] if case == "ks" else ["u", "v"]),
                field_units=json.dumps(["dimensionless"] * channels),
                grid_shape=json.dumps([n] if case == "ks" else [n, n]),
            )
            h.create_dataset(
                "fields",
                shape=(count, nt, points, 1, 1, channels),
                dtype="f4",
                chunks=(1, 1, points, 1, 1, channels),
            )
            x = solver.x.cpu().numpy().reshape(-1)
            y = np.zeros_like(x) if case == "ks" else solver.y.cpu().numpy().reshape(-1)
            coords = np.stack((x, y, np.zeros_like(x)), -1)
            h.create_dataset("coordinates", data=coords.reshape(points, 1, 1, 3).astype("f4"))
            h.create_dataset("time", data=burn_in + np.arange(nt) * save_dt)
            conditions = [1.0, 1.0, 1.0] if case == "ks" else [1.0, 3.0, 1.0, 0.1]
            h.create_dataset("conditions", data=np.tile(conditions, (count, 1)))
            h.create_dataset("trajectory_id", data=np.asarray(seeds, dtype="i8"))
            h.create_dataset("seed", data=np.asarray(seeds, dtype="i8"))
            for name, ids in splits.items():
                h.create_dataset(f"splits/{name}", data=np.asarray(ids, dtype="i8"))
    with h5py.File(partial, "r+") as h:
        if h.attrs["identity"] != identity:
            raise ValueError("partial dataset identity differs from requested configuration/source")
        done = int(h.attrs["completed_trajectories"])
        stop = count if max_batches is None else min(count, done + batch_size * max_batches)
        for start in range(done, stop, batch_size):
            end = min(count, start + batch_size)
            state = solver.initial(seeds[start:end])
            for _ in range(round(burn_in / dt)):
                state = solver.step(state)
            for step in range(round(duration / dt) + 1):
                if step % round(save_dt / dt) == 0:
                    fields = solver.fields(state)
                    if not bool(torch.isfinite(fields).all()):
                        raise FloatingPointError(
                            f"nonfinite {case} DNS batch {start}:{end}, step {step}"
                        )
                    h["fields"][start:end, step // round(save_dt / dt)] = (
                        fields.movedim(1, -1)
                        .cpu()
                        .float()
                        .reshape(end - start, points, 1, 1, channels)
                        .numpy()
                    )
                if step < round(duration / dt):
                    state = solver.step(state)
            h.flush()
            h.attrs["completed_trajectories"] = end
            h.flush()
            print(
                f"{case} DNS {n}: {end}/{count} trajectories; {perf_counter() - started:.1f}s",
                flush=True,
            )
        if int(h.attrs["completed_trajectories"]) < count:
            return {
                "complete": False,
                "completed_trajectories": int(h.attrs["completed_trajectories"]),
            }
        total, sums, squares = 0, np.zeros(channels), np.zeros(channels)
        for index in splits["train"]:
            values = h["fields"][index].reshape(-1, channels)
            total += len(values)
            sums += values.sum(0, dtype=np.float64)
            squares += np.einsum("ij,ij->j", values, values, dtype=np.float64)
        mean = sums / total
        std = np.sqrt(np.maximum(squares / total - mean**2, 0))
        if not np.isfinite(std).all() or np.any(std <= 1e-8):
            raise ValueError("degenerate training normalization")
        for name, value in (("statistics/train_mean", mean), ("statistics/train_std", std)):
            if name in h:
                h[name][...] = value
            else:
                h.create_dataset(name, data=value)
        metadata = {
            **config,
            "dataset_id": f"{case}_extension_{n}_v1",
            "source_sha256": sources,
            "statistics_split": "train",
            "solver": "float64_ETDRK4_dealiased"
            if case == "ks"
            else "float64_Strang_spectral_diffusion_RK4_reaction",
            "initial_condition": "fixed_continuous_Fourier_v1",
            "domain_length": solver.domain_length,
        }
        if "metadata/json" in h:
            h["metadata/json"][()] = json.dumps(metadata, sort_keys=True)
        else:
            h.create_dataset("metadata/json", data=json.dumps(metadata, sort_keys=True))
        h.attrs["complete"] = True
        h.flush()
    partial.replace(path)
    receipt = {
        "complete": True,
        "path": str(path),
        "sha256": file_sha256(path),
        "metadata": metadata,
        "source_archive_sha256": archive_sha,
    }
    with path.with_suffix(".manifest.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt
