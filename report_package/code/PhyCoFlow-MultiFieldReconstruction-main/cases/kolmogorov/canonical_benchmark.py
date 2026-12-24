"""Matched Kolmogorov pilot using existing diffusion and coherence implementations.

This case-owned experiment deliberately uses one loop for ALL child arms: the
generic physics and coherence trainers have different data-retention semantics.
Run from any directory with --config and --output. Artifacts are local only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
import yaml
from physical_metrics import compare_fields, relative_l2
from physics import KolmogorovPhysics
from simulation import KolmogorovSolver

from phycoflow_reconstruction.coherence.registry import build_coherence_family
from phycoflow_reconstruction.contracts import DataSpec, ObservationBatch
from phycoflow_reconstruction.data.normalization import FieldNormalizer
from phycoflow_reconstruction.models.generative.diffusion_pde import DiffusionPDEModel
from phycoflow_reconstruction.training.coherence_calibration import gradient_norm, loss_gradients
from phycoflow_reconstruction.training.run_store import file_sha256

PROJECT = Path(__file__).resolve().parents[2]
FAMILIES = {"A": "global_distribution", "B": "cross_spectrum", "C": "topology"}
ARMS = ("Data", "PDE", "A", "B", "C", "AB", "AC", "BC", "ABC")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def model_inputs(batch):
    """Prevent dense target, temporal derivatives, and auxiliary context leakage."""
    return replace(
        batch, target_fields=None, metadata={"query_indices": batch.metadata["query_indices"]}
    )


class PilotData:
    def __init__(self, path, *, device="cuda:0", sensors=32):
        self.path, self.device, self.sensors = Path(path), torch.device(device), sensors
        with h5py.File(path, "r") as h:
            n, m = json.loads(h.attrs["grid_shape"])
            if n != m or tuple(json.loads(h.attrs["field_names"])) != ("u", "v", "p"):
                raise ValueError("benchmark requires square u,v,p fields")
            self.n = n
            self.fields = torch.tensor(
                h["fields"][:].reshape(-1, h["time"].size, n * n, 3), device=device
            )
            self.times = torch.tensor(h["time"][:], dtype=torch.float64, device=device)
            self.conditions = torch.tensor(h["conditions"][:], device=device, dtype=torch.float32)
            self.coords = torch.tensor(h["coordinates"][:].reshape(n * n, 3)[:, :2], device=device)
            self.normalizer = FieldNormalizer(
                h["statistics/train_mean"][:], h["statistics/train_std"][:]
            )
            self.splits = {
                s: list(map(int, h[f"splits/{s}"][:])) for s in ("train", "validation", "test")
            }
        if self.fields.shape[1] < 3 or not 0 < sensors <= n * n:
            raise ValueError("need at least three frames and valid sensor count")
        all_ids = [item for ids in self.splits.values() for item in ids]
        if len(set(all_ids)) != len(all_ids) or sorted(all_ids) != list(
            range(self.fields.shape[0])
        ):
            raise ValueError("trajectory splits must be exhaustive and disjoint")
        if not torch.isfinite(self.fields).all() or not bool((self.times.diff() > 0).all()):
            raise ValueError("data must be finite with increasing times")
        axis = torch.arange(n, device=device, dtype=self.coords.dtype) * 2 * math.pi / n
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        expected_coords = torch.stack((xx, yy), -1).reshape(n * n, 2)
        if not torch.allclose(self.coords, expected_coords, atol=1e-6, rtol=1e-6):
            raise ValueError("canonical benchmark requires endpoint-free 2pi-periodic x-fast grid")
        expected_conditions = self.conditions.new_tensor([40.0, 1.0, 4.0]).expand_as(
            self.conditions
        )
        if not torch.equal(self.conditions, expected_conditions):
            raise ValueError("this benchmark is restricted to Re=40, amplitude=1, forcing mode=4")
        if not torch.allclose(
            self.times.diff(), self.times.diff()[:1].expand_as(self.times.diff()), atol=1e-8
        ):
            raise ValueError("forecast evaluation requires uniformly saved times")
        self.spec = DataSpec(
            ("u", "v", "p"), ("dimensionless",) * 3, 2, (n, n), mesh_type="structured_periodic"
        )

    def batch(self, trajectories, frames, *, seed):
        ids = torch.as_tensor(trajectories, device=self.device)
        times = torch.as_tensor(frames, device=self.device)
        if bool((times < 1).any()) or bool((times >= self.fields.shape[1] - 1).any()):
            raise ValueError("benchmark snapshots need two training/evaluation neighbors")
        target = self.normalizer.encode(self.fields[ids, times])
        b, n, _ = target.shape
        gen = torch.Generator(device=self.device).manual_seed(seed)
        positions = torch.rand(b, n, device=self.device, generator=gen).argsort(1)[
            :, : self.sensors
        ]
        obs_ids = positions.repeat(1, 2)
        field_ids = torch.cat((torch.zeros_like(positions), torch.ones_like(positions)), 1)
        rows = torch.arange(b, device=self.device)[:, None]
        dt = (self.times[times + 1] - self.times[times - 1]).to(target.dtype)[:, None, None]
        derivative = (self.fields[ids, times + 1] - self.fields[ids, times - 1]) / dt
        normalized_coords = self.coords / (2 * math.pi)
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
                "sample_context": {
                    "conditions": self.conditions[ids],
                    "physics": {"temporal_derivative": derivative},
                },
            },
        )

    def training_batch(self, batch_size, *, seed):
        if batch_size > len(self.splits["train"]):
            raise ValueError("use distinct trajectories per batch for ensemble coherence")
        rng = np.random.default_rng(seed)
        ids = rng.choice(self.splits["train"], batch_size, replace=False)
        frames = rng.integers(1, self.fields.shape[1] - 1, size=batch_size)
        return self.batch(ids, frames, seed=seed + 100003)

    def evaluation_batches(self, split, *, seed=2027, snapshots=3):
        # Fix IDs, locations, and per-batch seeds identically for every model arm.
        frames = np.linspace(1, max(1, self.fields.shape[1] - 12), snapshots).astype(int)
        for t in frames:
            ids = self.splits[split]
            yield self.batch(ids, [int(t)] * len(ids), seed=seed + int(t))


def make_model(cfg, data):
    return DiffusionPDEModel(3, (data.n, data.n), **cfg["model"]).to(data.device)


def reconstruct(model, batch, *, steps, seed):
    generator = torch.Generator(device=batch.obs_values.device).manual_seed(seed)
    return model.differentiable_reconstruct(model_inputs(batch), steps=steps, generator=generator)


@torch.no_grad()
def validation_mse(model, data, cfg):
    model.eval()
    errors = []
    for i, batch in enumerate(
        data.evaluation_batches("validation", snapshots=cfg["validation_snapshots"])
    ):
        p = reconstruct(model, batch, steps=cfg["sampling_steps"], seed=2027 + i)
        errors.append(float((p - batch.target_fields).square().mean()))
    return float(np.mean(errors))


def save_checkpoint(path, model, *, step, config_hash, source_hash=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "step": step,
            "config_hash": config_hash,
            "source_hash": source_hash,
        },
        temp,
    )
    temp.replace(path)


def load_checkpoint(path, model, config_hash):
    payload = torch.load(path, map_location=next(model.parameters()).device, weights_only=True)
    if payload["config_hash"] != config_hash:
        raise ValueError(f"checkpoint configuration mismatch: {path}")
    model.load_state_dict(payload["model_state"], strict=True)
    return payload


def train_base(cfg, data, output, config_hash):
    directory = output / "Base"
    complete = directory / "complete.json"
    model = make_model(cfg, data)
    if complete.exists():
        load_checkpoint(directory / "best.pt", model, config_hash)
        return model
    if directory.exists():
        raise FileExistsError(
            f"incomplete base output exists; preserve it and use a new output: {directory}"
        )
    directory.mkdir(parents=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["base_lr"])
    best, history, start = float("inf"), [], perf_counter()
    for step in range(cfg["base_steps"]):
        model.train()
        torch.manual_seed(cfg["seed"] + step)
        batch = data.training_batch(cfg["batch_size"], seed=cfg["seed"] + step)
        loss = model.training_loss(batch).total
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        if (step + 1) % cfg["validate_every"] == 0 or step + 1 == cfg["base_steps"]:
            score = validation_mse(model, data, cfg)
            if not math.isfinite(score):
                raise FloatingPointError("nonfinite base validation MSE")
            if score < best:
                best = score
                save_checkpoint(
                    directory / "best.pt", model, step=step + 1, config_hash=config_hash
                )
            row = {
                "step": step + 1,
                "native_loss": float(loss),
                "validation_mse": score,
                "gradient_norm": float(norm),
                "seconds": perf_counter() - start,
            }
            history.append(row)
            write_json(directory / "history.json", history)
            print(f"Base {row}", flush=True)
    save_checkpoint(directory / "last.pt", model, step=cfg["base_steps"], config_hash=config_hash)
    write_json(
        complete,
        {
            "best_validation_mse": best,
            "seconds": perf_counter() - start,
            "steps": cfg["base_steps"],
            "config_hash": config_hash,
        },
    )
    load_checkpoint(directory / "best.pt", model, config_hash)
    return model


class AuxiliaryObjectives:
    def __init__(self, cfg, data):
        self.data = data
        self.physics = KolmogorovPhysics({}, data.spec, data.normalizer)
        self.families = {
            k: build_coherence_family(
                FAMILIES[k], cfg["coherence"][k], data.spec, data.normalizer
            ).to(data.device)
            for k in FAMILIES
        }
        stride = cfg["coherence_stride"]
        self.ids = (
            torch.arange(data.n**2, device=data.device)
            .reshape(data.n, data.n)[::stride, ::stride]
            .flatten()
        )
        xy = data.coords[self.ids]
        # Periodic torus embedding makes existing kNN distances seam-aware.
        self.torus = torch.stack(
            (xy[:, 0].sin(), xy[:, 0].cos(), xy[:, 1].sin(), xy[:, 1].cos()), -1
        )
        self.xy = xy

    def terms(self, prediction, batch, names):
        result = {}
        for name in names:
            if name == "PDE":
                result[name] = self.physics.loss(prediction, batch).total
            else:
                coordinates = self.torus if name == "B" else self.xy
                result[name] = self.families[name](
                    prediction[:, self.ids],
                    batch.target_fields[:, self.ids],
                    coordinates=coordinates[None].expand(prediction.shape[0], -1, -1),
                ).scalar_loss
        return result


def calibration(cfg, data, model, auxiliary, output):
    path = output / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())["scales"]
    records = []
    parameters = tuple(model.parameters())
    for i in range(cfg["calibration_batches"]):
        torch.manual_seed(700000 + i)
        batch = data.training_batch(cfg["batch_size"], seed=700000 + i)
        prediction = reconstruct(model, batch, steps=cfg["sampling_steps"], seed=800000 + i)
        data_loss = (prediction - batch.target_fields).square().mean()
        data_loss = data_loss + cfg["native_retention"] * model.training_loss(batch).total
        norms = {"Data": gradient_norm(loss_gradients(data_loss, parameters, retain_graph=True))}
        for name, loss in auxiliary.terms(prediction, batch, ("PDE", "A", "B", "C")).items():
            norms[name] = gradient_norm(loss_gradients(loss, parameters, retain_graph=True))
        if any(not math.isfinite(v) or v <= 1e-12 for v in norms.values()):
            raise FloatingPointError(f"invalid calibration gradients: {norms}")
        records.append(norms)
    median = {name: float(np.median([r[name] for r in records])) for name in records[0]}
    scales = {
        name: min(1e6, max(1e-6, median["Data"] / median[name])) for name in ("PDE", "A", "B", "C")
    }
    write_json(
        path,
        {
            "records": records,
            "median_norms": median,
            "scales": scales,
            "policy": "fixed training-source parameter-gradient calibration",
        },
    )
    return scales


def train_child(
    cfg, data, output, config_hash, arm, weight, auxiliary, scales, *, max_updates=None
):
    name = "Data" if arm == "Data" else f"{arm}_w{weight:g}"
    directory = output / name
    model = make_model(cfg, data)
    source = output / "Base" / "best.pt"
    source_hash = file_sha256(source)
    load_checkpoint(source, model, config_hash)
    if (directory / "complete.json").exists():
        previous = json.loads((directory / "complete.json").read_text())
        if previous["source_hash"] != source_hash or previous["config_hash"] != config_hash:
            raise ValueError("completed child has different parent or configuration")
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["post_lr"])
    resume_path = directory / "resume.pt"
    if directory.exists():
        if not resume_path.exists():
            raise FileExistsError(f"incomplete legacy arm lacks optimizer state: {directory}")
        state = load_checkpoint(resume_path, model, config_hash)
        if state["source_hash"] != source_hash:
            raise ValueError("resumed child has a different parent")
        optimizer.load_state_dict(state["optimizer_state"])
        start_step, best = state["step"], state["best"]
        history, selected_step = state["history"], state["selected_step"]
        elapsed = state["elapsed"]
        print(f"resuming {name} at update {start_step}", flush=True)
    else:
        directory.mkdir()
        # Include step zero in selection; failure to improve is a reported no-op.
        best = validation_mse(model, data, cfg)
        save_checkpoint(
            directory / "best.pt", model, step=0, config_hash=config_hash, source_hash=source_hash
        )
        history, selected_step, start_step, elapsed = [], 0, 0, 0.0
    names = () if arm == "Data" else (("PDE",) if arm == "PDE" else tuple(arm))
    start = perf_counter() - elapsed
    stop_step = (
        cfg["post_steps"]
        if max_updates is None
        else min(cfg["post_steps"], start_step + max_updates)
    )
    if stop_step < start_step or (max_updates is not None and max_updates < 1):
        raise ValueError("max_updates must be positive")
    for step in range(start_step, stop_step):
        model.train()
        torch.manual_seed(cfg["seed"] + 100000 + step)
        batch = data.training_batch(cfg["batch_size"], seed=cfg["seed"] + 100000 + step)
        prediction = reconstruct(model, batch, steps=cfg["sampling_steps"], seed=900000 + step)
        fidelity = (prediction - batch.target_fields).square().mean()
        native = model.training_loss(batch).total
        retention = fidelity + cfg["native_retention"] * native
        raw = auxiliary.terms(prediction, batch, names)
        extra = sum(scales[k] * v for k, v in raw.items()) / max(1, len(names))
        loss = retention + weight * extra
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        if (step + 1) % cfg["post_validate_every"] == 0 or step + 1 == cfg["post_steps"]:
            score = validation_mse(model, data, cfg)
            if not math.isfinite(score):
                raise FloatingPointError(f"nonfinite validation MSE in {name}")
            if score < best:
                best, selected_step = score, step + 1
                save_checkpoint(
                    directory / "best.pt",
                    model,
                    step=step + 1,
                    config_hash=config_hash,
                    source_hash=source_hash,
                )
            row = {
                "step": step + 1,
                "retention": float(retention),
                "mse": float(fidelity),
                "native": float(native),
                "auxiliary": {k: float(v) for k, v in raw.items()},
                "gradient_norm": float(norm),
                "validation_mse": score,
                "seconds": perf_counter() - start,
            }
            history.append(row)
            write_json(directory / "history.json", history)
            print(
                f"{name} step={step + 1} val={score:.6g} train_mse={float(fidelity):.6g} sec={perf_counter() - start:.1f}",
                flush=True,
            )
        if (step + 1) % cfg["post_validate_every"] == 0 or step + 1 == stop_step:
            temporary = resume_path.with_suffix(".tmp")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "step": step + 1,
                    "config_hash": config_hash,
                    "source_hash": source_hash,
                    "best": best,
                    "selected_step": selected_step,
                    "history": history,
                    "elapsed": perf_counter() - start,
                },
                temporary,
            )
            temporary.replace(resume_path)
    if stop_step < cfg["post_steps"]:
        print(f"saved {name} at update {stop_step}; more updates remain", flush=True)
        return
    save_checkpoint(
        directory / "last.pt",
        model,
        step=cfg["post_steps"],
        config_hash=config_hash,
        source_hash=source_hash,
    )
    if file_sha256(source) != source_hash:
        raise RuntimeError("base checkpoint changed")
    write_json(
        directory / "complete.json",
        {
            "arm": arm,
            "weight": weight,
            "best_validation_mse": best,
            "selected_step": selected_step,
            "seconds": perf_counter() - start,
            "steps": cfg["post_steps"],
            "source_hash": source_hash,
            "config_hash": config_hash,
        },
    )


@torch.no_grad()
def evaluate(cfg, data, output, config_hash, split="validation"):
    ratio = cfg["forecast_horizon"] / float(data.times[1] - data.times[0])
    if not math.isclose(ratio, round(ratio), abs_tol=1e-8) or not 1 <= ratio <= 10:
        raise ValueError("forecast horizon must span 1--10 integer saved-frame intervals")
    solver = KolmogorovSolver(data.n, dt=0.01, device=data.device)
    auxiliary = AuxiliaryObjectives(cfg, data)
    rows = []
    descriptor_rows = []
    evaluator_hash = hashlib.sha256(
        b"".join(
            (Path(__file__).parent / name).read_bytes()
            for name in (
                "canonical_benchmark.py",
                "physical_metrics.py",
                "physics.py",
                "simulation.py",
            )
        )
    ).hexdigest()
    for directory in sorted(output.iterdir()):
        if not (directory / "complete.json").exists():
            continue
        cache = directory / f"evaluation_{split}.json"
        identity = {
            "checkpoint": file_sha256(directory / "best.pt"),
            "config": config_hash,
            "evaluator": evaluator_hash,
            "split": split,
        }
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached["identity"] == identity:
                rows.extend(cached["rows"])
                descriptor_rows.extend(cached["coherence"])
                continue
        first_row, first_descriptor = len(rows), len(descriptor_rows)
        model = make_model(cfg, data)
        checkpoint = load_checkpoint(directory / "best.pt", model, config_hash)
        model.eval()
        for draw in range(cfg["evaluation_draws"]):
            for i, batch in enumerate(
                data.evaluation_batches(split, snapshots=cfg["evaluation_snapshots"])
            ):
                pred = reconstruct(
                    model, batch, steps=cfg["sampling_steps"], seed=2027 + i + 10000 * draw
                )
                physical = (
                    data.normalizer.decode(pred)
                    .transpose(1, 2)
                    .reshape(-1, 3, data.n, data.n)
                    .double()
                )
                target = (
                    data.normalizer.decode(batch.target_fields)
                    .transpose(1, 2)
                    .reshape_as(physical)
                    .double()
                )
                measures = compare_fields(physical, target)
                measures["normalized_mse"] = (pred - batch.target_fields).square().mean((1, 2))
                # Ensemble descriptors are recorded by cohort, not presented as
                # independent per-snapshot observations for uncertainty estimates.
                if pred.shape[0] >= 3:
                    descriptor_rows.append(
                        {
                            "arm": directory.name,
                            "draw": draw,
                            "cohort": i,
                            **{
                                k: float(v)
                                for k, v in auxiliary.terms(
                                    pred, batch, ("PDE", "A", "B", "C")
                                ).items()
                            },
                        }
                    )
                for key, value in auxiliary.physics.residuals(pred, batch).items():
                    measures[f"assisted_{key}_rms"] = (
                        value.flatten(1).square().mean(1).sqrt() if value.ndim > 1 else value.abs()
                    )
                start, future = solver.forecast(physical, cfg["forecast_horizon"])
                _, reference_future = solver.forecast(target, cfg["forecast_horizon"])
                measures["projection_relative_l2"] = relative_l2(start[:, :2], physical[:, :2])
                measures["forecast_velocity_relative_l2"] = relative_l2(
                    future[:, :2], reference_future[:, :2]
                )
                measures["forecast_initial_relative_l2"] = relative_l2(start[:, :2], target[:, :2])
                measures["forecast_error_growth"] = (
                    measures["forecast_velocity_relative_l2"]
                    - measures["forecast_initial_relative_l2"]
                )
                ids, frames = batch.metadata["trajectory_ids"], batch.metadata["frames"]
                lag = round(cfg["forecast_horizon"] / float(data.times[1] - data.times[0]))
                saved = (
                    data.fields[ids, [t + lag for t in frames]]
                    .transpose(1, 2)
                    .reshape_as(physical)
                    .double()
                )
                measures["forecast_saved_truth_relative_l2"] = relative_l2(
                    future[:, :2], saved[:, :2]
                )
                measures["dns_forecast_floor"] = relative_l2(reference_future[:, :2], saved[:, :2])
                if any(not torch.isfinite(v).all() for v in measures.values()):
                    raise FloatingPointError(
                        f"nonfinite physical diagnostic or failed forecast in {directory.name}; do not omit this failure from reporting"
                    )
                for j, sample in enumerate(batch.sample_ids):
                    rows.append(
                        {
                            "arm": directory.name,
                            "trajectory": ids[j],
                            "frame": frames[j],
                            "draw": draw,
                            "sample": sample,
                            "selected_step": checkpoint["step"],
                            **{k: float(v[j]) for k, v in measures.items()},
                        }
                    )
        print(f"evaluated {directory.name} on {split}", flush=True)
        write_json(
            cache,
            {
                "identity": identity,
                "rows": rows[first_row:],
                "coherence": descriptor_rows[first_descriptor:],
            },
        )
    write_json(output / f"metrics_{split}.json", rows)
    write_json(output / f"coherence_{split}.json", descriptor_rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("base", "post", "evaluate", "all"), default="all")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--weights", type=float, nargs="+",
                        help="Freeze a validation-selected auxiliary weight for a new replication")
    parser.add_argument(
        "--execute-arm",
        choices=ARMS,
        help="Execute one configured arm without changing experiment identity",
    )
    parser.add_argument("--execute-weight", type=float)
    parser.add_argument(
        "--max-updates",
        type=int,
        help="Bound child execution and retain exact optimizer state for resumption",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.arms is not None:
        cfg["arms"] = args.arms
    if args.weights is not None:
        if any(not math.isfinite(w) or w <= 0 for w in args.weights):
            raise ValueError("auxiliary weights must be positive and finite")
        cfg["auxiliary_weights"] = args.weights
    if cfg["sampling_steps"] < 2 or cfg["batch_size"] < 3:
        raise ValueError("use >=2 DDIM steps and >=3 distinct trajectories per batch")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = PilotData(PROJECT / cfg["dataset"], device=cfg["device"], sensors=cfg["sensors"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    resolved = output / "resolved_config.json"
    if resolved.exists():
        previous = json.loads(resolved.read_text())
        if previous["config_hash"] != config_hash:
            raise ValueError("output already belongs to a different configuration")
        if (
            previous["dataset_sha256"] != file_sha256(data.path)
            or previous["normalization"] != data.normalizer.digest()
        ):
            raise ValueError("dataset or normalization changed since experiment initialization")
    if not resolved.exists():
        write_json(
            resolved,
            {
                "config": cfg,
                "config_hash": config_hash,
                "dataset_sha256": file_sha256(data.path),
                "normalization": data.normalizer.digest(),
                "torch": torch.__version__,
                "splits": data.splits,
                "purpose": "pilot; not confirmatory equivalence evidence",
            },
        )
    provenance = {
        str(path.relative_to(PROJECT)): file_sha256(path)
        for folder in (PROJECT / "src", Path(__file__).parent)
        for path in sorted(folder.rglob("*.py"))
    }
    write_json(output / f"source_hashes_{args.stage}.json", provenance)
    if args.execute_arm is not None and args.execute_arm not in cfg.get("arms", ARMS):
        raise ValueError("requested execution arm is not part of this configuration")
    if args.execute_weight is not None and args.execute_weight not in [
        0.0,
        *cfg["auxiliary_weights"],
    ]:
        raise ValueError("requested execution weight is not part of this configuration")
    if args.stage in ("base", "all"):
        train_base(cfg, data, output, config_hash)
    if args.stage in ("post", "all"):
        model = make_model(cfg, data)
        load_checkpoint(output / "Base" / "best.pt", model, config_hash)
        model.eval()
        auxiliary = AuxiliaryObjectives(cfg, data)
        scales = calibration(cfg, data, model, auxiliary, output)
        for arm in cfg.get("arms", ARMS):
            if args.execute_arm is not None and arm != args.execute_arm:
                continue
            if arm not in ARMS:
                raise ValueError(f"unknown arm {arm}")
            for weight in [0.0] if arm == "Data" else cfg["auxiliary_weights"]:
                if args.execute_weight is not None and weight != args.execute_weight:
                    continue
                train_child(
                    cfg,
                    data,
                    output,
                    config_hash,
                    arm,
                    weight,
                    auxiliary,
                    scales,
                    max_updates=args.max_updates,
                )
    if args.stage in ("evaluate", "all"):
        evaluate(cfg, data, output, config_hash, split=args.split)


if __name__ == "__main__":
    main()
