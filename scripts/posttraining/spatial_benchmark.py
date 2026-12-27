"""Short, paired combustion training experiment to isolate SSS spatial quadrature."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from phycoflow_reconstruction.coherence.increment_scale import (
    rectangular_increment_geometry,
    sampled_increment_scale,
)
from phycoflow_reconstruction.coherence.query_sampling import SharedQuerySampler
from phycoflow_reconstruction.coherence.spatial_support import SpatialDesign, reconstruct_cells
from phycoflow_reconstruction.training.gradient_balance import _assign_flat_gradient
from phycoflow_reconstruction.training.gradients import stable_clip_grad_norm_
from phycoflow_reconstruction.training.multitask import EndpointBoundary, OuterAggregator
from phycoflow_reconstruction.training.run_store import (
    checkpoint_model_state,
    load_model_state_strict,
)
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.update_budget import random_epoch_batch_sizes
from scripts.posttraining.spatial_models import SpatialModel
from scripts.posttraining.spatial_observers import SpatialObservers

TERMS = ("State", "Scale", "Shape")
FIELDS = ("CH4", "CO", "T", "U_1", "p")
RATES = {"DeepONet": 2e-6, "GeoFNO": 1e-6, "FFM": 5e-6}
EPOCH = {
    "sampling": "random_epoch_subset",
    "batch_size": 67,
    "train_fraction": 0.1,
    "steps_per_epoch": 12,
}
AGGREGATE = OuterAggregator({"method": "torchjd_config"})
CLOCK = time.perf_counter


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sync():
    torch.cuda.synchronize()
    return CLOCK()


def queries(seed):
    return SharedQuerySampler(FIELDS, seed=seed, epsilon=1).draw()


def setup(model, device, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    b = saved["binding"]
    observers = SpatialObservers(device)
    x = model.coordinates.cpu().double()
    mass = model.mass.cpu().double()
    geometry = rectangular_increment_geometry(x, b["displacements"], origin_masses=mass)
    if (
        _digest([b, saved["scales"]]) != saved["sha256"]
        or tuple(b["fields"]) != FIELDS
        or tuple(model.dataset.field_names) != FIELDS
        or model.dataset.normalizer.digest() != b["normalizer"]
        or observers.identity["normalizer_sha256"] != b["normalizer"]
        or [len(s.origin_indices) for s in geometry.stencils] != b["valid_origins"]
        or _digest([x, model.dataset.physical_weights, [vars(s) for s in geometry.stencils]])
        != b["support"]
    ):
        raise ValueError("native calibration and runtime geometry or normalization differ")
    design = SpatialDesign.rectangular(x, mass, geometry)
    return observers, design, saved["scales"].to(device, torch.float32), saved["sha256"]


def losses(observers, support, scales, batch, members, reference):
    state = observers.state(
        members.index_select(-2, support.state_ids),
        reference.index_select(-2, support.state_ids),
        support.state_mass,
    )
    scale = sampled_increment_scale(
        members,
        reference,
        batch,
        support.edges,
        scales,
        mode="paired" if len(members) == 1 else "conditional",
    )["score"].mean()
    shape = observers.shape(support.raster(members), support.raster(reference), batch)
    return [state, scale, shape]


def micro(model, ids, support, seed, batch, observers, scales, params, timing):
    t = CLOCK()
    y = model.reference(ids, support.sites)
    timing["reference_s"] += CLOCK() - t
    t = CLOCK()
    prediction = model.predict(ids, support.sites, seed)
    timing["forward_s"] += sync() - t
    boundary = EndpointBoundary()
    leaf = boundary.leaf(prediction)
    t = CLOCK()
    terms = losses(observers, support, scales, batch, leaf, y)
    timing["observers_s"] += sync() - t
    t = CLOCK()
    rows = boundary.rows(terms, params, chunk_size=1)
    timing["reverse_s"] += sync() - t
    return rows, torch.stack([v.detach() for v in terms])


def train_epoch(epoch, model, optimizer, design, full, observers, scales, args):
    start = sync()
    if args.support == "full":
        support = full
    else:
        plan = design.draw(epoch)
        if args.support == "reuse":
            plan = reconstruct_cells(plan, model.coordinates)
        support = plan.to("cuda")
    sizes = random_epoch_batch_sizes({"optimization": EPOCH}, len(model.dataset))
    generator = np.random.default_rng(64210 + epoch)
    samples = generator.choice(len(model.dataset), sum(sizes), replace=False)
    params = [p for p in model.model.parameters() if p.requires_grad]
    timing = Counter()
    records = []
    offset = 0
    for i, size in enumerate(sizes):
        ids = samples[offset : offset + size]
        offset += size
        optimizer.zero_grad(set_to_none=True)
        values = torch.zeros(3, device="cuda", dtype=torch.float64)
        rows = None
        for group, frames in enumerate(np.array_split(ids, 8)):
            seed = 1000000 * epoch + 10000 * i + group * 100
            batch = queries(seed)
            for a in range(0, len(frames), args.micro):
                chunk = frames[a : a + args.micro].tolist()
                matrix, terms = micro(
                    model, chunk, support, seed + 10 + a, batch, observers, scales, params, timing
                )
                if rows is None:
                    rows = torch.zeros_like(matrix)
                rows.add_(matrix, alpha=len(chunk) / size)
                values.add_(terms.double(), alpha=len(chunk) / size)
                del matrix
        t = CLOCK()
        direction, diagnostics = AGGREGATE(rows.double())
        if diagnostics["direction_norm"] <= 0 or not torch.isfinite(values).all():
            raise FloatingPointError("invalid component or zero ConFIG update")
        _assign_flat_gradient(params, direction)
        stable_clip_grad_norm_(params, 1.0)
        optimizer.step()
        timing["optimizer_s"] += sync() - t
        records.append({"frames": ids.tolist(), "loss": values.tolist(), "gradient": diagnostics})
        del direction, rows
    per_epoch = np.average([record["loss"] for record in records], weights=sizes, axis=0)
    state_sites = support.sites[support.state_ids].cpu().tolist()
    return {
        "epoch": epoch,
        "visits": offset,
        "passes": offset / len(model.dataset),
        "loss": per_epoch.tolist(),
        "training_s": sync() - start,
        "parts": dict(timing),
        "sites": support.sites.cpu().tolist(),
        "state_sites": state_sites,
        "edges": sum(len(s.origin_indices) for s in support.edges.stencils),
        "updates": records,
        "peak_reserved": torch.cuda.max_memory_reserved(),
    }


def plot(out, history):
    import matplotlib.pyplot as plt

    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.7), layout="constrained")
    fig.suptitle(out.name + "   /   TRAIN sampled components and ConFIG direction")
    for j, term in enumerate(TERMS):
        axes[0, j].plot(epochs, [r["loss"][j] for r in history], ".-", color="#006c72")
        axes[0, j].set_title(term)
        alignment = []
        for r in history:
            ds = [u["gradient"] for u in r["updates"]]
            alignment.append(
                np.mean(
                    [
                        d["directional_products"][j]
                        / max(1e-30, d["direction_norm"] * d["gradient_norms"][j])
                        for d in ds
                    ]
                )
            )
        axes[1, j].plot(epochs, alignment, ".-", color="#b55721")
        axes[1, j].set_xlabel("Epoch")
        for ax in axes[:, j]:
            ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Component score")
    axes[1, 0].set_ylabel("Mean direction cosine")
    for ext in ("png", "pdf"):
        fig.savefig(out / "logs" / f"loss.{ext}", dpi=140)
    plt.close(fig)


@torch.no_grad()
def assess(model, root, observers, design, scales, args, label, *, audit=False):
    """One matched fixed native panel, plus same-map point resampling on SOURCE."""
    device = torch.device(args.validation_device or model.device)
    if device != model.device:
        observers = SpatialObservers(device)
        scales = scales.to(device)
    clock = sync if device.type == "cuda" else CLOCK
    start = clock()
    root.mkdir(parents=True, exist_ok=False)
    val = SpatialModel(args.model, device, split="validation", ffm_query_slots=65536)
    load_model_state_strict(val.model, checkpoint_model_state(model.model))
    val.model.eval()
    if (
        len(val.dataset) != 1000
        or not torch.equal(val.coordinates.cpu(), model.coordinates.cpu())
        or val.dataset.normalizer.digest() != model.dataset.normalizer.digest()
    ):
        raise ValueError("unmatched validation support")
    full = design.full().to(device)
    plans = [full] + (
        [design.draw(k, seed=700003).to(device) for k in range(1, 5)] if audit else []
    )
    rows = []
    for i in range(0, 100, args.micro):
        ids = list(range(i, min(100, i + args.micro)))
        batch = queries(80000000 + i)
        reference = val.reference(ids, full.sites)
        pred = val.predict(ids, full.sites, 90000000 + i)
        torch.save(
            {"predictions": pred.cpu(), "reference": reference.cpu(), "ids": ids},
            root / f"panel_{i:03d}.pt",
        )
        mse = ((pred - reference).square() * full.state_mass[:, None]).sum(-2).mean(0)
        scores = []
        for plan in plans:
            terms = losses(
                observers,
                plan,
                scales,
                batch,
                pred.index_select(-2, plan.sites),
                reference.index_select(-2, plan.sites),
            )
            scores.append([float(v) for v in terms])
        rows.append({"frames": ids, "mse": mse.cpu().tolist(), "scores": scores})
    means = np.average(
        [r["scores"] for r in rows], axis=0, weights=[len(r["frames"]) for r in rows]
    )
    rmse = np.sqrt(np.mean([m for r in rows for m in r["mse"]], axis=0))
    write(
        root / "assessment.json",
        {
            "label": label,
            "split": "VALIDATION",
            "coverage": 0.1,
            "score": means[0].tolist(),
            "redraw": means[1:].tolist(),
            "rmse": (rmse * val.dataset.normalizer.scale.cpu().numpy()).tolist(),
            "rows": rows,
            "seconds": clock() - start,
            "device": str(device),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=RATES)
    parser.add_argument("support", choices=["full", "redraw", "reuse"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--micro", type=int, default=9)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-after", type=int)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--validation-device", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if not 1 <= args.micro <= 9 or not 1 <= args.epochs <= 16:
        parser.error("invalid exposure or horizon")
    torch.manual_seed(9035)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    model = SpatialModel(args.model, device, ffm_checkpointing=False, ffm_query_slots=65536)
    model.model.eval()
    if len(model.dataset) != 8000:
        raise ValueError("expected canonical TRAIN")
    observers, design, scales, sha = setup(model, device, args.calibration)
    full = design.full().to(device)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=RATES[args.model], weight_decay=1e-6)
    out = args.out
    spec = {
        "model": args.model,
        "identity": model.identity,
        "observers": observers.identity,
        "increment_sha256": sha,
        "support": args.support,
        "epochs": args.epochs,
        "micro": args.micro,
        "epoch_definition": EPOCH,
        "learning_rate": RATES[args.model],
        "fields": FIELDS,
        "loss_order": TERMS,
        "reduction": "condition weighted ordered FP64 means",
        "loss_units": "dimensionless, normalized model fields",
        "optimizer": "AdamW, clip 1",
        "gradient": "three FP32 parameter rows, FP64 ConFIG once per batch, no PI",
        "torch": str(torch.__version__),
        "recording": [
            ["epoch", "int", "reporting epoch"],
            ["visits", "int", "TRAIN conditions"],
            ["passes", "float", "dataset passes"],
            ["loss", "float[3]", "dimensionless"],
            ["training_s", "float", "wall seconds excluding plots, saves and assessment"],
            ["parts", "mapping", "timed components in seconds"],
            ["sites", "int[]", "unique native query indices"],
            ["state_sites", "int[]", "native IDs in quadrature order"],
            ["edges", "int", "all directed origin rows"],
            ["updates", "list", "ordered frame IDs, component means and gradient diagnostics"],
            ["peak_reserved", "int", "CUDA bytes"],
        ],
    }
    history = []
    if args.resume:
        if json.loads((out / "config.json").read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("resume definition mismatch")
        state = torch.load(out / "last.pt", weights_only=False, map_location="cpu")
        load_model_state_strict(model.model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    else:
        (out / "logs").mkdir(parents=True, exist_ok=False)
        write(out / "config.json", spec)
    if args.qualify:
        params = [p for p in model.model.parameters() if p.requires_grad]
        timing = Counter()
        for mode, plan in [("full", full), ("redraw", design.draw(1).to(device))]:
            torch.cuda.reset_peak_memory_stats()
            matrix, terms = micro(
                model,
                list(range(args.micro)),
                plan,
                23,
                queries(24),
                observers,
                scales,
                params,
                timing,
            )
            direction, diag = AGGREGATE(matrix.double())
            print(
                mode,
                terms.tolist(),
                diag["direction_norm"],
                torch.cuda.max_memory_reserved(),
                dict(timing),
                flush=True,
            )
            del matrix, direction
            timing.clear()
        return
    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        record = train_epoch(epoch, model, optimizer, design, full, observers, scales, args)
        history.append(record)
        torch.save(
            {
                "model": checkpoint_model_state(model.model),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
            out / "last.tmp",
        )
        os.replace(out / "last.tmp", out / "last.pt")
        write(out / "logs/history.json", history)
        end = epoch == args.epochs or epoch == args.pause_after
        if epoch == 1 or epoch % 10 == 0 or end:
            plot(out, history)
        print(epoch, record["loss"], record["training_s"], record["peak_reserved"], flush=True)
        if epoch == args.pause_after:
            return
    assess(model, out / "validation", observers, design, scales, args, out.name)
    if args.support == "full":
        source = SpatialModel(args.model, device, ffm_checkpointing=False, ffm_query_slots=65536)
        assess(
            source,
            out.parent / (args.model + "_source"),
            observers,
            design,
            scales,
            args,
            "SOURCE",
            audit=True,
        )
    write(out / "done.json", {"epochs": len(history), "visits": sum(r["visits"] for r in history)})


if __name__ == "__main__":
    main()
