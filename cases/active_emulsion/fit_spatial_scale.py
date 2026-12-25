"""Calibrate Spatial Scale from a parent checkpoint and TRAIN snapshots, without updates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import closing
from pathlib import Path

import torch
import yaml

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1] / "src"))

from phycoflow_reconstruction.cli import _load_case_config
from phycoflow_reconstruction.coherence import build_enabled_families
from phycoflow_reconstruction.coherence.spatial_scale import SIDE, SpatialScale
from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.training.coherence_sampling import (
    _fit_source_calibrations,
    _fit_training_references,
)
from phycoflow_reconstruction.training.multitask import EndpointBoundary
from phycoflow_reconstruction.training.post_training import (
    _coherence_objective,
    strict_post_training_algorithms,
)
from phycoflow_reconstruction.training.rollout import configure_rollout_execution
from phycoflow_reconstruction.training.run_store import file_sha256
from phycoflow_reconstruction.training.scalable_prefit import prepare_scalable_artifacts
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
from phycoflow_reconstruction.training.source import (
    load_source_model,
    set_trainable_scope,
    source_hashes,
)
from phycoflow_reconstruction.utils.reproducibility import seed_everything


def fit_coefficients(records, weight):
    """Match Scale gradient RMS, retaining the measured cross term.

    Target power RMS s weights each snapshot equally. The optimizer sees one
    gradient per batch, including the short final batch. Differentiating at
    s=1 and dividing the spatial gradient by s here saves a second data pass.
    """
    count = sum(len(row["sample_ids"]) for row in records)
    if not count:
        raise ValueError("Spatial Scale requires nonempty TRAIN batches")
    s = math.sqrt(sum(row["power_squared_sum"] for row in records) / count)
    if not math.isfinite(s) or s <= 0:
        raise ValueError("Invalid TRAIN power RMS")

    def mean(key):
        return sum(row[key] for row in records) / len(records)

    a, b, ab = mean("scale2"), mean("spatial2") / s**2, mean("cross") / s
    if not all(map(math.isfinite, (a, b, ab))) or min(a, b) <= 1e-18:
        raise ValueError("Disconnected or nonfinite Scale gradients")
    r = math.sqrt(a / b)
    combined = a + 2 * weight * r * ab + (weight * r) ** 2 * b
    if not math.isfinite(combined) or combined <= 0:
        raise ValueError("Invalid combined Scale gradient")
    return {
        "spatial_s": s,
        "spatial_r": r,
        "spatial_c": math.sqrt(a / combined),
        "spatial_weight": weight,
    }


def gradient_record(model, config, runtime, batch):
    """Differentiate the original and unscaled spatial terms on the same two draws."""
    seed = config["runtime"]["seed"] + 1_000_003 + runtime.step
    boundary = EndpointBoundary()
    losses = {}
    runtime.begin_step(runtime.step)
    result, _ = _coherence_objective(
        model,
        batch,
        runtime.families,
        None,
        config,
        step=runtime.step,
        generator=torch.Generator(device=batch.query_coords.device).manual_seed(seed),
        family_losses=losses,
        scalable_runtime=runtime,
        endpoint_boundary=boundary,
        scalable_probe=False,
    )
    scale = losses["multiscale_spectrum"]
    spatial = result.component_results["multiscale_spectrum.spatial_scale"].scalar_loss
    params = [p for p in model.parameters() if p.requires_grad]
    a, b = boundary.rows([scale, spatial], params, chunk_size=1)
    runtime.finish_step(True)
    phi = batch.target_fields[..., 0].reshape(-1, SIDE, SIDE)
    power = runtime.spatial_scale.power(phi)
    return {
        "sample_ids": list(batch.sample_ids),
        "seed": seed,
        "power_squared_sum": float(power.double().square().sum()),
        "scale2": float(a @ a),
        "spatial2": float(b @ b),
        "cross": float(a @ b),
    }


def prepare_runtime(model, dataset, config, device, checkpoint_hash, out, *, batch_count):
    """Fit the same TRAIN reference and SOURCE descriptor units as post-training."""
    families = build_enabled_families(config["coherence"], dataset.data_spec, dataset.normalizer)
    for family in families.values():
        family.to(device)
    _fit_training_references(
        families,
        dataset,
        config,
        device=device,
        structured_grid_required=model.capabilities.structured_grid_required,
    )
    _fit_source_calibrations(
        families,
        model,
        dataset,
        config,
        device=device,
        source_checkpoint_sha256=checkpoint_hash,
    )
    artifact = out.resolve() / "scalable_coherence.pt"
    artifacts, provenance, _ = prepare_scalable_artifacts(
        model,
        dataset,
        families,
        config,
        device=device,
        source_sha256=checkpoint_hash,
        artifact_path=artifact,
    )
    # The reference fit is independent of the spatial gradient coefficients.
    # Reuse it through the trainer's normal provenance and checksum checks.
    torch.save(artifacts, artifact)
    config["coherence"]["source_calibration"]["prefit_artifact"] = {
        "path": str(artifact),
        "sha256": file_sha256(artifact),
    }
    return ScalableRuntime(
        artifacts,
        families,
        expected_provenance=provenance,
        # One calibration pass has no training epochs or online gradient probes.
        steps_per_epoch=batch_count,
        seed=config["runtime"]["seed"] + 800_048,
        scale_objective="spatial",
        spatial_scale=SpatialScale(1.0).to(device),
    )


def fit_config(profile, source, seed, overrides):
    # Unit coefficients and zero weight expose both gradient rows before calibration.
    prefix = "coherence.scalable_anchored_coherence"
    config = _load_case_config(
        profile,
        CASE_DIR,
        "active_emulsion",
        [
            *overrides,
            "stage=post_training",
            "inherit_base_config=true",
            f"source_run={json.dumps(str(source.resolve()))}",
            f"runtime.seed={seed}",
            f"{prefix}.reference_seed={seed}",
            f"{prefix}.spatial_s=1",
            f"{prefix}.spatial_r=1",
            f"{prefix}.spatial_c=1",
        ],
    )
    if config["dataset"].get("split") != "train":
        raise ValueError("Spatial Scale calibration requires the TRAIN split")
    if config["model"]["name"] != load_config(profile)["model"]["name"]:
        raise ValueError("Parent model does not match the Spatial Scale profile")
    # The output YAML already contains the resolved parent model, sensors
    # and dataset. Re-inheriting would mislabel a parent EMA policy as a child override.
    config["inherit_base_config"] = False
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="AE-256 spatial profile")
    parser.add_argument("--source", type=Path, required=True, help="Completed parent run")
    parser.add_argument("--out", type=Path, required=True, help="New calibration directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--samples", type=int, default=91, help="TRAIN snapshots without replacement"
    )
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    config = fit_config(args.config, args.source, args.seed, args.override)
    settings = config["coherence"]["scalable_anchored_coherence"]
    weight, settings["spatial_weight"] = settings["spatial_weight"], 0.0
    seed_everything(
        args.seed,
        config["runtime"].get("deterministic", True),
        strict_algorithms=strict_post_training_algorithms(config),
    )
    device = torch.device(config["runtime"]["device"])
    hashes = source_hashes(config)
    model, dataset, source = load_source_model(config, device)
    with closing(dataset):
        if not 1 <= args.samples <= len(dataset):
            parser.error("--samples must be positive and no larger than the TRAIN split")
        model.eval()
        set_trainable_scope(model, config["trainable"])
        configure_rollout_execution(model, config["optimization"].get("rollout_execution", {}))
        if config["model"]["name"] == "latent_fm":
            model.native_velocity_limit = source.get("native_velocity_limit")

        args.out.mkdir(parents=True, exist_ok=False)
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed))
        size = config["coherence"]["compute_budget"]["batch_size"]
        indices = [chunk.tolist() for chunk in order[: args.samples].split(size)]
        runtime = prepare_runtime(
            model, dataset, config, device, hashes["checkpoint"], args.out, batch_count=len(indices)
        )
        batches = build_training_batch_source(
            dataset,
            indices,
            config,
            query_points=None,
            device=device,
            start_step=0,
        )
        with closing(batches):
            records = [gradient_record(model, config, runtime, batch) for batch in batches]

    if source_hashes(config) != hashes:
        raise ValueError("SOURCE changed during calibration")
    fit = fit_coefficients(records, weight)
    settings.update(fit)
    validate_config(config)
    report = {
        "split": "train",
        "seed": args.seed,
        "source_sha256": hashes,
        "fit": fit,
        "batches": records,
    }
    (args.out / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    path = args.out / "posttrain.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Calibrated {len(records)} TRAIN batches. Post-training config saved to {path}")


if __name__ == "__main__":
    main()
