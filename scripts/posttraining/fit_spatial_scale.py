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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phycoflow_reconstruction.cli import _load_case_config
from phycoflow_reconstruction.coherence import build_enabled_families
from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.config.spatial import spatial_options
from phycoflow_reconstruction.data.topology_subset import apply_training_subset
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.training.coherence_sampling import (
    _fit_source_calibrations,
    _fit_training_references,
)
from phycoflow_reconstruction.training.multitask import EndpointBoundary
from phycoflow_reconstruction.training.post_training import (
    _coherence_objective,
    _needs_full_grid,
    prepare_trainable_child,
    strict_post_training_algorithms,
)
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.rollout import configure_rollout_execution
from phycoflow_reconstruction.training.run_store import file_sha256
from phycoflow_reconstruction.training.scalable_prefit import prepare_scalable_artifacts
from phycoflow_reconstruction.training.scalable_runtime import build_scalable_runtime
from phycoflow_reconstruction.training.source import load_source_model, source_hashes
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
    """Differentiate the original and unscaled spatial terms on the same endpoints."""
    seed = config["runtime"]["seed"] + 1_000_003 + runtime.step
    boundary = EndpointBoundary()
    losses, endpoints = {}, {}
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
        endpoint_context=endpoints,
        scalable_runtime=runtime,
        endpoint_boundary=boundary,
        scalable_probe=False,
    )
    scale = losses["multiscale_spectrum"]
    spatial = result.component_results["multiscale_spectrum.spatial_scale"].scalar_loss
    params = [p for p in model.parameters() if p.requires_grad]
    a, b = boundary.rows([scale, spatial], params, chunk_size=1)
    runtime.finish_step(True)
    # Basis modes live on the fixed Scale queries, including for native-grid models.
    score = runtime.spatial_scale
    target = endpoints["target"] if score.grid_shape is None else batch.target_fields
    power = score.target_power(target)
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
    return build_scalable_runtime(
        artifacts,
        families,
        config,
        expected_provenance=provenance,
        # One calibration pass has no training epochs or online gradient probes.
        steps_per_epoch=batch_count,
        seed=config["runtime"]["seed"] + 800_048,
        scoring_mode="conditional" if model.capabilities.generative else "deterministic",
        device=device,
    )


def fit_config(profile, source, seed, overrides, *, case_dir=None):
    """Resolve a scalable SSS template against a native TRAIN parent."""
    case = load_config(profile, overrides).get("case")
    if not case:
        case = load_config(source / "resolved_config.yaml")["case"]
    config = _load_case_config(
        profile,
        case_dir or ROOT / "cases" / case,
        case,
        [
            *overrides,
            "stage=post_training",
            "inherit_base_config=true",
            f"source_run={json.dumps(str(source.resolve()))}",
            f"runtime.seed={seed}",
        ],
        validate_stage=False,
    )
    if config["dataset"].get("split", "train") != "train":
        raise ValueError("Spatial Scale calibration requires the TRAIN split")
    coherence = config.get("coherence", {})
    settings = coherence.get("scalable_anchored_coherence", {})
    if not settings.get("enabled"):
        raise ValueError("Spatial Scale calibration requires a scalable SSS profile")
    if settings.get("common_core") or settings.get("save_source_panel"):
        raise ValueError("Spatial Scale reference reuse cannot supply SOURCE panel tensors")
    # Older profiles used the coherence cap for SOURCE calibration.
    calibration = coherence.setdefault(
        "source_calibration", {"batch_size": coherence["compute_budget"]["batch_size"]}
    )
    # An explicit refit may start from a previously fitted YAML with a different
    # selection. Its reference belongs to that previous fit.
    calibration.pop("prefit_artifact", None)
    settings.update(
        scale_objective="spatial", reference_seed=seed, spatial_s=1.0, spatial_r=1.0, spatial_c=1.0
    )
    settings.setdefault("spatial_weight", 0.1)
    # The fitted YAML already contains the parent model, sensors and dataset.
    config["inherit_base_config"] = False
    validate_config(config)
    # Make default field and band choices visible in the fitted YAML.
    settings.update(spatial_options(config))
    return config


def main(argv=None, *, configure=fit_config, default_samples=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Scalable SSS profile")
    parser.add_argument("--source", type=Path, required=True, help="Completed native parent run")
    parser.add_argument("--out", type=Path, required=True, help="New calibration directory")
    parser.add_argument(
        "--case-dir", type=Path, help="Base for relative paths (default: cases/<case>)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--samples",
        type=int,
        default=default_samples,
        help=f"TRAIN snapshots without replacement (default: {default_samples or '10%% of TRAIN'})",
    )
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    config = configure(args.config, args.source, args.seed, args.override, case_dir=args.case_dir)
    settings = config["coherence"]["scalable_anchored_coherence"]
    seed_everything(
        args.seed,
        config["runtime"].get("deterministic", True),
        strict_algorithms=strict_post_training_algorithms(config),
    )
    device = torch.device(config["runtime"].get("device", "cpu"))
    hashes = source_hashes(config)
    model, dataset, source = load_source_model(config, device)
    with closing(dataset):
        if "training_subset" in config["optimization"]:
            apply_training_subset(dataset, config["optimization"]["training_subset"])
        samples = math.ceil(len(dataset) / 10) if args.samples is None else args.samples
        if not 1 <= samples <= len(dataset):
            parser.error("--samples must be positive and no larger than the TRAIN split")
        configure_rollout_execution(model, config["optimization"].get("rollout_execution", {}))
        child, _ = prepare_trainable_child(model, config, device)
        model.eval()
        if config["model"]["name"] == "latent_fm":
            child_limit = model.native_velocity_limit
            model.native_velocity_limit = source.get("native_velocity_limit")

        args.out.mkdir(parents=True, exist_ok=False)
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed))
        budget = config["coherence"]["compute_budget"]
        indices = [chunk.tolist() for chunk in order[:samples].split(budget["batch_size"])]
        runtime = prepare_runtime(
            model, dataset, config, device, hashes["checkpoint"], args.out, batch_count=len(indices)
        )
        if config["model"]["name"] == "latent_fm":
            model.native_velocity_limit = child_limit
        post_training_mode(child, config)
        batches = build_training_batch_source(
            dataset,
            indices,
            config,
            query_points=None if _needs_full_grid(model, config) else budget["point_count"],
            device=device,
            start_step=0,
        )
        # Preserve the requested weight in the reference identity. Only the
        # gradient pass needs a zero weight to expose the original Scale row.
        gradient_config = deep_merge(
            config, {"coherence": {"scalable_anchored_coherence": {"spatial_weight": 0.0}}}
        )
        with closing(batches):
            records = [gradient_record(child, gradient_config, runtime, batch) for batch in batches]

    if source_hashes(config) != hashes:
        raise ValueError("SOURCE changed during calibration")
    fit = fit_coefficients(records, settings["spatial_weight"])
    settings.update(fit)
    validate_config(config)
    report = {
        "case": config["case"],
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
