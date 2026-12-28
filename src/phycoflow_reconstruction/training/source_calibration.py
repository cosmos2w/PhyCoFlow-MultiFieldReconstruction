"""Settings and artifact identities for fixed TRAIN/SOURCE calibration."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from ..config.spatial_support import prefit_point_count
from ..data.training_batches import _sample_ids
from .fidelity_budget import _budget_from_state
from .run_store import file_sha256
from .scalable_fitting import _digest


def calibration_config(config):
    """Resolve the calibration microbatch without changing the live trainer config."""
    coherence = config["coherence"]
    settings = coherence.get("source_calibration")
    if settings is None:
        return config
    compute = {**coherence["compute_budget"], "batch_size": settings.get("batch_size", 1)}
    return {
        **config,
        "coherence": {**coherence, "compute_budget": compute},
        "optimization": {**config["optimization"], "model_mode": "eval"},
    }


def source_model_contract(config):
    model = dict(config["model"])
    # A frozen snapshot can locate the same LatentFM codec under a different path.
    if model.get("stage1_checkpoint"):
        model["stage1_checkpoint"] = file_sha256(Path(model["stage1_checkpoint"]))
        model.pop("stage1_checkpoint_sha256", None)
    return {
        "model": model,
        "weight_view": config.get("source", {}).get("weight_view", "live"),
    }


def read_calibration_artifact(declaration):
    path = Path(declaration["path"])
    if file_sha256(path) != declaration["sha256"]:
        raise ValueError(f"SOURCE calibration artifact hash mismatch: {path}")
    return path


def archived_config(path):
    return yaml.safe_load((path.parent.parent / "resolved_config.yaml").read_text())


def train_split_record(dataset):
    record = asdict(dataset.selection)
    return {key: list(value) if isinstance(value, tuple) else value for key, value in record.items()}


def fidelity_components(config, binding, *, members, train_split):
    """Bind the two measurements separately from the resulting budget."""
    settings = config["optimization"]["multitask"].get("fidelity_budget", {})
    compute = dict(binding["compute_budget"])
    # Include the resolved seed when observations did not declare their own.
    sensor_seed = config["observations"].get("seed", config["runtime"].get("seed", 42))
    common = {
        key: binding[key] for key in (
            "source_checkpoint_sha256", "weight_view", "materialized_view_sha256",
            "dataset_fingerprint", "normalizer_sha256", "field_order",
            "rollout", "observation_consistency",
        )
    }
    common.update(
        version=1,
        compute_budget=compute,
        observations={**binding["observations"], "seed": sensor_seed},
        observation_field_order=list(config["observations"]["fields"]),
        source_model=source_model_contract(config),
        model_mode=config["optimization"].get("model_mode", "eval"),
        dataset={
            key: value for key, value in config["dataset"].items()
            if key not in {"path", "normalization_stats_path"}
        },
        subset=config["optimization"].get("training_subset"),
        train_split=train_split,
        members=members,
        seed=settings.get("calibration_seed", 700103),
        velocity_limits={key: binding.get(key) for key in (
            "source_native_velocity_limit", "source_rollout_velocity_limit",
        )},
    )
    measure = common["dataset"].get("physical_measure")
    if isinstance(measure, dict) and "geometry_path" in measure:
        # The physical domain digest in compute binds content independently of location.
        common["dataset"]["physical_measure"] = {k: v for k, v in measure.items() if k != "geometry_path"}
    # Native C0 observes spatial_fraction, independently of selected field risk.
    # Preserve the historical C0 encoding when the formerly shared counts agree.
    coherence_compute = compute
    if "prefit" in config["coherence"]:
        coherence_compute = {**compute, "point_count": prefit_point_count(config)}
    return {
        "risk": _digest({
            **common,
            "reference_law": settings.get("reference_law"),
            "rotating_complement": settings.get("rotating_complement"),
        }),
        "c0": _digest({
            **common,
            "compute_budget": coherence_compute,
            "core_artifact_sha256": binding["core_artifact_sha256"],
            "core_family_config": binding["core_family_config"],
            "family_scales": binding["family_scales"],
            "frozen_families": {
                name: item["sha256"] for name, item in config["coherence"].get("frozen_family_artifacts", {}).items()
            },
        }),
    }


def load_fidelity_components(declaration, expected, dataset):
    """Recover only the measurements whose calibration protocols still match."""
    path = read_calibration_artifact(declaration)
    report = json.loads(path.read_text())
    risk = report.get("risk_reference_panel")
    coherence = report.get("coherence_reference_panel")
    archived = report.get("component_bindings")
    if archived is None:
        # Legacy scalable calibration recorded the original training cap as
        # its calibration cap. Require the ordinary, separately sampled TRAIN
        # panels, since other historical routes used a different estimator.
        if (
            not risk or not coherence
            or coherence.get("support") != "coherence_scoring_support"
            or "binding" not in report
            or "member_mse_calibration_reuse" in report
        ):
            return {}
        split_path = path.with_name("split_manifest.json")
        if not split_path.is_file():
            return {}
        parent = archived_config(path)
        split = json.loads(split_path.read_text())
        archived = fidelity_components(
            parent, report["binding"], members=risk["members"], train_split=split,
        )
    reusable = {}
    count = max(1, math.ceil(0.1 * len(dataset)))
    reference = _budget_from_state(report["reference"])
    for key, panel in (("risk", risk), ("c0", coherence)):
        if archived.get(key) != expected[key] or not panel:
            continue
        indexes = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(panel["seed"]))[:count]
        if panel["sample_count"] != count or tuple(panel["sample_ids"]) != _sample_ids(dataset, indexes):
            raise ValueError(f"SOURCE calibration {key} sample manifest differs")
        if key == "risk":
            if (
                panel["field_order"] != list(dataset.field_names)
                or panel["source_member_mse" if "c0" in report["reference"] else "source_mean_risk"]
                != list(reference.reference_risks)
            ):
                raise ValueError("SOURCE calibration risk differs from its archived field reference")
            reusable["risk"] = panel
        else:
            reusable["c0"] = (getattr(reference, "c0", reference.objective_scale), panel)
    return reusable
