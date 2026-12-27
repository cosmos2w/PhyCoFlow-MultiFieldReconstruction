"""Compare saved post-training checkpoints on fixed TRAIN and validation panels."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ..coherence import build_enabled_families
from ..coherence.physical_risk import physical_field_mse
from ..config import load_config
from ..config.spatial_support import native_prefit, prefit_point_count
from ..data.factory import open_field_dataset
from ..data.manifest import dataset_fingerprint
from ..data.normalization import FieldNormalizer
from ..data.physical_measure import attach_batch_measure, batch_measure_context
from ..training.coherence_sampling import _conditional_draw_count, _conditional_draw_seed
from ..training.common import sensor_protocol_from_config
from ..training.post_training import (
    _build_comparison_batch,
    _build_evaluation_batch,
    _configure_persistence_workers,
    _gather_prediction,
    _without_target,
    strict_post_training_algorithms,
)
from ..training.rollout import configure_rollout_execution, differentiable_reconstruction
from ..training.run_store import (
    _atomic_text,
    config_digest,
    file_sha256,
    load_model_state_strict,
    load_project_checkpoint,
)
from ..training.scalable_fitting import _digest
from ..training.source import load_source_model, source_checkpoint_path, source_hashes
from ..utils.reproducibility import seed_everything
from .frozen_coherence import FrozenCoherenceObserver


def _save_tensors(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_tensors(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def _endpoint_cache_path(output, label, identity):
    return output / f"endpoints-{label}-{identity['checkpoint_sha256'][:16]}.pt"


def _checkpoint_paths(run, config, manifest, checkpoints):
    if source_hashes(config) != manifest["source_hashes"]:
        raise ValueError("diagnostic SOURCE identity differs from the run's frozen SOURCE")
    paths = {"SOURCE": source_checkpoint_path(config)}
    hashes = {"SOURCE": manifest["source_hashes"]["checkpoint"]}
    for name in checkpoints:
        label = Path(name).stem
        if Path(name).name != name or not label or label in paths:
            raise ValueError("use unique checkpoint names saved in this run")
        path = run / "checkpoints" / f"{label}.pt"
        digest = file_sha256(path)
        if manifest["checkpoint_hashes"].get(label) != digest:
            raise ValueError(f"checkpoint differs from the run manifest: {name}")
        paths[label] = path
        hashes[label] = digest
    return paths, hashes


def _panel_spec(dataset, config, split, device):
    count = max(1, math.ceil(len(dataset) / 10))
    evaluation = config["evaluation"]
    seed = int(evaluation.get("seed", 2027))
    if len(dataset) == 0:
        raise ValueError(f"cannot diagnose an empty {split} split")
    if split == "train":
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count].sort().values.tolist()
    else:
        explicit = evaluation.get("sample_indices")
        if explicit is not None:
            indices = list(explicit)
        elif evaluation.get("sample_selection") == "uniform":
            indices = torch.linspace(0, len(dataset) - 1, count, dtype=torch.float64).round().long().tolist()
        else:
            indices = list(range(count))
        if len(set(indices)) != len(indices) or not indices or any(i < 0 or i >= len(dataset) for i in indices):
            raise ValueError("invalid fixed validation sample indices")
    return {
        "split": split,
        "indices": indices,
        "population": len(dataset),
        "seed": seed,
        "batch_size": int(evaluation.get("batch_size", 4)),
        "member_rng_device_type": device.type,
        "normalizer_sha256": dataset.normalizer.digest(),
        "physical_measure": dataset.physical_measure_receipt,
        "dataset_sha256": dataset_fingerprint(dataset.path),
    }


def _read_cache(path, identity):
    if not path.is_file():
        return None
    cached = _load_tensors(path)
    if cached.get("identity") != identity:
        raise ValueError(f"cached diagnostic checkpoint or protocol changed: {path}")
    return cached


def _diagnostic_model(label, path, config, device, dataset):
    model, source_data, metadata = load_source_model(config, device)
    try:
        if source_data.normalizer.digest() != dataset.normalizer.digest():
            raise ValueError("SOURCE and diagnostic normalizers differ")
    finally:
        source_data.close()
    step = None
    if label == "SOURCE":
        if config["model"]["name"] == "latent_fm":
            model.native_velocity_limit = metadata.get("native_velocity_limit")
    else:
        payload = load_project_checkpoint(path)
        if FieldNormalizer(**payload["normalization"]).digest() != dataset.normalizer.digest():
            raise ValueError(f"checkpoint normalizer mismatch: {path}")
        load_model_state_strict(model, payload["model"])
        step = int(payload["global_step"])
    configure_rollout_execution(model, config["optimization"].get("rollout_execution", {}))
    return model.eval().requires_grad_(False), step


@torch.no_grad()
def _reconstruct_panel(models, dataset, config, device, spec, draw_count):
    protocol = sensor_protocol_from_config(config)
    # The retained diagnostics score frozen prefitted descriptors on their original geometry.
    comparison_points = prefit_point_count(config)
    validation = spec["split"] == "validation"
    began = perf_counter()
    rows = {name: {"member_mse": [], "mean_map_mse": [], "outputs": [], "maximum": []} for name in models}
    bindings, sample_ids, targets, coordinates, masses = [], [], [], [], []
    size, seed = spec["batch_size"], spec["seed"]
    for start in range(0, len(spec["indices"]), size):
        indices = spec["indices"][start:start + size]
        evaluation = {**config["evaluation"], "max_samples": len(indices), "sample_indices": indices,
                      "query_points": comparison_points}
        panel_config = {**config, "evaluation": evaluation}
        complete = attach_batch_measure(dataset, _build_evaluation_batch(dataset, panel_config, protocol, device))
        selected = _build_comparison_batch(complete, panel_config) if validation else complete
        # Some dataset builders carry masses through the subset; bind them again by native node ID.
        selected = attach_batch_measure(dataset, selected)
        native_weights = batch_measure_context(complete)["generated_weights"]
        sample_ids.extend(complete.sample_ids)
        seeds = [_conditional_draw_seed(seed + (start // size) * 100_003, j) for j in range(draw_count)]
        bindings.append(_digest({
            "ids": complete.sample_ids, "member_seeds": seeds,
            "obs": [complete.obs_indices, complete.obs_values, complete.obs_field_ids,
                    complete.obs_valid_mask, complete.obs_coords],
            "query": [selected.metadata["query_indices"], selected.query_coords, selected.query_valid_mask],
        }))
        if validation:
            targets.append(selected.target_fields.cpu())
            coordinates.append(selected.query_coords.cpu())
            masses.append(batch_measure_context(selected)["reference_weights"].cpu())
        inference = _without_target(complete)
        for label, model in models.items():
            members = torch.stack([differentiable_reconstruction(
                model, inference, steps=int(config["rollout"]["steps"]), solver=config["rollout"]["solver"],
                generator=torch.Generator(device=device).manual_seed(member_seed),
                observation_config=config["observation_consistency"],
            ) for member_seed in seeds])
            if not bool(torch.isfinite(members).all()):
                raise FloatingPointError(
                    f"{label} produced a non-finite native {spec['split']} endpoint on "
                    f"conditions {complete.sample_ids} with member seeds {seeds}"
                )
            entry = rows[label]
            entry["maximum"].append(members.abs().amax(dim=(0, 1, 2)).cpu())
            lifted = members.double()
            truth = complete.target_fields.double()
            entry["member_mse"].append(physical_field_mse(lifted, truth, native_weights).mean(0).cpu())
            entry["mean_map_mse"].append(physical_field_mse(lifted.mean(0), truth, native_weights).cpu())
            if validation:
                entry["outputs"].append(torch.stack([
                    _gather_prediction(value, complete, selected) for value in members
                ]).cpu())

    panel = {**spec, "sample_ids": sample_ids, "batch_sha256s": bindings, "members": draw_count,
             "field_names": list(dataset.field_names), "normalizer_scale": dataset.normalizer.scale.cpu()}
    if validation:
        panel.update(target=torch.cat(targets), coordinates=torch.cat(coordinates), masses=torch.cat(masses))
    panel["sha256"] = _digest(panel)
    elapsed = perf_counter() - began
    results = {
        label: {
            "panel_sha256": panel["sha256"],
            "member_mse": torch.cat(entry["member_mse"]),
            "mean_map_mse": torch.cat(entry["mean_map_mse"]),
            "max_abs_model_units": torch.stack(entry["maximum"]).amax(0),
            "selected_members": torch.cat(entry["outputs"], dim=1) if validation else None,
            "shared_generation_seconds": elapsed,
        }
        for label, entry in rows.items()
    }
    return panel, results


def _generate(output, config, paths, identities, device_name):
    device = torch.device(device_name or config["runtime"].get("device", "cpu"))
    seed_everything(
        int(config["runtime"].get("seed", 42)), bool(config["runtime"].get("deterministic", True)),
        strict_algorithms=strict_post_training_algorithms(config),
    )
    results = {label: {"identity": identity, "splits": {}} for label, identity in identities.items()}
    with ExitStack() as stack:
        datasets = {}
        for name in ("train", "validation"):
            dataset = open_field_dataset(config["dataset"], split=name)
            stack.callback(dataset.close)
            datasets[name] = dataset
        models = {}
        for label, path in paths.items():
            model, step = _diagnostic_model(label, path, config, device, datasets["train"])
            models[label] = model
            results[label]["global_step"] = step
        generative = next(iter(models.values())).capabilities.generative
        train = datasets["train"]
        train_members = _conditional_draw_count(
            build_enabled_families(config["coherence"], train.data_spec, train.normalizer)
        ) if generative else 1
        validation_members = int(config["evaluation"].get("members", train_members)) if generative else 1
        if generative and validation_members < 2:
            raise ValueError("generative coherence diagnostics require at least two genuine members")
        for split, dataset in datasets.items():
            spec = _panel_spec(dataset, config, split, device)
            draw_count = train_members if split == "train" else validation_members
            panel_path = output / f"panel-{split}.pt"
            existing = _load_tensors(panel_path) if panel_path.is_file() else None
            if existing is not None and any(existing.get(key) != value for key, value in spec.items()):
                raise ValueError(f"diagnostic {split} cohort or random-stream device type changed")
            panel, scores = _reconstruct_panel(models, dataset, config, device, spec, draw_count)
            if existing is not None:
                if existing["sha256"] != panel["sha256"]:
                    raise ValueError(f"diagnostic {split} cohort, physical support or draws changed")
            else:
                _save_tensors(panel_path, panel)
            for label, score in scores.items():
                results[label]["generation_device"] = str(device)
                results[label]["splits"][split] = score
    for label, payload in results.items():
        if file_sha256(paths[label]) != identities[label]["checkpoint_sha256"]:
            raise ValueError(f"checkpoint changed during diagnostic generation: {label}")
        _save_tensors(_endpoint_cache_path(output, label, identities[label]), payload)


def _fields(payload, panel):
    scale = panel["normalizer_scale"].double()
    names = panel["field_names"]
    member_mse = payload["member_mse"].mean(0)
    mean_map_mse = payload["mean_map_mse"].mean(0)
    return {
        "member_mse_model_units": dict(zip(names, member_mse.tolist(), strict=True)),
        "rmse_physical": dict(zip(names, (member_mse.sqrt() * scale).tolist(), strict=True)),
        "mean_map_rmse_physical": dict(zip(names, (mean_map_mse.sqrt() * scale).tolist(), strict=True)),
        "within_condition_dispersion_model_units": dict(zip(names, (member_mse - mean_map_mse).clamp_min(0).tolist(), strict=True)),
        "max_abs_model_units": dict(zip(names, payload["max_abs_model_units"].tolist(), strict=True)),
        "per_condition_member_mse_model_units": payload["member_mse"].tolist(),
        "shared_generation_seconds": payload["shared_generation_seconds"],
    }


def _windowed_actions(run, endpoint_step, names):
    if not endpoint_step:
        return None
    path = run / "logs/epoch_calibrated_pi_updates.jsonl"
    if not path.is_file():
        return None
    rows = []
    with path.open() as journal:
        for line in journal:
            row = json.loads(line)
            if row["step"] > endpoint_step:
                break
            rows.append(row)
            if row["step"] == endpoint_step:
                break
    if not rows or rows[-1]["step"] != endpoint_step:
        raise ValueError("PI action journal does not reach the evaluated checkpoint")
    last_epoch = rows[-1]["epoch"]
    rows = [row for row in rows if row["epoch"] > last_epoch - 25]
    actions = [row["action_family_products"] for row in rows]
    actual = [entry["actual_displacement"] for entry in actions]
    ratios = [row["constraint_gradient_norm"] / row["coherence_direction_norm"] for row in rows
              if row.get("coherence_direction_norm")]
    return {
        "epochs": [rows[0]["epoch"], last_epoch], "updates": len(rows),
        "field_mean_control_violation": {
            field: sum(row["field_control_violation"][field] for row in rows) / len(rows)
            for field in names
        } if "field_control_violation" in rows[0] else None,
        "field_control_excess_fraction": {
            field: sum(row["field_control_violation"][field] > 0 for row in rows) / len(rows)
            for field in names
        } if "field_control_violation" in rows[0] else None,
        "field_fixed_reference_excess_fraction": {
            field: sum(row["field_violation"][field] > 0 for row in rows) / len(rows)
            for field in names
        },
        "field_mean_multiplier": {
            field: sum(row["multipliers_after"][i] for row in rows) / len(rows)
            for i, field in enumerate(names)
        },
        "median_fidelity_to_config_norm": median(ratios) if ratios else None,
        "median_clip_coefficient": median(row["gradient_clip_coefficient"] for row in rows)
        if "gradient_clip_coefficient" in rows[0] else None,
        "median_adamw_displacement_norm": median(row["action_displacement_norm"] for row in rows),
        "adamw_first_order_ascent_fraction": {
            family: sum(values[family] > 0 for values in actual) / len(actual)
            for family in actual[0]
        },
        "adamw_sum_ascent_fraction": sum(sum(values.values()) > 0 for values in actual) / len(actual),
        "adamw_sum_ascent_despite_composed_descent_fraction": sum(
            sum(entry["composed"].values()) > 0 and sum(entry["actual_displacement"].values()) > 0
            for entry in actions
        ) / len(actions),
    }


def _validation_scores(run, config, manifest, panel, endpoints):
    _configure_persistence_workers(config)
    artifact_dir = run / "artifacts"
    artifacts = _load_tensors(artifact_dir / "scalable_coherence.pt")
    provenance = artifacts["provenance"]
    if (
        provenance["split"] != "train"
        or provenance["source_checkpoint_sha256"] != manifest["source_hashes"]["checkpoint"]
        or provenance["normalizer_sha256"] != panel["normalizer_sha256"]
        or list(provenance["field_order"]) != panel["field_names"]
    ):
        raise ValueError("fixed validation panel and fitted TRAIN observer disagree")
    train = open_field_dataset(config["dataset"], split="train")
    try:
        families = build_enabled_families(config["coherence"], train.data_spec, train.normalizer)
        for name, family in families.items():
            path = artifact_dir / f"{name}_family.pt"
            if file_sha256(path) != manifest["coherence_family_state_sha256s"][name]:
                raise ValueError(f"fitted family artifact changed: {name}")
            family.load_state_artifact(_load_tensors(path))
    finally:
        train.close()
    collected = {label: {} for label in endpoints}
    observer_ids = []
    group_size = 16
    for start in range(0, len(panel["sample_ids"]), group_size):
        group = slice(start, start + group_size)
        observer = FrozenCoherenceObserver(
            artifacts, families, expected_provenance=provenance,
            reference=panel["target"][group], coordinates=panel["coordinates"][group],
            sample_ids=panel["sample_ids"][group], member_weights=panel["masses"][group],
            reference_weights=panel["masses"][group], mode="conditional" if panel["members"] >= 2 else "deterministic",
            query_seed=panel["seed"],
        )
        observer_ids.append(observer.receipt["sha256"])
        for label, results in endpoints.items():
            members = results["splits"]["validation"]["selected_members"][:, group]
            readout = observer.score(members, include_components=True)["per_sample"]
            for metric, values in readout.items():
                collected[label].setdefault(metric, []).extend(values.tolist())
    summary = {}
    for label, values in collected.items():
        means = {metric: sum(items) / len(items) for metric, items in values.items()}
        summary[label] = {
            "per_condition": values, "means": means,
            "state": means["state"] + means.get("state.group_projection", 0.0),
            "scale": means["scale"] + means.get("scale.third_order", 0.0),
            "shape": means["shape"],
        }
    return summary, observer_ids


def _relative(candidate, reference):
    return {name: (100.0 * (value / reference[name] - 1.0) if reference[name] > 0 else None)
            for name, value in candidate.items()}


def _changes(candidate, reference):
    coherence = {key: candidate["coherence"][key] for key in ("state", "scale", "shape")}
    return {
        "train_member_mse": _relative(candidate["train"]["member_mse_model_units"], reference["train"]["member_mse_model_units"]),
        "validation_rmse": _relative(candidate["validation"]["rmse_physical"], reference["validation"]["rmse_physical"]),
        "validation_coherence": _relative(coherence, reference["coherence"]),
    }


def diagnose_post_training(run: Path, *, case_name, checkpoints, phase="all", device_name=None):
    """Read a saved native run and publish a matched two-panel and action comparison."""
    started = perf_counter()
    config = load_config(run / "resolved_config.yaml")
    if native_prefit(config):
        raise ValueError("native Increment SSS uses evaluation.full_domain_sss on cached members. "
                         "See docs/Increment_Scale_Postprocessing.md")
    if (phase not in {"all", "generate", "score"} or config.get("case") != case_name
            or config.get("stage") != "post_training" or config["dataset"].get("split", "train") != "train"
            or not config.get("coherence", {}).get("scalable_anchored_coherence", {}).get("enabled")):
        raise ValueError("diagnostics require a case-owned scalable SSS post-training run and TRAIN source")
    manifest = json.loads((run / "run_manifest.json").read_text())
    paths, hashes = _checkpoint_paths(run, config, manifest, checkpoints)
    output = run / "evaluation" / "post_training_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    config_sha = config_digest(config)
    dataset_sha = dataset_fingerprint(config["dataset"]["path"])
    identities = {label: {"config_sha256": config_sha, "checkpoint_sha256": hashes[label],
                          "dataset_sha256": dataset_sha}
                  for label in paths}
    endpoints, misses = {}, {}
    for label, path in paths.items():
        old = _read_cache(_endpoint_cache_path(output, label, identities[label]), identities[label])
        if old is not None:
            endpoints[label] = old
        else:
            misses[label] = path
    if misses and phase in {"all", "generate"}:
        _generate(output, config, misses, {label: identities[label] for label in misses}, device_name)
        endpoints.update({
            label: _read_cache(_endpoint_cache_path(output, label, identities[label]), identities[label])
            for label in misses
        })
    if phase == "generate":
        return output
    if set(endpoints) != set(paths):
        raise ValueError("generate the matched native predictions before running diagnostic scoring")
    panels = {}
    for split in ("train", "validation"):
        panel = _load_tensors(output / f"panel-{split}.pt")
        expected = panel.pop("sha256")
        if panel["split"] != split or _digest(panel) != expected or any(
            result["splits"][split]["panel_sha256"] != expected for result in endpoints.values()
        ):
            raise ValueError(f"diagnostic cache does not share one immutable {split} panel")
        panels[split] = {**panel, "sha256": expected}
    coherence, observer_ids = _validation_scores(run, config, manifest, panels["validation"], endpoints)
    results = {}
    for label in paths:
        result = endpoints[label]
        results[label] = {
            **result["identity"], "checkpoint": str(paths[label]), "global_step": result["global_step"],
            "train": _fields(result["splits"]["train"], panels["train"]),
            "validation": _fields(result["splits"]["validation"], panels["validation"]),
            "coherence": coherence[label],
            "adamw": _windowed_actions(run, result["global_step"], panels["train"]["field_names"]),
        }
    baseline = results["SOURCE"]
    for entry in results.values():
        entry["change_vs_source_percent"] = _changes(entry, baseline)
    ages = sorted((label for label in results if label != "SOURCE"), key=lambda label: results[label]["global_step"])
    trajectory = []
    for early, late in pairwise(ages):
        before, after = results[early], results[late]
        if before["global_step"] == after["global_step"]:
            continue
        trajectory.append({
            "from": early, "to": late, "change_percent": _changes(after, before),
            "validation_coherence_delta": {
                key: after["coherence"][key] - before["coherence"][key] for key in ("state", "scale", "shape")
            },
        })
    report = {
        "schema": "post_training_fixed_diagnostics.v1", "run": str(run), "test_accessed": False,
        "rollout": config["rollout"], "observation_consistency": config["observation_consistency"],
        "panels": {split: {k: panel[k] for k in ("sha256", "population", "sample_ids", "members", "physical_measure")}
                   for split, panel in panels.items()},
        "validation_observer_sha256s": observer_ids, "endpoints": results, "checkpoint_trajectory": trajectory,
        "invocation_seconds": perf_counter() - started,
    }
    name = "comparison-" + "-".join(hashes[label][:12] for label in paths) + ".json"
    target = output / name
    _atomic_text(target, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return target
