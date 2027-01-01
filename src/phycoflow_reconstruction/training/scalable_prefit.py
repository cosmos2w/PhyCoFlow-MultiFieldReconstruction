"""Build or verify bounded TRAIN/SOURCE scalable-coherence artifacts."""

from __future__ import annotations

import json
import math
import os
import pickle
import warnings
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from ..config.spatial_support import native_prefit, prefit_frame_count, prefit_point_count
from ..data.manifest import dataset_fingerprint
from ..data.physical_measure import attach_batch_measure, batch_measure_context
from ..data.sensor_protocols import build_observation_batch
from ..data.training_batches import _sample_ids, fixed_query_indices
from .coherence_sampling import _coherence_query_seed, _conditional_draw_seed, _preserved_rng
from .common import sensor_protocol_from_config
from .rollout import differentiable_reconstruction
from .run_store import checkpoint_model_state, file_sha256
from .scalable_fitting import _digest, fit_scalable_artifacts, validate_scalable_artifacts
from .source_calibration import archived_config, read_calibration_artifact, source_model_contract


def _reference_seed(config):
    """Resolve the frozen prefit seed independently of the training stream."""
    settings = config["coherence"].get("scalable_anchored_coherence", {})
    if "reference_seed" in settings:
        seed = settings["reference_seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("coherence.scalable_anchored_coherence.reference_seed must be a nonnegative integer")
        return seed
    if "source_calibration" in config["coherence"]:
        return 42
    return int(config["runtime"].get("seed", 42))


def _load_common_core(declaration, *, provenance, model, config, batch, indexes, samples, query, protocol, manifest_indices, seed, members, sensor_count, microbatch):
    if (model.capabilities.generative and members < 2) or (not model.capabilities.generative and members != 1):
        raise ValueError("common SOURCE panel reuse requires genuine generative members or a J1 point bank")
    core_path, panel_path = Path(declaration["path"]), Path(declaration["source_panel_path"])
    if file_sha256(core_path) != declaration["sha256"] or file_sha256(panel_path) != declaration["source_panel_sha256"]:
        raise ValueError("common core or SOURCE panel hash mismatch")
    core = torch.load(core_path, map_location="cpu", weights_only=True)
    panel = torch.load(panel_path, map_location="cpu", weights_only=True)
    validate_scalable_artifacts(core, core["provenance"])
    if panel.get("schema") != "car_source_panel_v1" or panel.get("provenance") != core["provenance"]:
        raise ValueError("common SOURCE panel and core identity mismatch")
    if any(core["provenance"][k] != provenance[k] for k in provenance if k != "config_sha256"):
        raise ValueError("common core SOURCE, TRAIN population or support mismatch")
    if panel.get("parameter_buffer_sha256") != _digest(checkpoint_model_state(model)) or panel.get("source_weight_view_sha256") != getattr(model, "source_weight_view_sha256", None):
        raise ValueError("common SOURCE panel materialized parameter/buffer view mismatch")
    if panel.get("source_weight_view") != config.get("source", {}).get("weight_view", "live") or panel.get("members_count") != members or panel.get("sensor_count") != sensor_count:
        raise ValueError("common SOURCE weight view, member or sensor contract mismatch")
    if panel.get("sample_indices") != indexes or panel.get("sample_ids") != list(batch.sample_ids) or panel.get("observation_manifest") != manifest_indices:
        raise ValueError("common SOURCE sample or observation manifest mismatch")
    for key, expected in (("reference", batch.target_fields), ("coordinates", batch.query_coords), ("masses", batch_measure_context(batch)["generated_weights"]), ("query_indices", batch.metadata["query_indices"])):
        if not torch.equal(panel[key], expected):
            raise ValueError(f"common SOURCE panel {key} mismatch")
    expected_coupling = []
    for start in range(0, len(indexes), microbatch):
        model_batch = build_observation_batch(samples[start:start + microbatch], replace(protocol, seed=seed + start), query_indices=None if model.capabilities.structured_grid_required else query, manifest_indices=manifest_indices)
        expected_coupling.append({"sample_ids": list(model_batch.sample_ids), "observation_sha256": _digest([model_batch.obs_indices, model_batch.obs_values, model_batch.obs_field_ids, model_batch.obs_valid_mask]), "member_seeds": [_conditional_draw_seed(seed + start, j) for j in range(members)]})
    if panel.get("coupling") != expected_coupling or panel["members"].shape != (len(indexes), members, *batch.target_fields.shape[1:]) or not torch.isfinite(panel["members"]).all():
        raise ValueError("common SOURCE observation or member stream mismatch")
    parent_run = core_path.parent.parent
    import yaml

    parent_config = yaml.safe_load((parent_run / "resolved_config.yaml").read_text())
    for key in ("rollout", "observations", "observation_consistency"):
        if parent_config[key] != config[key]:
            raise ValueError(f"common SOURCE {key} contract differs")
    parent_support = {k: v for k, v in parent_config["coherence"]["compute_budget"].items() if k != "batch_size"}
    support = {k: v for k, v in config["coherence"]["compute_budget"].items() if k != "batch_size"}
    parent_support["point_count"] = prefit_point_count(parent_config)
    support["point_count"] = prefit_point_count(config)
    if parent_config["coherence"]["families"] != config["coherence"]["families"] or parent_support != support or _reference_seed(parent_config) != _reference_seed(config):
        raise ValueError("common core family, support or seed configuration differs")
    parent_settings = parent_config["coherence"].get("scalable_anchored_coherence", {})
    current_settings = config["coherence"].get("scalable_anchored_coherence", {})
    for key, default in (("field_floor", 1e-6), ("candidate_count", None), ("shape_batches", 8)):
        if parent_settings.get(key, default) != current_settings.get(key, default):
            raise ValueError(f"common core fitting setting differs: {key}")
    parent_manifest = json.loads((parent_run / "run_manifest.json").read_text())
    frozen = config["coherence"].get("frozen_family_artifacts", {})
    family_hashes = {}
    for name in config["coherence"]["families"]:
        if not config["coherence"]["families"][name].get("enabled", True):
            continue
        path = core_path.parent / f"{name}_family.pt"
        digest = file_sha256(path)
        if parent_manifest.get("coherence_family_state_sha256s", {}).get(name) != digest or frozen.get(name, {}).get("sha256") != digest or file_sha256(Path(frozen[name]["path"])) != digest:
            raise ValueError(f"common core requires the exact frozen parent family: {name}")
        family_hashes[name] = digest
    return core, panel, family_hashes


def _core_body_digest(artifacts):
    body = {k: deepcopy(artifacts[k]) for k in ("state_bank", "shape_artifact", "priorities", "units", "active")}
    body["shape_artifact"]["provenance"].pop("config_sha256", None)
    return _digest(body)


def _prefit_coherence_contract(config):
    coherence = config["coherence"]
    settings = coherence.get("scalable_anchored_coherence", {})
    return {
        "families": {
            name: {key: value for key, value in family.items() if key != "weight"}
            for name, family in coherence["families"].items()
        },
        "frozen_family_artifacts": {
            name: item["sha256"] for name, item in coherence.get("frozen_family_artifacts", {}).items()
        },
        "settings": {key: settings[key] for key in (
            "source_members", "source_sensor_count", "source_sensor_field",
            "candidate_count", "field_floor", "shape_batches", "adaptive", "common_core",
        ) if key in settings},
    }


def _prefit_config_sha256(config, *, seed, indexes, source_rollout):
    coherence = config["coherence"]
    settings = coherence.get("scalable_anchored_coherence", {})
    identity = {
        "seed": seed,
        "sample_indices": indexes,
        "rollout": source_rollout,
        "observations": config["observations"],
        "observation_consistency": config["observation_consistency"],
    }
    if "source_calibration" in coherence:
        identity.update(
            coherence=_prefit_coherence_contract(config),
            source=source_model_contract(config),
            # The observation stream is reseeded per prefit chunk. Query
            # selection, which can use the observation seed, is bound by support.
            observations={k: v for k, v in config["observations"].items() if k != "seed"},
            observation_field_order=list(config["observations"]["fields"]),
            calibration_protocol=1,
        )
    else:
        # Preserve the byte-level binding of existing run/resume artifacts.
        fit_config = dict(coherence)
        if "scale_additive_mode" in settings:
            fit_config["scalable_anchored_coherence"] = {
                key: value for key, value in settings.items() if key != "scale_additive_mode"
            }
        identity["coherence"] = fit_config
    return _digest(identity)


def _reuse_prefit(declaration, config, provenance, *, seed, indexes, source_rollout):
    path = read_calibration_artifact(declaration)
    artifacts = torch.load(path, map_location="cpu", weights_only=True)
    old = artifacts["provenance"]
    validate_scalable_artifacts(artifacts, old)
    if old == provenance:
        return artifacts
    if any(old[key] != value for key, value in provenance.items() if key != "config_sha256"):
        return None
    parent = archived_config(path)
    if "source_calibration" in parent["coherence"]:
        return None
    parent_observations = {k: v for k, v in parent["observations"].items() if k != "seed"}
    observations = {k: v for k, v in config["observations"].items() if k != "seed"}
    if (
        _prefit_coherence_contract(parent) != _prefit_coherence_contract(config)
        or source_model_contract(parent) != source_model_contract(config)
        or _reference_seed(parent) != _reference_seed(config)
        or parent_observations != observations
        or list(parent["observations"]["fields"]) != list(config["observations"]["fields"])
        or old["config_sha256"] != _prefit_config_sha256(
            parent, seed=seed, indexes=indexes, source_rollout=source_rollout,
        )
        or any(parent[key] != config[key] for key in ("rollout", "observation_consistency"))
    ):
        return None
    # The old digest included the training cap. Retain the fitted values and
    # give the checked, run-local copy the calibration-only identity.
    artifacts["provenance"] = provenance
    artifacts["shape_artifact"]["provenance"] = provenance
    if "adaptive_bank" in artifacts:
        # Adaptive imports have a separate common_core path with a frozen bank.
        return None
    artifacts["sha256"] = _digest({key: value for key, value in artifacts.items() if key != "sha256"})
    validate_scalable_artifacts(artifacts, provenance)
    return artifacts


def attach_position_artifact(artifacts, declaration):
    """Add a fitted position observation to an otherwise identical PH core.

    The TRAIN/SOURCE, support, observer and fitted scales must match the live
    common core. The new immutable identity is reconstructed on every resume.
    """
    path = Path(declaration["path"])
    if file_sha256(path) != declaration["sha256"]:
        raise ValueError("position observer artifact hash mismatch")
    candidate = torch.load(path, map_location="cpu", weights_only=True)
    validate_scalable_artifacts(candidate, candidate["provenance"])
    old = candidate["provenance"]
    current = artifacts["provenance"]
    if any(old[key] != current[key] for key in current if key != "config_sha256"):
        raise ValueError("position observer SOURCE, TRAIN population or support differs")
    stripped = deepcopy(candidate)
    position = stripped["shape_artifact"].pop("position", None)
    # Some earlier fit scripts serialized the transform through the loader's
    # tensor dtype before saving. Compare the actual loaded transforms, then
    # retain the base artifact's original full-precision metadata unchanged.
    from ..coherence.shape_compute import LazyPooledShape
    candidate_shape = LazyPooledShape.from_state_dict(stripped["shape_artifact"])
    original_shape = LazyPooledShape.from_state_dict(artifacts["shape_artifact"])
    if not (torch.equal(candidate_shape.mean, original_shape.mean) and
            torch.equal(candidate_shape.scale, original_shape.scale)):
        raise ValueError("position observer field transform differs from the base PH core")
    compare_candidate, compare_base = deepcopy(stripped), deepcopy(artifacts)
    for value in (compare_candidate, compare_base):
        value["shape_artifact"].pop("field_mean")
        value["shape_artifact"].pop("field_scale")
    if position is None or _core_body_digest(compare_candidate) != _core_body_digest(compare_base):
        raise ValueError("position observer must retain the exact underlying PH core")
    effective = deepcopy(artifacts)
    effective["shape_artifact"]["position"] = position
    effective["sha256"] = _digest({key: value for key, value in effective.items() if key != "sha256"})
    validate_scalable_artifacts(effective, current)
    return effective


def _find_prefit(runs, config, provenance, **protocol):
    """Search completed fits in this case only. Receipts are filters, never proof."""
    expected_digest = _digest(provenance)
    receipts = runs.glob("*/*/artifacts/scalable_fit_cost.json")
    for receipt in sorted(receipts, key=lambda p: p.parents[1].name, reverse=True):
        path = receipt.with_name("scalable_coherence.pt")
        try:
            cost = json.loads(receipt.read_text())
            if cost["sample_count"] != len(provenance["sample_ids"]):
                continue
            if cost.get("provenance_sha256") not in (None, expected_digest):
                continue
            declaration = {"path": str(path), "sha256": cost.get("file_sha256") or file_sha256(path)}
            result = _reuse_prefit(declaration, config, provenance, **protocol)
            if result is not None:
                return result, declaration
        except (OSError, ValueError, TypeError, KeyError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
            warnings.warn(f"Skipping unreadable prefit {path}: {exc}", stacklevel=2)
    return None, None


def prepare_scalable_artifacts(
    model, dataset, families, config, *, source_sha256, device, artifact_path, native_support=None, runs=None
):
    """Fit or reuse a reproducible capped TRAIN panel. Resume verifies its identity."""
    if dataset.split_name != "train" or dataset.selection.split != "train":
        raise ValueError("scalable fit requires TRAIN dataset")
    settings = config["coherence"].get("scalable_anchored_coherence", {})
    if native_prefit(config) != (native_support is not None):
        raise ValueError("native prefit requires the same full support as the online observer")
    n = prefit_frame_count(config, len(dataset))
    saved = None
    if artifact_path.exists():
        saved = torch.load(artifact_path, map_location="cpu", weights_only=True)
        # Historical runs accepted max_samples but always fitted the full 10%.
        receipt = artifact_path.with_name("scalable_fit_cost.json")
        saved_count = len(saved["provenance"]["sample_ids"])
        if (n < saved_count == math.ceil(len(dataset) * 0.1)
                and receipt.is_file() and "file_sha256" not in json.loads(receipt.read_text())):
            n = saved_count
    reference_seed = _reference_seed(config)
    seed = reference_seed + 810001
    indexes = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[
        :n
    ].tolist()
    # Native snapshots have immutable geometry. Keep only the compact targets,
    # then reopen bounded SOURCE batches with the historical seed boundaries.
    samples = [dataset[i] for i in indexes] if native_support is None else None
    sample_ids = _sample_ids(dataset, indexes) if samples is None else None
    query_config = config
    if "source_calibration" not in config["coherence"]:
        query_config = {**config, "runtime": {**config["runtime"], "seed": reference_seed}}
    query = fixed_query_indices(
        math.prod(dataset.data_spec.logical_shape),
        min(
            prefit_point_count(config),
            math.prod(dataset.data_spec.logical_shape),
        ),
        seed=_coherence_query_seed(query_config),
    )
    if hasattr(dataset, "domain"):
        query = dataset.valid_sites
    protocol = replace(sensor_protocol_from_config(config), seed=seed)
    sensor_count = settings.get("source_sensor_count")
    manifest_indices = None
    if sensor_count is not None:
        observed_fields = tuple(config["observations"]["fields"])
        sensor_field = settings.get("source_sensor_field")
        if sensor_field is None and len(observed_fields) == 1:
            sensor_field = observed_fields[0]
        if (sensor_field is None and "T" in observed_fields and
                (artifact_path.exists() or settings.get("common_core") is not None)):
            # Frozen legacy artifacts used T in this exact ambiguous case.
            # Retain their manifest without imposing that role on new panels.
            sensor_field = "T"
        if sensor_field not in observed_fields or sensor_field not in dataset.data_spec.field_names:
            raise ValueError("fixed source sensor panel requires a declared observed source_sensor_field")
        field = dataset.data_spec.field_names.index(sensor_field)
        manifest_indices = {}
        if samples is not None:
            sample_ids = tuple(f"{item.trajectory_id}:{item.time_index}" for item in samples)
        for index, sample_id in zip(indexes, sample_ids, strict=True):
            condition_seed = 2047 + int(index)
            population = getattr(dataset, "valid_sites", None)
            size = len(population) if population is not None else math.prod(dataset.data_spec.logical_shape)
            if sensor_count > size:
                raise ValueError("source sensor count exceeds valid support")
            points = torch.randperm(size, generator=torch.Generator().manual_seed(condition_seed))[:int(sensor_count)]
            if population is not None:
                points = population[points]
            manifest_indices[sample_id] = [(int(point), field) for point in points]
    batch = build_observation_batch(
        samples if samples is not None else [dataset[indexes[0]]],
        protocol, query_indices=query, manifest_indices=manifest_indices,
    )
    batch = attach_batch_measure(dataset, batch)
    if not bool(batch.query_valid_mask.all()):
        raise ValueError("scalable fit requires compact valid query support")
    context = batch_measure_context(batch)
    if not context:
        raise ValueError("scalable fit requires an explicit physical measure")
    coords = batch.query_coords
    weights = context["generated_weights"]
    reference = batch.target_fields
    valid_mask = batch.query_valid_mask
    query_ids = batch.metadata["query_indices"]
    frame_chunk_size = config["runtime"].get("prefit_frame_chunk_size", 8)
    support_binding = {}
    if native_support is not None:
        from .spatial_observation import native_prefit_binding

        def same_mass(chunk):
            mass = chunk.double()
            return torch.allclose(
                mass / mass.sum(-1, keepdim=True), native_support.state_mass.double().expand_as(mass)
            )

        expected_sites = dataset.valid_sites if hasattr(dataset, "domain") else torch.arange(len(dataset[0].values))
        if not (torch.equal(query, expected_sites)
                and torch.equal(native_support.sites, query)
                and torch.equal(native_support.state_ids, torch.arange(len(query)))
                and all(same_mass(chunk) for chunk in weights.split(8))):
            raise ValueError("native prefit and online State quadrature differ")
        support_binding = native_prefit_binding(native_support)
        coords = coords.expand(n, -1, -1)
        weights = weights.expand(n, -1)
        valid_mask = valid_mask.expand(n, -1)
        query_ids = query_ids.expand(n, -1)
        reference = reference.new_empty(n, *reference.shape[1:])
        reference[0].copy_(batch.target_fields[0])
        for row, index in enumerate(indexes[1:], 1):
            sample = dataset[index]
            if (not torch.equal(sample.coordinates[query], coords[0])
                    or (sample.valid_points is not None and not sample.valid_points[query].all())):
                raise ValueError("native prefit requires a fixed valid spatial support")
            torch.index_select(sample.values, 0, query, out=reference[row])
            del sample
    else:
        sample_ids = batch.sample_ids
    source_rollout = dict(config["rollout"])
    if getattr(model, "native_velocity_limit", None) is not None:
        source_rollout["native_velocity_limit"] = model.native_velocity_limit
    if config["model"].get("rollout_velocity_limit") is not None:
        source_rollout["rollout_velocity_limit"] = config["model"]["rollout_velocity_limit"]
    provenance = {
        "split": "train",
        "field_order": list(dataset.data_spec.field_names),
        "sample_ids": list(sample_ids),
        "source_checkpoint_sha256": source_sha256,
        "normalizer_sha256": dataset.normalizer.digest(),
        "support_sha256": _digest(
            {
                **support_binding,
                "coordinates": coords,
                "weights": weights,
                "valid_mask": valid_mask,
                "query_indices": query_ids,
                "measure": context["measure_metadata"],
                "train_targets": reference,
                "dataset_fingerprint": dataset_fingerprint(dataset.path),
            }
        ),
        "config_sha256": _prefit_config_sha256(
            config, seed=seed, indexes=indexes, source_rollout=source_rollout,
        ),
        "definition_version": support_binding.get("version", "scalable_anchored_coherence_streamed_v2"),
    }
    if saved is not None:
        artifacts = saved
        validate_scalable_artifacts(artifacts, provenance)
        if settings.get("common_core") is not None:
            receipt_path = artifact_path.with_name("common_core_receipt.json")
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("new_provenance") != provenance or receipt.get("core_body_sha256") != _core_body_digest(artifacts) or receipt.get("parent_artifact_sha256") != settings["common_core"]["sha256"] or receipt.get("parent_source_panel_sha256") != settings["common_core"]["source_panel_sha256"]:
                raise ValueError("common-core resume receipt mismatch")
        return artifacts, provenance, None
    calibration = config["coherence"].get("source_calibration", {})
    reuse = calibration.get("prefit_artifact")
    artifacts = None
    if reuse is not None:
        artifacts = _reuse_prefit(
            reuse, config, provenance, seed=seed, indexes=indexes, source_rollout=source_rollout,
        )
        if artifacts is None and native_support is not None:
            raise ValueError("requested prefit artifact does not match native TRAIN support and source")
    elif (runs is not None and calibration.get("auto_reuse_prefit", False)
          and not settings.get("save_source_panel") and settings.get("common_core") is None):
        artifacts, reuse = _find_prefit(
            runs, config, provenance, seed=seed, indexes=indexes, source_rollout=source_rollout,
        )
    if artifacts is not None:
        return artifacts, provenance, {
            "sample_count": n, "source_forward_count": 0, "loaded_from": dict(reuse),
        }
    began = perf_counter()
    was_training = model.training
    try:
        model.eval()
        with _preserved_rng(device), torch.no_grad():
            members = int(settings.get("source_members", 2)) if model.capabilities.generative else 1
            microbatch = 1 if model.capabilities.structured_grid_required else min(8, n)
            common = settings.get("common_core")
            reuse_core = None
            family_hashes = {}
            if common is None:
                source = None
                # Full-grid models must not materialize the whole reference panel
                # as a native-grid batch. Each chunk has a recorded deterministic
                # sensor and member stream, independent of the training stream.
                coupling = []
                for start in range(0, n, microbatch):
                    chunk_protocol = replace(protocol, seed=seed + start)
                    model_batch = build_observation_batch(
                        (samples[start : start + microbatch] if samples is not None else
                         [dataset[i] for i in indexes[start : start + microbatch]]),
                        chunk_protocol,
                        query_indices=None if model.capabilities.structured_grid_required else query,
                        manifest_indices=manifest_indices,
                    )
                    model_batch.target_fields = None
                    model_batch = model_batch.to(device)
                    coupling.append({
                        "sample_ids": list(model_batch.sample_ids),
                        "observation_sha256": _digest([model_batch.obs_indices, model_batch.obs_values,
                                                        model_batch.obs_field_ids, model_batch.obs_valid_mask]),
                        "member_seeds": [_conditional_draw_seed(seed + start, j) for j in range(members)],
                    })
                    if model.capabilities.structured_grid_required and hasattr(dataset, "domain"):
                        model_batch.query_valid_mask = torch.ones_like(model_batch.query_valid_mask)
                    for j in range(members):
                        prediction = differentiable_reconstruction(
                            model,
                            model_batch,
                            steps=int(config["rollout"]["steps"]),
                            solver=config["rollout"]["solver"],
                            generator=torch.Generator(device=device).manual_seed(
                                _conditional_draw_seed(seed + start, j)
                            ),
                            observation_config=dict(config["observation_consistency"]),
                        ).detach()
                        if model.capabilities.structured_grid_required and (native_support is None or hasattr(dataset, "domain")):
                            prediction = prediction[:, query.to(device)]
                        if source is None:
                            source = prediction.new_empty((n, members, *prediction.shape[1:]), device="cpu")
                        source[start : start + len(prediction), j].copy_(prediction)
                        del prediction
                    del model_batch
            else:
                reuse_core, panel, family_hashes = _load_common_core(
                    common, provenance=provenance, model=model, config=config, batch=batch,
                    indexes=indexes, samples=samples, query=query, protocol=protocol,
                    manifest_indices=manifest_indices, seed=seed, members=members,
                    sensor_count=sensor_count, microbatch=microbatch,
                )
                source = panel["members"]
                coupling = panel["coupling"]
        fit_families = deepcopy(families)
        for family in fit_families.values():
            if hasattr(family, "cpu"):
                family.cpu()
        if settings.get("save_source_panel", False) or reuse_core is not None:
            torch.save({
                "schema": "car_source_panel_v1", "provenance": provenance,
                "members": source, "reference": reference,
                "coordinates": coords, "masses": weights,
                "sample_indices": indexes, "sample_ids": list(sample_ids),
                "query_indices": query_ids,
                "observation_manifest": manifest_indices, "coupling": coupling,
                "source_weight_view": config.get("source", {}).get("weight_view", "live"),
                "source_weight_view_sha256": getattr(model, "source_weight_view_sha256", None),
                "parameter_buffer_sha256": _digest(checkpoint_model_state(model)),
                "members_count": members, "sensor_count": sensor_count,
                "prior_buffers_sha256": _digest({k: v for k, v in model.state_dict().items()
                                                 if k in ("prior.omega", "prior.phase")}),
            }, artifact_path.with_name("source_panel.pt"))
        artifacts = fit_scalable_artifacts(
            families=fit_families,
            native_support=native_support,
            frame_chunk_size=frame_chunk_size,
            source=source,
            reference=reference,
            coordinates=coords,
            provenance=provenance,
            source_weights=weights,
            reference_weights=weights,
            seed=seed,
            max_samples=n,
            candidate_count=settings.get("candidate_count"),
            shape_batches=int(settings.get("shape_batches", 8)),
            field_floor=float(settings.get("field_floor", 1e-6)),
            reuse_core=reuse_core,
            adaptive_settings=settings.get("adaptive")
            if settings.get("adaptive", {}).get("enabled", False)
            else None,
        )
        if reuse_core is not None:
            body_hash = _core_body_digest(reuse_core)
            if _core_body_digest(artifacts) != body_hash:
                raise ValueError("rebased common core changed its fitted body")
            receipt = {"schema": "car_common_core_reuse_v1", "parent_artifact_sha256": common["sha256"], "parent_source_panel_sha256": common["source_panel_sha256"], "parent_provenance": reuse_core["provenance"], "new_provenance": provenance, "core_body_sha256": body_hash, "parent_family_sha256": family_hashes, "parameter_buffer_sha256": _digest(checkpoint_model_state(model)), "source_weight_view_sha256": getattr(model, "source_weight_view_sha256", None)}
            receipt_path = artifact_path.with_name("common_core_receipt.json")
            if receipt_path.exists():
                if json.loads(receipt_path.read_text()) != receipt:
                    raise ValueError("existing common-core receipt differs")
            else:
                with receipt_path.open("x", encoding="utf-8") as stream:
                    json.dump(receipt, stream, sort_keys=True, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                receipt_path.chmod(0o444)
    finally:
        model.train(was_training)
    return (
        artifacts,
        provenance,
        {
            "sample_count": n,
            "source_forward_count": 0 if reuse_core is not None else members * math.ceil(n / microbatch),
            "microbatch_size": microbatch,
            "stream_seed": seed,
            "seconds": perf_counter() - began,
        },
    )
