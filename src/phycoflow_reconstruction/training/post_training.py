"""Common differentiable data-coherence post-training.

The trainer always creates an immutable child run. Rectified-flow sources use
public flow hooks; diffusion, latent, and deterministic adapters use their
native differentiable reconstruction hook. Target use and provenance remain
explicit for every route.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import warnings
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, time
from typing import Any

import numpy as np
import torch

from ..coherence import ReferenceBank, build_enabled_families, fit_reference_bank
from ..coherence.compose import three_family_order
from ..config.spatial_support import fidelity_point_count, native_prefit, prefit_point_count
from ..contracts import DataSpec, FamilyResult, ObservationBatch
from ..data.factory import FieldDataset, open_field_dataset
from ..data.manifest import dataset_fingerprint, manifest_from_batch
from ..data.physical_measure import batch_measure_context
from ..data.sensor_protocols import SensorProtocol, build_observation_batch
from ..data.training_batches import (
    build_training_batch_source,
    dataset_field_bytes,
    fixed_query_indices,
)
from ..evaluation import reconstruction_metrics
from ..utils.reproducibility import seed_everything
from .checkpointing import PeriodicCheckpointManager
from .coherence_calibration import (
    gradient_cosine,
    gradient_diagnostics,
    gradient_norm,
    loss_gradients,
    resolve_family_scales,
)
from .coherence_sampling import (
    _coherence_query_seed,
    _conditional_draw_count,
    _conditional_draw_seed,
    _family_context,
    _fit_source_calibrations,
    _fit_training_references,
)
from .common import (
    iter_unique_batch_indices,
    sensor_protocol_from_config,
)
from .fast_lagrangian import (
    family_callable,
    family_execution,
    implementation_binding,
    training_execution,
)
from .fidelity_budget import (
    ExternalPolicy,
    FidelityBudget,
    MeanRiskDifferenceBudget,
    _budget_from_state,
    field_error_sums,
    field_mse,
)
from .gradient_balance import data_only_update
from .gradient_balance import two_objective_update as legacy_two_objective_update
from .model_lifecycle import (
    add_training_aux_state,
    after_optimizer_step,
    evaluation_weight_context,
    load_training_aux_state,
)
from .monitoring import EXHAUSTIVE_SCALE_RECORDING_COLUMNS, TrainingMonitor
from .multitask import FamilyScalarizer, OuterAggregator, modular_objective_update
from .reconstruction_preview import TrainingReconstructionPreview
from .retention import endpoint_retention, post_training_mode
from .rollout import configure_rollout_execution, differentiable_reconstruction, subset_query_batch
from .rollout_contract import verify_rollout_contract
from .run_store import (
    RunStore,
    checkpoint_model_state,
    file_sha256,
    load_model_state_strict,
    load_project_checkpoint,
)
from .source import (
    load_source_model,
    set_trainable_scope,
    source_checkpoint_path,
    source_hashes,
)
from .source_calibration import (
    calibration_config,
    load_fidelity_components,
    train_split_record,
)
from .source_calibration import (
    fidelity_components as source_fidelity_components,
)
from .spatial_observation import (
    SpatialObservation,
    native_rollout,
    periodic_design,
    resolve_spatial_config,
)
from .topology_constraints import (
    ComponentConstrainedAdam,
    RegularizedTopologyAdam,
    calibrated_score,
    constraint_settings,
    fidelity_components,
    leaf_components,
    make_calibration,
    optimizer_source_digest,
    optimizer_source_snapshot,
    regularized_fidelity_loss,
    restore_constraint_audit,
    scalar_values,
    topology_constraint_components,
)
from .topology_selection import fidelity_eligibility, topology_selection_report
from .update_budget import (
    post_training_steps_per_epoch,
    random_epoch_batch_sizes,
    resolve_external_policy_settings,
    sample_exposure,
)


def _warmup_updates(optimization: Mapping[str, Any], steps_per_epoch: int | None = None) -> float:
    warmup = optimization["lr_warmup"]
    if "epochs" in warmup and "updates" in warmup:
        raise ValueError("optimization.lr_warmup cannot define both epochs and updates")
    if "epochs" in warmup:
        if steps_per_epoch is None or steps_per_epoch < 1:
            raise ValueError("epoch warmup requires resolved steps_per_epoch")
        return float(warmup["epochs"]) * steps_per_epoch
    return int(warmup["updates"])


def _scheduled_model_lr(optimization: Mapping[str, Any], completed_updates: int, steps_per_epoch: int | None = None) -> float | None:
    """Return the opt-in model LR for the next update, using restored global count."""
    warmup = optimization.get("lr_warmup", {})
    if not warmup.get("enabled", False):
        return None
    base_lr = float(optimization.get("lr", 5e-5))
    duration = _warmup_updates(optimization, steps_per_epoch)
    # Historical update schedules reached their endpoint on the final indexed
    # update. Epoch schedules use elapsed fractional reporting epochs.
    last_warmup_index = duration if "epochs" in warmup else duration - 1
    if completed_updates >= last_warmup_index:
        return base_lr
    start_lr = float(warmup["start_lr"])
    return start_lr + (base_lr - start_lr) * completed_updates / last_warmup_index


def _configure_persistence_workers(config: Mapping[str, Any]) -> None:
    """Parallelize independent GUDHI pairings without changing their results.

    Keep this execution setting outside the versioned persistence definition so
    an existing run can resume after changing only the worker count. An explicit
    environment setting remains authoritative.
    """
    topology = config.get("coherence", {}).get("families", {}).get("topology", {})
    if topology.get("enabled") and topology.get("strategy") == "cubical_persistence":
        os.environ.setdefault("PHYCOFLOW_TOPOLOGY_WORKERS", str(min(4, os.cpu_count() or 1)))


def _slice_batch(batch: ObservationBatch, count: int) -> ObservationBatch:
    count = min(int(count), batch.obs_coords.shape[0])
    metadata = dict(batch.metadata)
    if isinstance(metadata.get("query_indices"), torch.Tensor):
        metadata["query_indices"] = metadata["query_indices"][:count]
    context = metadata.get("sample_context")
    if isinstance(context, dict):
        context = dict(context)
        for key, value in context.items():
            if isinstance(value, torch.Tensor) and value.shape[0] == batch.obs_coords.shape[0]:
                context[key] = value[:count]
            elif isinstance(value, dict):
                context[key] = {
                    name: (
                        item[:count]
                        if isinstance(item, torch.Tensor)
                        and item.shape[0] == batch.obs_coords.shape[0]
                        else item
                    )
                    for name, item in value.items()
                }
        metadata["sample_context"] = context
    return ObservationBatch(
        obs_coords=batch.obs_coords[:count],
        obs_values=batch.obs_values[:count],
        obs_field_ids=batch.obs_field_ids[:count],
        obs_valid_mask=batch.obs_valid_mask[:count],
        query_coords=batch.query_coords[:count],
        query_valid_mask=batch.query_valid_mask[:count],
        target_fields=None if batch.target_fields is None else batch.target_fields[:count],
        sample_ids=batch.sample_ids[:count],
        obs_indices=None if batch.obs_indices is None else batch.obs_indices[:count],
        logical_shapes=batch.logical_shapes[:count],
        metadata=metadata,
    )


def _without_target(batch: ObservationBatch) -> ObservationBatch:
    return ObservationBatch(
        obs_coords=batch.obs_coords,
        obs_values=batch.obs_values,
        obs_field_ids=batch.obs_field_ids,
        obs_valid_mask=batch.obs_valid_mask,
        query_coords=batch.query_coords,
        query_valid_mask=batch.query_valid_mask,
        target_fields=None,
        sample_ids=batch.sample_ids,
        obs_indices=batch.obs_indices,
        logical_shapes=batch.logical_shapes,
        metadata=batch.metadata,
    )


def _gather_prediction(
    prediction: torch.Tensor,
    source_batch: ObservationBatch,
    selected_batch: ObservationBatch,
) -> torch.Tensor:
    """Gather common comparison points from a complete structured prediction."""
    source_ids = source_batch.metadata.get("query_indices")
    selected_ids = selected_batch.metadata.get("query_indices")
    if not isinstance(source_ids, torch.Tensor) or not isinstance(selected_ids, torch.Tensor):
        raise TypeError("structured comparison requires serialized query indices")
    if prediction.shape[1] != source_ids.shape[1]:
        raise ValueError("structured prediction does not align with the complete query grid")
    # Common native order needs neither a per-condition sort nor a lookup table.
    if (torch.equal(source_ids, torch.arange(source_ids.size(1), device=source_ids.device).expand_as(source_ids))
            and bool(((selected_ids >= 0) & (selected_ids < source_ids.size(1))).all())):
        return prediction.gather(1, selected_ids.to(prediction.device)[..., None].expand(-1, -1, prediction.size(-1)))
    gathered = []
    for batch_index in range(prediction.shape[0]):
        valid_source = source_ids[batch_index] >= 0
        valid_selected = selected_ids[batch_index] >= 0
        ids = source_ids[batch_index, valid_source]
        requested = selected_ids[batch_index, valid_selected]
        if ids.numel() != torch.unique(ids).numel():
            raise ValueError("source query indices must be unique")
        lookup = torch.full(
            (int(ids.max().item()) + 1,),
            -1,
            device=prediction.device,
            dtype=torch.long,
        )
        lookup[ids.to(prediction.device)] = torch.arange(ids.numel(), device=prediction.device)
        requested = requested.to(prediction.device)
        if torch.any(requested >= lookup.numel()):
            raise ValueError("selected query index is absent from structured prediction")
        if torch.any(lookup[requested] < 0):
            raise ValueError("selected query index is absent from structured prediction")
        gathered.append(prediction[batch_index, lookup[requested]])
    if len({item.shape[0] for item in gathered}) != 1:
        raise ValueError("comparison query counts must agree within a batch")
    return torch.stack(gathered)


def _requires_fixed_geometry(family) -> bool:
    return any(component.required_geometry != "none" for component in family.spec.components)


def _validate_reference_geometry(
    family_name: str,
    family,
    bank: ReferenceBank,
    query_ids: torch.Tensor | None,
    *,
    bank_rows: list[int],
) -> None:
    if not _requires_fixed_geometry(family):
        return
    if query_ids is None:
        raise TypeError(f"{family_name} requires serialized query indices")
    expected = bank.point_indices[bank_rows]
    if not torch.equal(expected, query_ids.detach().cpu()):
        raise ValueError(f"{family_name} training references do not share prediction geometry")


def _coherence_batches(model, complete, config, generator):
    """Keep rectangular storage only for models requiring it. Preserve native sensor IDs."""
    measure = config.get("dataset", {}).get("physical_measure")
    if isinstance(measure, Mapping) and measure.get("provider") == "structured_domain":
        weights = batch_measure_context(complete)["generated_weights"]
        sites = (weights[0] > 0).nonzero().flatten()
        selected = subset_query_batch(complete, len(sites), generator=generator, indices=sites)
        if model.capabilities.structured_grid_required:
            # All storage slots belong to the model. Only the compact batch
            # participates in field and SSS measurements.
            complete.query_valid_mask = torch.ones_like(complete.query_valid_mask)
        else:
            complete = selected
        return complete, selected
    return complete, _selected_coherence_batch(model, complete, config, generator=generator)


def _selected_coherence_batch(model, batch, config, *, generator):
    """Select field-risk and historical coherence queries independently of native SSS."""
    compute = config["coherence"]["compute_budget"]
    count = fidelity_point_count(config)
    if native_prefit(config) and count == batch.query_coords.shape[1]:
        return batch
    indices = None
    if native_rollout(model, config) and compute.get("query_policy") == "fixed_shared":
        indices = fixed_query_indices(batch.query_coords.shape[1], count, seed=_coherence_query_seed(config))
    if indices is None and "prefit" in config["coherence"]:
        # A fidelity draw must not advance the native member rollout stream.
        generator = torch.Generator(device=batch.query_coords.device).set_state(generator.get_state())
    return subset_query_batch(batch, count, generator=generator, indices=indices)


def _rollout_coherence_members(
    model, model_batch, complete, selected, config, generator, draw_count, *, rollout_seed, step_observers=None,
):
    """Generate the selected members and retain reusable native-grid endpoints."""
    members, native_members = [], []
    native = native_rollout(model, config)
    scalable = config.get("coherence", {}).get("scalable_anchored_coherence", {})
    reuse_native = not model.training and (
        not torch.is_grad_enabled() or getattr(model, "rollout_native_endpoint_reuse", False)
    )
    keep_native = native and (scalable.get("scale_objective") == "increment" or reuse_native)
    for draw in range(draw_count):
        member_generator = generator if draw == 0 else torch.Generator(
            device=model_batch.query_coords.device
        ).manual_seed(_conditional_draw_seed(rollout_seed, draw))
        observation = {"step_observer": step_observers[draw]} if step_observers is not None else {}
        with torch.autograd.profiler.record_function("endpoint_forward"):
            value = differentiable_reconstruction(
                model, model_batch, steps=int(config["rollout"]["steps"]),
                solver=config["rollout"]["solver"], generator=member_generator,
                observation_config=dict(config["observation_consistency"]),
                **observation,
            )
        if keep_native:
            native_members.append(value)
        if native and complete is not selected:
            value = _gather_prediction(value, complete, selected)
        members.append(value)
    return tuple(members), tuple(native_members)


def _coherence_objective(
    model,
    batch: ObservationBatch,
    family,
    bank: ReferenceBank | Mapping[str, ReferenceBank | None] | None,
    config: Mapping[str, Any],
    *,
    step: int,
    generator: torch.Generator,
    family_scales: Mapping[str, float] | None = None,
    retention_losses: dict[str, torch.Tensor] | None = None,
    source_anchor_model=None,
    step_context: dict | None = None,
    family_losses: dict[str, torch.Tensor] | None = None,
    endpoint_context: dict | None = None,
    execution: Mapping[str, Any] | None = None,
    scalable_runtime=None,
    scalable_probe=True,
    endpoint_boundary=None,
) -> tuple[FamilyResult, tuple[str, ...]]:
    compute = config["coherence"]["compute_budget"]
    selected = _slice_batch(batch, int(compute["batch_size"]))
    complete = selected
    complete, selected = _coherence_batches(model, complete, config, generator)
    if not bool(selected.query_valid_mask.all()):
        raise ValueError("coherence requires every selected query_valid_mask entry to be true")
    # Dense targets are reference payloads only. They never enter a coherence
    # rollout, including explicitly paired-supervised structural losses.
    model_batch = complete if native_rollout(model, config) else selected
    model_batch = _without_target(model_batch)
    initial_generator_state = generator.get_state()
    families = dict(family) if isinstance(family, Mapping) else {family.family_name: family}
    active_families = {
        name: module for name, module in families.items() if family_execution(execution, name)[0]
    }
    draw_count = (
        (1 if not model.capabilities.generative else _conditional_draw_count(families))
        if scalable_runtime is not None else _conditional_draw_count(active_families)
    )
    # Prepared inputs live on this action only, alongside the paired SOURCE payload.
    acceleration = config.get("optimization", {}).get("rollout_execution", {}).get("acceleration", "auto")
    prepare = getattr(model, "prepare_paired_rollout", None)
    paired = None
    if (acceleration != "reference" and prepare is not None and source_anchor_model is not None
            and endpoint_context is not None and complete is selected and not model.training
            and endpoint_boundary is not None
            and getattr(scalable_runtime, "increment_observer", None) is not None):
        paired = prepare(
            model_batch, config, draws=draw_count, generator=generator,
            member_seed=_conditional_draw_seed, boundary=endpoint_boundary,
        )
    if paired is None:
        # SOURCE calibration also requests endpoints but never runs a paired update.
        if acceleration == "accelerated" and endpoint_context is not None and torch.is_grad_enabled():
            raise ValueError("accelerated rollout requires a supported paired full-domain profile")
        members, native_members = _rollout_coherence_members(
            model, model_batch, complete, selected, config, generator, draw_count,
            rollout_seed=generator.initial_seed(),
        )
    else:
        members = native_members = paired(model)
        endpoint_context["paired_rollout"] = paired
    prediction, *conditional_draws = members
    live_probe_endpoints = None
    increment_members = None
    if getattr(scalable_runtime, "increment_observer", None) is not None:
        # A single native leaf per member supplies every family and field risk.
        # Historical unmarked runs keep selected State and Shape support.
        ids = complete.metadata["query_indices"]
        spatial = getattr(scalable_runtime, "spatial", None)
        expected = torch.arange(ids.shape[1], device=ids.device)
        if spatial is not None and spatial.structured:
            valid = spatial.design.full().sites.to(ids.device)
            if not torch.equal(selected.metadata["query_indices"], valid.expand(ids.size(0), -1)):
                raise ValueError("structured query IDs differ from the frozen physical support")
            if complete is selected:
                expected = valid
        if (not native_members or not complete.query_valid_mask.all()
                or not torch.equal(ids, expected.expand_as(ids))):
            raise ValueError("increment Scale requires ordered, complete native-grid endpoints")
        increment_members = native_members
    if endpoint_boundary is not None:
        live_probe_endpoints = (prediction, *conditional_draws)
        if increment_members is None:
            prediction = endpoint_boundary.leaf(prediction)
            conditional_draws = [endpoint_boundary.leaf(value) for value in conditional_draws]
        else:
            increment_members = tuple(endpoint_boundary.leaf(value) for value in native_members)
            if complete is selected:
                prediction, *conditional_draws = increment_members
            else:
                index = selected.metadata["query_indices"].to(prediction.device)
                prediction, *conditional_draws = [
                    torch.gather(value, 1, index[..., None].expand(-1, -1, value.size(-1)))
                    for value in increment_members
                ]
    if endpoint_context is not None:
        # Payload only: unlike the legacy component-controller context, this
        # never reconstructs a teacher or evaluates the live model again.
        endpoint_context.update(
            prediction=prediction,
            target=selected.target_fields,
            mask=selected.query_valid_mask,
            measure=batch_measure_context(selected),
            members=(prediction, *conditional_draws),
            query_indices=selected.metadata.get("query_indices"),
            coupling_selected_batch=selected,
            rollout_generator_state_sha256=hashlib.sha256(initial_generator_state.cpu().numpy().tobytes()).hexdigest(),
            rollout_generator_state=initial_generator_state.clone(),
            rollout_model_batch=model_batch,
            rollout_complete_batch=complete,
        )
        if native_members:
            # Same invocation, observations and genuine member streams. Retain
            # the live native tensors so field feedback can gather its other
            # sites without another complete structured-model rollout.
            endpoint_context["native_members"] = tuple(native_members)
    if step_context is not None:

        def reconstruct(candidate, selected=selected):
            candidate_generator = torch.Generator(device=prediction.device)
            candidate_generator.set_state(initial_generator_state)
            value = differentiable_reconstruction(
                candidate,
                model_batch,
                steps=int(config["rollout"]["steps"]),
                solver=config["rollout"]["solver"],
                generator=candidate_generator,
                observation_config=dict(config["observation_consistency"]),
            )
            return (
                _gather_prediction(value, complete, selected)
                if native_rollout(model, config)
                else value
            )

        with torch.no_grad():
            source_prediction = reconstruct(source_anchor_model)
        step_context.update(
            prediction=prediction,
            reference=selected.target_fields,
            coordinates=selected.query_coords,
            reconstruct=reconstruct,
            source_prediction=source_prediction,
            persistence_cache={},
        )
    if retention_losses is not None:
        settings = config.get("objectives", {})
        for name in ("endpoint", "source_anchor"):
            term = settings.get(name, {})
            if not term.get("enabled", False):
                continue
            if selected.target_fields is None:
                raise ValueError("endpoint retention requires dense training targets")
            target = selected.target_fields
            if name == "source_anchor":
                if source_anchor_model is None:
                    raise ValueError("source_anchor requires the frozen source model")
                anchor_generator = torch.Generator(device=prediction.device)
                anchor_generator.set_state(initial_generator_state)
                with torch.no_grad():
                    target = differentiable_reconstruction(
                        source_anchor_model,
                        model_batch,
                        steps=int(config["rollout"]["steps"]),
                        solver=config["rollout"]["solver"],
                        generator=anchor_generator,
                        observation_config=dict(config["observation_consistency"]),
                    )
                if native_rollout(model, config):
                    target = _gather_prediction(target, complete, selected)
            retention_losses[name] = endpoint_retention(
                prediction,
                target,
                scale_reference=selected.target_fields,
                variance_floor=float(term.get("variance_floor", 1e-8)),
            )
    if getattr(scalable_runtime, "spatial", None) is not None and not scalable_runtime.spatial.structured:
        # All three observers and calibration probes start from the same state.
        selected = complete
        prediction, *conditional_draws = increment_members
        if endpoint_boundary is not None:
            live_probe_endpoints = native_members
    banks = dict(bank) if isinstance(bank, Mapping) else {name: bank for name in families}
    component_results = {}
    family_results: dict[str, FamilyResult] = {}
    reference_ids_all: list[str] = []
    scalar_loss = prediction.sum() * 0.0
    per_sample_parts = []
    for family_name, family_module in families.items():
        included, probability, within = family_execution(execution, family_name)
        if not included:
            continue
        family_bank = banks.get(family_name)
        if family_module.target_use == "paired_supervised":
            if selected.target_fields is None:
                raise ValueError("paired_supervised coherence requires the dense training target")
            reference, reference_ids = selected.target_fields, selected.sample_ids
        else:
            if family_bank is None:
                raise ValueError(
                    f"training_reference coherence family {family_name} requires a reference bank"
                )
            bank_rows = family_bank.selection_indices(
                prediction.shape[0],
                step=step,
                current_sample_ids=selected.sample_ids,
                strict_distinct=True,
            )
            reference, reference_ids = family_bank.select(
                prediction.shape[0],
                step=step,
                device=prediction.device,
                dtype=prediction.dtype,
                current_sample_ids=selected.sample_ids,
                strict_distinct=True,
            )
            if reference.shape[1] != prediction.shape[1]:
                raise ValueError("reference-bank and coherence point counts differ")
            query_ids = selected.metadata.get("query_indices")
            _validate_reference_geometry(
                family_name,
                family_module,
                family_bank,
                query_ids if isinstance(query_ids, torch.Tensor) else None,
                bank_rows=bank_rows,
            )
        family_call = family_callable(family_module, within)
        call_context = _family_context(
            family_module,
            {
                "sample_ids": selected.sample_ids,
                "reference_ids": reference_ids,
                **batch_measure_context(selected),
                **(
                    {"persistence_cache": step_context["persistence_cache"]}
                    if step_context is not None
                    else {}
                ),
            },
            conditional_draws,
        )
        if scalable_runtime is not None:
            # Scalable families score the same genuine endpoint population,
            # even when one legacy family advertises fewer conditional draws.
            call_context["conditional_draws"] = tuple(conditional_draws)
        with torch.autograd.profiler.record_function("descriptor_forward_" + family_name):
            if scalable_runtime is None:
                result = family_call(
                    prediction, reference, coordinates=selected.query_coords, context=call_context
                )
            else:
                native_scale = (family_name == "multiscale_spectrum" and increment_members is not None
                                and getattr(scalable_runtime, "spatial", None) is None)
                if native_scale:
                    call_context["conditional_draws"] = increment_members[1:]
                result = scalable_runtime.score_family(
                    family_name,
                    family_module,
                    increment_members[0] if native_scale else prediction,
                    complete.target_fields if native_scale else reference,
                    coordinates=complete.query_coords if native_scale else selected.query_coords,
                    context=call_context,
                )
        family_results[family_name] = result
        inclusion_scale = 1.0 / probability
        if family_losses is not None:
            family_losses[family_name] = inclusion_scale * result.scalar_loss
        component_results.update(result.component_results)
        weight = float(getattr(family_module, "family_weight", 1.0))
        calibration_scale = float((family_scales or {}).get(family_name, 1.0))
        scalar_loss = (
            scalar_loss + weight * calibration_scale * inclusion_scale * result.scalar_loss
        )
        if result.per_sample_cost is not None:
            per_sample_parts.append(
                weight * calibration_scale * inclusion_scale * result.per_sample_cost
            )
        reference_ids_all.extend(reference_ids)
    if scalable_runtime is not None and scalable_probe:
        probe_context = _family_context(
            next(iter(families.values())),
            {
                "sample_ids": selected.sample_ids,
                "query_indices": selected.metadata.get("query_indices"),
                **batch_measure_context(selected),
            },
            conditional_draws,
        )
        probe_context["conditional_draws"] = tuple(conditional_draws)
        scalable_runtime.prepare_probe(
            model, prediction, selected.target_fields, selected.query_coords, probe_context,
            live_endpoints=live_probe_endpoints,
            replay_boundary=endpoint_boundary if getattr(endpoint_boundary, "parameter_rows", None) is not None else None,
        )
    per_sample = (
        torch.stack(per_sample_parts).sum(dim=0) if len(per_sample_parts) == len(families) else None
    )
    combined = FamilyResult(
        component_results=component_results,
        per_sample_cost=per_sample,
        scalar_loss=scalar_loss,
        diagnostics={
            "family": "combined" if len(families) > 1 else next(iter(families)),
            "families": {
                name: {
                    "weight": float(getattr(families[name], "family_weight", 1.0)),
                    "calibration_scale": float((family_scales or {}).get(name, 1.0)),
                    "family_inclusion_probability": family_execution(execution, name)[1],
                    "scalar_loss": result.scalar_loss.detach(),
                    "weighted_contribution": (
                        float(getattr(families[name], "family_weight", 1.0))
                        * float((family_scales or {}).get(name, 1.0))
                        / family_execution(execution, name)[1]
                        * result.scalar_loss.detach()
                    ),
                    **result.diagnostics,
                }
                for name, result in family_results.items()
            },
        },
    )
    return combined, tuple(dict.fromkeys(reference_ids_all))


def _calibrate_topology_components(
    model, train_dataset, families, banks, config, device, source_hash
):
    settings = constraint_settings(config)
    calibration_seed = int(config["runtime"].get("seed", 42)) + 700_019
    torch_rng, python_rng, numpy_rng = (
        torch.get_rng_state(),
        random.getstate(),
        np.random.get_state(),
    )
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
    source = None
    records = []
    try:
        indices = iter_unique_batch_indices(
            len(train_dataset),
            settings["calibration_batches"],
            int(config["optimization"]["batch_size"]),
            generator=torch.Generator().manual_seed(calibration_seed),
        )
        source = build_training_batch_source(
            train_dataset,
            indices,
            config,
            query_points=None
            if native_rollout(model, config)
            else fidelity_point_count(config),
            device=device,
            start_step=0,
        )
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(source):
                result, ids = _coherence_objective(
                    model,
                    batch,
                    families,
                    banks,
                    config,
                    step=i,
                    generator=torch.Generator(device=device).manual_seed(calibration_seed + i),
                )
                records.append(
                    {
                        "sample_ids": list(ids),
                        "raw_total": float(result.scalar_loss),
                        "components": {k: float(v) for k, v in leaf_components(result).items()},
                    }
                )
        return make_calibration(
            records,
            floor=settings["scale_floor"],
            weights=families["topology"].spatial_objective.weights,
            source_hash=source_hash,
            objective_weight=float(config["objectives"]["coherence"]["weight"]),
        )
    finally:
        if source is not None:
            source.close()
        torch.set_rng_state(torch_rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _constrained_topology_update(controller, result, context, family, config, field_names):
    calibration = family.component_calibration
    settings = constraint_settings(config)
    components = leaf_components(result)
    score = calibrated_score(components, calibration)
    constraints = topology_constraint_components(result, settings["topology_reduction"])
    topology_constraint_count = len(constraints)
    bounds = scalar_values(constraints)
    tolerances = {
        name: settings["numerical_tolerance"] * calibration["scales"][name.rsplit("#", 1)[0]]
        for name in constraints
    }
    fidelity_settings = {
        **settings,
        "max_relative_field_mse_increase": config["posttrain_fidelity"][
            "max_relative_field_mse_increase"
        ],
    }
    fidelity, fidelity_bounds = fidelity_components(
        context["prediction"],
        context["reference"],
        context["source_prediction"],
        field_names,
        fidelity_settings,
    )
    constraints.update(fidelity)
    bounds.update(fidelity_bounds)
    tolerances.update({name: settings["fidelity_numerical_tolerance"] for name in fidelity})

    def evaluate(candidate):
        # Match the baseline's attention/rollout kernels. No-grad inference can
        # select different fused kernels; a tiny bias matters to tight guards.
        # Detach immediately: only the live baseline needs backward passes.
        with torch.enable_grad():
            prediction = context["reconstruct"](candidate).detach()
        candidate_result = family(
            prediction,
            context["reference"],
            coordinates=context["coordinates"],
            context={"persistence_cache": context["persistence_cache"]},
        )
        candidate_components = leaf_components(candidate_result)
        candidate_fidelity, _ = fidelity_components(
            prediction,
            context["reference"],
            context["source_prediction"],
            field_names,
            fidelity_settings,
        )
        candidate_topology = topology_constraint_components(
            candidate_result, settings["topology_reduction"]
        )
        return {**candidate_topology, **candidate_fidelity}, calibrated_score(
            candidate_components, calibration
        )

    endpoint_loss = torch.stack(
        [v for k, v in fidelity.items() if k.startswith("fidelity.endpoint.")]
    ).mean()
    regularized = config["optimization"].get("gradient_balance") == "topology_regularized"
    proposal_loss = endpoint_loss if settings["proposal_objective"] == "endpoint" else None
    penalty = None
    if regularized:
        # Fixed calibration defines units; no batch-dependent loss rescaling.
        source_scale = sum(
            calibration["scales"][name] * calibration["coefficients"][name]
            for name in calibration["scales"]
        )
        penalty = (
            source_scale
            * settings["fidelity_penalty_weight"]
            * regularized_fidelity_loss(fidelity, fidelity_bounds, settings)
        )
        proposal_loss = score + penalty
    report = controller.step(
        score,
        constraints,
        bounds,
        tolerances,
        evaluate,
        grad_clip=config["optimization"].get("grad_clip"),
        proposal_loss=proposal_loss,
    )
    report["proposal_objective"] = (
        "topology_with_fidelity_regularization" if regularized else settings["proposal_objective"]
    )
    if penalty is not None:
        report["fidelity_penalty_before"] = float(penalty.detach())
    report["topology_reduction"] = settings["topology_reduction"]
    report["topology_constraint_count"] = topology_constraint_count
    report["fidelity_constraint_count"] = len(fidelity)
    report["constraint_batch_size"] = int(context["prediction"].shape[0])
    report["endpoint_nmse_before"] = float(
        torch.stack(
            [v.detach() for k, v in fidelity.items() if k.startswith("fidelity.endpoint.")]
        ).mean()
    )
    report["source_anchor_nmse_before"] = float(
        torch.stack(
            [v.detach() for k, v in fidelity.items() if k.startswith("fidelity.anchor.")]
        ).mean()
    )
    return report


def _component_scalars(result: FamilyResult) -> dict[str, float]:
    return {
        path: float(component.scalar_loss.detach().cpu())
        for path, component in result.component_results.items()
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        return float(tensor) if tensor.ndim == 0 else tensor.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _component_reports(family, result: FamilyResult) -> dict[str, dict[str, Any]]:
    reported = result.diagnostics.get("components", {})
    output = {}
    for path, component in result.component_results.items():
        if component.diagnostics.get("evaluation_only", False):
            inner_weight = 0.0
        elif path in reported:
            inner_weight = float(reported[path]["weight"])
        else:
            matches = [
                float(weight)
                for key, weight in getattr(family, "component_weights", {}).items()
                if f".{key}." in f".{path}." or path.startswith(f"{family.family_name}.{key}.")
            ]
            inner_weight = matches[0] if len(matches) == 1 else 1.0
        raw = float(component.scalar_loss.detach().cpu())
        output[path] = {
            "raw_scalar": raw,
            "inner_weight": inner_weight,
            "weighted_contribution": inner_weight * raw,
            "diagnostics": _json_safe(component.diagnostics),
        }
    return output


def _family_scalar_report(result: FamilyResult) -> dict[str, float]:
    payload: dict[str, float] = {}
    for name, diagnostics in result.diagnostics.get("families", {}).items():
        raw = float(diagnostics["scalar_loss"])
        scale = float(diagnostics.get("calibration_scale", 1.0))
        outer = float(diagnostics.get("weight", 1.0))
        payload[f"coherence_family/{name}/raw"] = raw
        payload[f"coherence_family/{name}/outer_weight"] = outer
        payload[f"coherence_family/{name}/calibration_scale"] = scale
        probability = float(diagnostics.get("family_inclusion_probability", 1.0))
        payload[f"coherence_family/{name}/weighted_contribution"] = (
            outer * scale * raw / probability
        )
    return payload


def _component_history_report(
    result: FamilyResult, families: Mapping[str, Any] | None = None
) -> dict[str, float]:
    """Return generic raw and additive component metrics for history rendering."""
    payload: dict[str, float] = {}
    family_diagnostics_by_name = result.diagnostics.get("families", {})
    paths = set(result.component_results)
    paths.update(
        path
        for diagnostics in family_diagnostics_by_name.values()
        for path, component in diagnostics.get("components", {}).items()
        if component.get("executed", component.get("raw_scalar_loss") is not None)
    )
    for path in sorted(paths):
        family_name = path.split(".", 1)[0]
        family_diagnostics = family_diagnostics_by_name.get(family_name, {})
        outer = float(family_diagnostics.get("weight", 1.0))
        outer /= float(family_diagnostics.get("family_inclusion_probability", 1.0))
        calibration = float(family_diagnostics.get("calibration_scale", 1.0))
        diagnostics = family_diagnostics.get("components", {}).get(path, {})
        raw_value = diagnostics.get("raw_scalar_loss")
        if raw_value is None and path in result.component_results:
            raw_value = float(result.component_results[path].scalar_loss.detach().cpu())
        if raw_value is None:
            continue
        term = result.component_results.get(path)
        if term is not None and term.diagnostics.get("evaluation_only", False):
            inner = 0.0
        elif "weight" in diagnostics:
            inner = float(diagnostics["weight"])
        else:
            family = (families or {}).get(family_name)
            matches = [
                float(weight)
                for key, weight in getattr(family, "component_weights", {}).items()
                if f".{key}." in f".{path}." or path.startswith(f"{family_name}.{key}.")
            ]
            inner = matches[0] if len(matches) == 1 else 1.0
        component = str(path).removeprefix(f"{family_name}.")
        raw = float(raw_value)
        prefix = f"coherence_component/{family_name}/{component}"
        payload[f"{prefix}/raw"] = raw
        payload[f"{prefix}/weighted_contribution"] = raw * inner * outer * calibration
        payload[f"{prefix}/inner_weight"] = inner
        payload[f"{prefix}/outer_weight"] = outer
        payload[f"{prefix}/calibration_scale"] = calibration
    return payload


def _query_digest(query_ids: torch.Tensor) -> str:
    payload = query_ids.detach().to(device="cpu", dtype=torch.long).contiguous().numpy()
    return hashlib.sha256(payload.tobytes()).hexdigest()


def _median_nested_cosines(records: list[Mapping[str, Any]], key: str) -> dict[str, Any]:
    first = records[0][key]
    if key == "data_family_cosines":
        return {
            name: float(statistics.median(record[key][name] for record in records))
            for name in first
        }
    return {
        left: {
            right: float(statistics.median(record[key][left][right] for record in records))
            for right in first[left]
        }
        for left in first
    }


def _calibrate_family_balance(
    model,
    train_dataset: FieldDataset,
    families: Mapping[str, Any],
    banks: Mapping[str, ReferenceBank | None],
    config: Mapping[str, Any],
    *,
    device: torch.device,
    source_hashes_before: Mapping[str, str],
) -> dict[str, Any]:
    """Calibrate fixed family scales at the untouched source checkpoint."""
    settings = dict(config["coherence"].get("family_balance", {}))
    external = bool(config["optimization"].get("multitask", {}).get("external_policy"))
    mode = str(settings.get("mode", "none"))
    if mode == "none":
        return {
            "version": 1,
            "mode": mode,
            "settings": settings,
            "source_checkpoint_sha256": source_hashes_before["checkpoint"],
            "weight_identity": "live_training_weights",
            "resolved_scales": {name: 1.0 for name in families},
            "outer_weights": {
                name: float(getattr(family, "family_weight", 1.0))
                for name, family in families.items()
            },
            "calibration_batches": [],
        }
    if mode != "initial_grad_norm":
        raise ValueError(f"unsupported family balance mode: {mode}")

    count = int(settings.get("calibration_batches", 2))
    calibration_seed = int(settings.get("seed", config["runtime"].get("seed", 42) + 700_001))
    batch_size = int(config["optimization"].get("batch_size", 1))
    index_generator = torch.Generator(device="cpu").manual_seed(calibration_seed)
    sampled_indices = iter_unique_batch_indices(
        len(train_dataset), count, batch_size, generator=index_generator
    )
    query_points = (
        None
        if native_rollout(model, config)
        else fidelity_point_count(config)
    )
    batch_source = build_training_batch_source(
        train_dataset,
        sampled_indices,
        config,
        query_points=query_points,
        device=device,
        start_step=0,
    )
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("family calibration selected no trainable parameters")
    epsilon = float(settings.get("epsilon", 1.0e-12))
    batch_records: list[dict[str, Any]] = []
    started = perf_counter()
    peak_before = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    torch_cpu_rng = torch.get_rng_state()
    torch_cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    try:
        post_training_mode(model, config)
        for batch_index, batch in enumerate(batch_source):
            data_loss = None if external else model.training_loss(batch).total
            data_gradients = None if external else loss_gradients(data_loss, parameters)
            family_gradients = {}
            family_losses = {}
            rollout_seed = calibration_seed + 1_000_003 + batch_index
            for name, family in families.items():
                result, _ = _coherence_objective(
                    model,
                    batch,
                    {name: family},
                    {name: banks[name]},
                    config,
                    step=batch_index,
                    generator=torch.Generator(device=device).manual_seed(rollout_seed),
                )
                outer_weight = float(getattr(family, "family_weight", 1.0))
                raw_loss = result.scalar_loss / outer_weight
                family_losses[name] = float(raw_loss.detach())
                family_gradients[name] = loss_gradients(raw_loss, parameters)
            if external:
                diagnostics = {
                    "native_data_gradient_norm": None,
                    "data_family_cosines": {},
                    "family_gradient_norms": {
                        name: gradient_norm(value) for name, value in family_gradients.items()
                    },
                    "family_family_cosines": {
                        left: {
                            right: 1.0
                            if left == right
                            else gradient_cosine(
                                family_gradients[left], family_gradients[right], epsilon=epsilon
                            )
                            for right in families
                        }
                        for left in families
                    },
                }
            else:
                diagnostics = gradient_diagnostics(
                    data_gradients, family_gradients, epsilon=epsilon
                )
            selected = subset_query_batch(
                _slice_batch(batch, int(config["coherence"]["compute_budget"]["batch_size"])),
                fidelity_point_count(config),
                generator=torch.Generator(device=device).manual_seed(rollout_seed),
            )
            query_ids = selected.metadata.get("query_indices")
            if not isinstance(query_ids, torch.Tensor):
                raise TypeError("family calibration requires serialized query indices")
            batch_records.append(
                {
                    "batch": batch_index,
                    "sample_ids": list(selected.sample_ids),
                    "query_digest": _query_digest(query_ids),
                    "native_data_loss": None if external else float(data_loss.detach()),
                    "family_losses": family_losses,
                    **diagnostics,
                }
            )
    finally:
        batch_source.close()
        torch.set_rng_state(torch_cpu_rng)
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(torch_cuda_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    aggregate_norms, scales = resolve_family_scales(
        [record["family_gradient_norms"] for record in batch_records], settings
    )
    aggregate_losses = {
        name: float(statistics.median(record["family_losses"][name] for record in batch_records))
        for name in families
    }
    outer_weights = {
        name: float(getattr(family, "family_weight", 1.0)) for name, family in families.items()
    }
    peak_after = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    reference_norm = float(statistics.median(aggregate_norms.values()))
    epsilon = float(settings.get("epsilon", 1.0e-12))
    unclipped_scales = {
        name: reference_norm / max(norm, epsilon) for name, norm in aggregate_norms.items()
    }
    clipped_families = [
        name
        for name in families
        if not math.isclose(scales[name], unclipped_scales[name], rel_tol=1.0e-12)
    ]
    return {
        "version": 1,
        "mode": mode,
        "settings": settings,
        "source_checkpoint_sha256": source_hashes_before["checkpoint"],
        "weight_identity": "live_training_weights",
        "configured_evaluation_weight_identity": (
            "ema"
            if getattr(model, "_ema", None) is not None and getattr(model, "_ema_eval", False)
            else "live"
        ),
        "sample_ids": [record["sample_ids"] for record in batch_records],
        "query_digests": [record["query_digest"] for record in batch_records],
        "source_family_losses": aggregate_losses,
        "raw_family_gradient_norms": aggregate_norms,
        "resolved_scales": scales,
        "unclipped_scales": unclipped_scales,
        "clipped_families": clipped_families,
        "outer_weights": outer_weights,
        "effective_weighted_gradient_norms": {
            name: outer_weights[name] * scales[name] * aggregate_norms[name] for name in families
        },
        "native_data_gradient_norm": None
        if external
        else float(
            statistics.median(record["native_data_gradient_norm"] for record in batch_records)
        ),
        "family_family_cosines": _median_nested_cosines(batch_records, "family_family_cosines"),
        "data_family_cosines": _median_nested_cosines(batch_records, "data_family_cosines"),
        "calibration_seconds": perf_counter() - started,
        "peak_cuda_memory_delta_bytes": max(0, peak_after - peak_before),
        "seeds": {
            "runtime": int(config["runtime"].get("seed", 42)),
            "calibration": calibration_seed,
            "rollout_first": calibration_seed + 1_000_003,
        },
        "calibration_batches": batch_records,
    }


def _bound_family_artifact(family, dataset, config):
    """Keep TRAIN geometry identity on every saved family artifact."""
    query = fixed_query_indices(
        math.prod(dataset.data_spec.logical_shape),
        prefit_point_count(config),
        seed=_coherence_query_seed(config),
    )
    if hasattr(dataset, "domain"):
        query = dataset.valid_sites
    if native_prefit(config) and family.family_name == "multiscale_spectrum":
        # The only fitted Scale artifact is increment_scale.pt. Keep the
        # registered slot explicit so a spectral loader cannot accept it.
        artifact = {"family": family.family_name, "version": "increment_only_v1"}
    else:
        artifact = family.state_artifact()
    artifact["frozen_training_context"] = {
        "dataset_fingerprint": dataset_fingerprint(dataset.path),
        "query_indices_sha256": hashlib.sha256(query.numpy().tobytes()).hexdigest(),
        "normalizer_digest": dataset.normalizer.digest(),
        "field_names": list(dataset.data_spec.field_names),
        "split": "train",
    }
    return artifact


def _physical_endpoint_risk(endpoint, dataset, *, mean_risk=False):
    from ..coherence.physical_risk import physical_ensemble_risks, physical_field_mse

    measure = endpoint.get("measure", {})
    masses = measure.get("generated_weights")
    native = getattr(dataset, "physical_weights", None)
    if masses is None or native is None or not bool(endpoint["mask"].all()):
        raise ValueError("scalable physical fidelity requires valid selected native masses")
    query_count = endpoint["prediction"].shape[-2]
    population = len(dataset.valid_sites) if hasattr(dataset, "domain") else native.numel()
    if query_count > population:
        raise ValueError("selected support exceeds native support")
    full = query_count == population
    members = torch.stack(endpoint.get("members", (endpoint["prediction"],)))
    if mean_risk:
        _, corrected = physical_ensemble_risks(
            members.movedim(0, 1), endpoint["target"], masses,
            total_mass=native.sum(), sampling="full" if full else "without_replacement",
            probabilities=None if full else query_count / population,
        )
        return corrected
    return physical_field_mse(
        members,
        endpoint["target"],
        masses,
        total_mass=native.sum(),
        sampling="full" if full else "without_replacement",
        probabilities=None if full else query_count / population,
    ).mean(dim=0)


def _fit_source_physical_risk(model, dataset, config, device, *, seed, families):
    """Independently fit member fidelity on a reproducible ten-percent TRAIN panel."""
    limit = max(1, math.ceil(0.1 * len(dataset)))
    chosen = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:limit].tolist()
    batch_size = int(config["coherence"]["compute_budget"]["batch_size"])
    indices = [chosen[i:i + batch_size] for i in range(0, limit, batch_size)]
    points = None if native_rollout(model, config) else fidelity_point_count(config)
    source = build_training_batch_source(dataset, indices, config, query_points=points, device=device, start_step=0)
    member_total = mean_total = None
    count = 0
    sample_ids = []
    draw_manifest = []
    member_count = _conditional_draw_count(families) if model.capabilities.generative else 1
    try:
        with torch.no_grad():
            for index, batch in enumerate(source):
                generator = torch.Generator(device=device).manual_seed(seed + 1_000_003 + index)
                complete = _slice_batch(batch, batch_size)
                complete, selected = _coherence_batches(model, complete, config, generator)
                model_batch = _without_target(complete if native_rollout(model, config) else selected)
                initial_generator_state = generator.get_state().clone()
                members = []
                native_members = []
                for j in range(member_count):
                    member_generator = generator if j == 0 else torch.Generator(device=device).manual_seed(_conditional_draw_seed(generator.initial_seed(), j))
                    value = differentiable_reconstruction(model, model_batch, steps=int(config["rollout"]["steps"]), solver=config["rollout"]["solver"], generator=member_generator, observation_config=dict(config["observation_consistency"]))
                    if native_rollout(model, config):
                        if not model.training:
                            native_members.append(value)
                        if complete is not selected:
                            value = _gather_prediction(value, complete, selected)
                    members.append(value)
                endpoint = {"prediction": members[0], "members": tuple(members), "target": selected.target_fields, "mask": selected.query_valid_mask, "measure": batch_measure_context(selected),
                            "coupling_selected_batch": selected, "query_indices": selected.metadata.get("query_indices"),
                            "rollout_generator_state": initial_generator_state}
                if native_members:
                    endpoint.update(native_members=tuple(native_members), rollout_complete_batch=complete)
                fidelity = config["optimization"]["multitask"].get("fidelity_budget", {})
                if fidelity.get("rotating_complement") is not None:
                    from .fidelity_quadrature import rotating_field_risks, stratified_field_risks
                    selected_risk, complement = rotating_field_risks(model, endpoint, dataset, config,
                        absolute_step=index, rollout_seed=seed + 1_000_003 + index,
                        device=device, capture_endpoints=True)
                    def quadrature(metric, members=members, selected=selected,
                                   endpoint=endpoint, complement=complement):
                        return stratified_field_risks(torch.stack(members, dim=1), selected.target_fields,
                            torch.stack(endpoint["complement_members"], dim=1), endpoint["complement_target"],
                            endpoint["query_indices"], complement, dataset.physical_weights, metric=metric)
                    member_risk = selected_risk if fidelity.get("metric") == "physical_member_mse_model_units" else quadrature("member_mse")
                    mean_risk = (None if member_count < 2 else
                        selected_risk if fidelity.get("metric") == "physical_mean_risk_model_units" else quadrature("mean_risk"))
                else:
                    member_risk = _physical_endpoint_risk(endpoint, dataset)
                    mean_risk = _physical_endpoint_risk(endpoint, dataset, mean_risk=True) if member_count >= 2 else None
                member_total = member_risk.double().sum(0) if member_total is None else member_total + member_risk.double().sum(0)
                if mean_risk is not None:
                    mean_total = mean_risk.double().sum(0) if mean_total is None else mean_total + mean_risk.double().sum(0)
                count += member_risk.shape[0]
                sample_ids.extend(selected.sample_ids)
                draw_manifest.append({"sample_ids": list(selected.sample_ids), "query_sha256": _query_digest(selected.metadata["query_indices"]), "observation_indices_sha256": _query_digest(selected.obs_indices) if selected.obs_indices is not None else None, "rollout_seeds": [seed + 1_000_003 + index] + [_conditional_draw_seed(seed + 1_000_003 + index, j) for j in range(1, member_count)]})
    finally:
        source.close()
    if count != limit:
        raise ValueError("SOURCE risk panel did not cover its declared population")
    member_reference = member_total / count
    mean_reference = None if mean_total is None else mean_total / count
    fidelity = config["optimization"]["multitask"].get("fidelity_budget", {})
    support = ("selected_plus_rotating_complement" if fidelity.get("rotating_complement") is not None else
               "native" if fidelity_point_count(config) == math.prod(dataset.data_spec.logical_shape) else "selected")
    receipt = {"sample_ids": sample_ids, "seed": seed, "sample_count": count, "support": support, "units": "model_field_units_squared", "members": member_count, "draw_manifest": draw_manifest, "field_order": list(dataset.field_names), "source_member_mse": member_reference.tolist(), "source_mean_risk": None if mean_reference is None else mean_reference.tolist()}
    if fidelity.get("rotating_complement") is not None:
        receipt.update(reference_law=fidelity.get("reference_law"), rotating_complement=dict(fidelity["rotating_complement"]))
    selected_risk = mean_reference if config["optimization"]["multitask"].get("fidelity_budget", {}).get("metric") == "physical_mean_risk_model_units" else member_reference
    return selected_risk, receipt


def _fidelity_reference_binding(config, dataset, source_hashes_before, source_metadata, scalable_runtime, family_scales):
    """Bind a shared risk/C8 C0 reference to its full scientific source contract."""
    from .scalable_fitting import _digest

    if scalable_runtime is None:
        raise ValueError("shared fidelity references require scalable coherence")
    artifacts = scalable_runtime.artifacts
    provenance = artifacts["provenance"]
    core_artifacts = {k: deepcopy(artifacts[k]) for k in ("state_bank", "shape_artifact", "priorities", "units", "active")}
    # Adaptive-bank settings change the outer config identity but not the C8
    # Shape object; bind its actual fitted values and shared source/support.
    # A separately bound position observation does not alter the physical
    # member-risk calibration or the pre-existing objective scale.
    if getattr(scalable_runtime, "increment_observer", None) is not None:
        # Invalidate spectral C0 independently of the reusable field-risk panel.
        core_artifacts["increment_sha256"] = scalable_runtime.increment_observer[2]
        if getattr(scalable_runtime, "spatial", None) is not None:
            core_artifacts["spatial"] = scalable_runtime.spatial.binding
    core_artifacts["shape_artifact"].pop("position", None)
    core_artifacts["shape_artifact"]["provenance"].pop("config_sha256", None)
    settings = dict(config["optimization"]["multitask"].get("fidelity_budget", {}))
    settings.pop("reference_artifact", None)
    # Preserve legacy budgets verbatim, including the absence of a point count.
    # Only the split-budget profile moves its resolved count into this binding.
    compute = dict(config["coherence"]["compute_budget"])
    if "selected_point_count" in settings:
        settings.pop("selected_point_count")
        compute["point_count"] = fidelity_point_count(config)
        if hasattr(dataset, "domain"):
            compute.update(point_count=len(dataset.valid_sites),
                           physical_domain_sha256=dataset.physical_measure_receipt["sha256"])
    if "prefit" in config["coherence"] and compute.get("query_policy", "random_per_sample") == "random_per_sample":
        # The old randomized selection advanced the shared rollout stream.
        # Its field and C0 measurements are not reusable under the copied stream.
        compute["selected_query_stream"] = "independent_of_member_rollout_v1"
    # Legacy references deliberately predate rotating quadrature. New-law
    # references bind the complete estimator, including its complement RNG.
    if settings.get("reference_law") != "training_selected_complement_v1":
        settings.pop("rotating_complement", None)
    value = {
        "version": 1,
        "source_checkpoint_sha256": source_hashes_before["checkpoint"],
        "weight_view": source_metadata.get("weight_view", "live"),
        "materialized_view_sha256": source_metadata.get("materialized_view_sha256"),
        "dataset_fingerprint": dataset_fingerprint(dataset.path),
        "normalizer_sha256": dataset.normalizer.digest(),
        "field_order": list(dataset.field_names),
        "support_sha256": provenance["support_sha256"],
        "train_sample_ids": provenance["sample_ids"],
        "rollout": config["rollout"],
        "observations": config["observations"],
        "observation_consistency": config["observation_consistency"],
        "compute_budget": compute,
        "core_family_config": config["coherence"]["families"],
        "core_artifact_sha256": _digest(core_artifacts),
        "family_scales": dict(family_scales),
        "fidelity_settings": settings,
    }
    if "native_velocity_limit" in source_metadata:
        value["source_native_velocity_limit"] = source_metadata["native_velocity_limit"]
    if "rollout_velocity_limit" in source_metadata:
        value["source_rollout_velocity_limit"] = source_metadata["rollout_velocity_limit"]
    return {**value, "sha256": _digest(value)}


def _load_shared_fidelity_reference(declaration, expected_binding):
    path = Path(declaration["path"])
    if file_sha256(path) != declaration["sha256"]:
        raise ValueError("shared fidelity reference artifact hash mismatch")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("binding") != expected_binding:
        new_settings = expected_binding.get("fidelity_settings", {})
        if not new_settings.get("reference_member_mse_from_panel", False):
            raise ValueError("shared fidelity reference scientific binding mismatch")
        old_binding, new_binding = deepcopy(report.get("binding", {})), deepcopy(expected_binding)
        old_binding.pop("sha256", None)
        new_binding.pop("sha256", None)
        old_settings = old_binding.pop("fidelity_settings", {})
        new_binding.pop("fidelity_settings", None)
        old_compute = dict(old_binding.pop("compute_budget", {}))
        new_compute = dict(new_binding.pop("compute_budget", {}))
        source_batch = old_compute.pop("batch_size", None)
        training_batch = new_compute.pop("batch_size", None)
        if (old_compute != new_compute or type(source_batch) is not int or source_batch < 1
                or type(training_batch) is not int or training_batch < 1):
            raise ValueError("member-MSE reuse requires the same query and support law")
        panel = report.get("risk_reference_panel", {})
        source_members = panel.get("members")
        training_members = source_members
        if new_settings.get("reference_member_count_reuse", False):
            def without_draw_counts(value, counts):
                if isinstance(value, Mapping):
                    result = {}
                    for key, child in value.items():
                        if key == "conditional_draws":
                            if type(child) is not int or child < 2:
                                raise ValueError("conditional member count must describe independent draws")
                            counts.append(child)
                        else:
                            result[key] = without_draw_counts(child, counts)
                    return result
                if isinstance(value, list):
                    return [without_draw_counts(child, counts) for child in value]
                return value
            old_counts, new_counts = [], []
            old_family = without_draw_counts(old_binding.pop("core_family_config", {}), old_counts)
            new_family = without_draw_counts(new_binding.pop("core_family_config", {}), new_counts)
            if (old_family != new_family or len(old_counts) != len(new_counts) or not old_counts
                    or type(source_members) is not int or source_members < 2
                    or max(old_counts) != source_members):
                raise ValueError("member-count reuse requires the same independent-member family law")
            training_members = max(new_counts)
        adjustable = {"metric", "mean_risk_scales", "member_allowance_fraction",
                      "relative_increase", "absolute_allowance", "denominator_floor",
                      "field_units_squared", "reference_member_mse_from_panel", "reference_member_count_reuse"}
        if (old_binding != new_binding or
                {k: v for k, v in old_settings.items() if k not in adjustable} !=
                {k: v for k, v in new_settings.items() if k not in adjustable}):
            raise ValueError("shared member-MSE calibration observation, source, support or sampling law differs")
        old_reference = _budget_from_state(report["reference"])
        member = panel.get("source_member_mse")
        if (not isinstance(old_reference, MeanRiskDifferenceBudget)
                or panel.get("field_order") != list(old_reference.field_names)
                or panel.get("source_mean_risk") != list(old_reference.reference_risks)
                or panel.get("reference_law") != new_settings.get("reference_law")
                or not isinstance(member, list) or len(member) != len(old_reference.field_names)
                or any(not math.isfinite(float(x)) or float(x) < 0 for x in member)):
            raise ValueError("shared reference lacks a matching ordered member-MSE calibration panel")
        reference = FidelityBudget.from_reference(old_reference.field_names, member,
            old_reference.objective_scale, relative_increase=new_settings.get("relative_increase", 0.05),
            absolute_allowance=new_settings.get("absolute_allowance", 0.0),
            denominator_floor=new_settings.get("denominator_floor", 1e-8),
            field_units_squared=new_settings.get("field_units_squared"))
        report = {**report, "binding": expected_binding, "settings": new_settings,
                  "reference": reference.state_dict(),
                  "member_mse_calibration_reuse": {"path": str(path), "sha256": declaration["sha256"],
                    "source_reference_kind": "mean_risk_difference", "source_panel_member_count": source_members,
                    "training_member_count": training_members, "source_batch_size": source_batch,
                    "training_batch_size": training_batch,
                    "member_count_effect": "Monte Carlo precision; population member-MSE estimand unchanged"}}
        return reference, report
    reference = _budget_from_state(report["reference"])
    if isinstance(reference, MeanRiskDifferenceBudget):
        panel = report.get("risk_reference_panel", {})
        settings = report.get("settings", {})
        if panel.get("field_order") != list(reference.field_names) or panel.get("source_mean_risk") != list(reference.reference_risks):
            raise ValueError("shared mean-risk reference is inconsistent with its fieldwise panel")
        fraction = settings.get("member_allowance_fraction")
        if fraction is not None:
            member = panel.get("source_member_mse")
            if not isinstance(member, list) or len(member) != len(reference.field_names) or any(not math.isfinite(float(x)) or float(x) < 0 for x in member):
                raise ValueError("shared mean-risk reference lacks valid member risks")
            if list(reference.absolute_allowance) != [float(fraction) * float(x) for x in member]:
                raise ValueError("shared mean-risk field allowances differ from member risks")
    return reference, report


def _calibrate_fidelity_budget(
    model,
    dataset,
    families,
    banks,
    config,
    family_scales,
    device,
    *,
    family_means=None,
    scalable_runtime=None,
    reused=None,
):
    """Measure pooled SOURCE risks and scientific scale on fixed TRAIN draws.

    This runs on the original live model before optimization. Family calibration
    remains independent; no native loss or scalarizer history is evaluated here.
    """
    settings = config["optimization"]["multitask"].get("fidelity_budget", {})
    reused = reused or {}
    cached_coherence = reused.get("c0")
    count = int(settings.get("calibration_batches", 4))
    draws = int(settings.get("calibration_draws", 2)) if model.capabilities.generative else 1
    seed = int(settings.get("calibration_seed", 700103))
    scalable = scalable_runtime is not None
    if scalable:
        draws = 1  # each shared scalable objective already includes every member
        limit = max(1, math.ceil(0.1 * len(dataset)))
        chosen = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[
            :limit
        ].tolist()
        batch_size = int(config["coherence"]["compute_budget"]["batch_size"])
        indices = [chosen[i : i + batch_size] for i in range(0, len(chosen), batch_size)]
        count = len(indices)
    else:
        indices = iter_unique_batch_indices(
            len(dataset),
            count,
            int(config["optimization"]["batch_size"]),
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )
    query_points = (
        None
        if native_rollout(model, config)
        else fidelity_point_count(config)
    )
    cpu_rng, python_rng, numpy_rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
    source = None
    sums = counts = None
    scientific_sum, samples = 0.0, 0
    coherence_sample_ids = []
    coherence_query_digests = []
    family_sums = {name: 0.0 for name in families} if family_means is not None else None
    started = perf_counter()
    try:
        post_training_mode(model, config)
        risk_reference, risk_receipt = (None, None)
        if scalable:
            if "risk" in reused:
                risk_receipt = reused["risk"]
                key = "source_mean_risk" if settings.get("metric") == "physical_mean_risk_model_units" else "source_member_mse"
                risk_reference = risk_receipt[key]
            else:
                risk_reference, risk_receipt = _fit_source_physical_risk(model, dataset, config, device, seed=seed + 271828, families=families)
        if cached_coherence is None:
            source = build_training_batch_source(
                dataset, indices, config, query_points=query_points, device=device, start_step=0
            )
        with torch.no_grad():
            for index, batch in enumerate(source if source is not None else ()):
                for draw in range(draws):
                    endpoint = {}
                    observer = None
                    if scalable_runtime is not None:
                        from .scalable_runtime import ScalableRuntime

                        observer = ScalableRuntime(
                            scalable_runtime.artifacts,
                            families,
                            steps_per_epoch=1 if "source_calibration" in config["coherence"] else scalable_runtime.steps_per_epoch,
                            expected_provenance=scalable_runtime.artifacts["provenance"],
                            seed=seed + index * draws + draw,
                            scoring_mode=scalable_runtime.scoring_mode,
                            core_only=True,
                            **({"scale_objective": "increment",
                                "increment_observer": scalable_runtime.increment_observer,
                                "spatial": scalable_runtime.spatial}
                               if getattr(scalable_runtime, "increment_observer", None) else {}),
                        )
                        observer.begin_step(0)
                    result, _ = _coherence_objective(
                        model,
                        batch,
                        families,
                        banks,
                        config,
                        step=index,
                        generator=torch.Generator(device=device).manual_seed(
                            seed + 1_000_003 + index * draws + draw
                        ),
                        family_scales=family_scales,
                        endpoint_context=endpoint,
                        scalable_runtime=observer,
                        scalable_probe=False,
                    )
                    if scalable:
                        risk = _physical_endpoint_risk(endpoint, dataset)
                        error = risk.sum(dim=0)
                        valid = torch.full_like(error, risk.shape[0])
                    else:
                        error, valid = field_error_sums(
                            endpoint["prediction"], endpoint["target"], endpoint["mask"]
                        )
                    error, valid = error.double(), valid.double()
                    sums = error if sums is None else sums + error
                    counts = valid if counts is None else counts + valid
                    size = endpoint["prediction"].shape[0]
                    scientific_sum += float(result.scalar_loss) * size
                    if family_sums is not None:
                        for name in families:
                            family_sums[name] += (
                                float(result.diagnostics["families"][name]["weighted_contribution"])
                                * size
                            )
                    samples += size
                    if scalable:
                        coherence_sample_ids.extend(batch.sample_ids[:size])
                        query_ids = endpoint["query_indices"]
                        if getattr(scalable_runtime, "spatial", None) is not None:
                            query_ids = scalable_runtime.spatial.support(1, device).sites
                        coherence_query_digests.append(_query_digest(query_ids))
                    del endpoint, result
    finally:
        if source is not None:
            source.close()
        torch.set_rng_state(cpu_rng)
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(cuda_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    coherence_receipt = None
    if cached_coherence is not None:
        c0, coherence_receipt = cached_coherence
    else:
        if sums is None or samples == 0:
            raise ValueError("SOURCE fidelity calibration requires nonempty TRAIN batches")
        if scalable and samples != limit:
            raise ValueError("SOURCE coherence panel did not cover its declared population")
        if family_means is not None:
            family_means.update({name: total / samples for name, total in family_sums.items()})
        c0 = scientific_sum / samples
        if scalable:
            coherence_receipt = {"sample_ids": coherence_sample_ids, "sample_indices": chosen, "query_sha256_by_batch": coherence_query_digests, "seed": seed, "sample_count": samples, "support": "coherence_scoring_support", "units": "configured_core_objective"}
            if getattr(scalable_runtime, "spatial", None) is not None:
                coherence_receipt["spatial"] = {**scalable_runtime.spatial.binding, "epoch": 1}
    if settings.get("metric") == "physical_mean_risk_model_units":
        if not scalable or risk_reference is None:
            raise ValueError("mean risk requires a scalable generative source with independent members")
        fraction = settings.get("member_allowance_fraction")
        absolute = settings.get("absolute_allowance", 0.0)
        allowance = ([float(fraction) * x for x in risk_receipt["source_member_mse"]] if fraction is not None else (list(absolute) if isinstance(absolute, (list, tuple)) else [float(absolute)] * len(dataset.field_names)))
        reference = MeanRiskDifferenceBudget.from_reference(dataset.field_names, risk_reference, allowance, settings["mean_risk_scales"], objective_scale=max(c0, 1e-8))
    else:
        reference = FidelityBudget.from_reference(
            dataset.field_names, risk_reference if scalable else sums / counts, c0,
            relative_increase=settings.get("relative_increase", 0.05),
            absolute_allowance=settings.get("absolute_allowance", 0.0),
            denominator_floor=settings.get("denominator_floor", 1e-8),
            field_units_squared=settings.get("field_units_squared"),
        )
    return reference, {
        "settings": settings,
        "effective_draws": risk_receipt["members"] if scalable else draws,
        "calibration_repeats": draws,
        "batches": count,
        "risk_definition": settings.get("metric", "physical_member_mse_model_units")
        if scalable
        else "endpoint_mse_model_units",
        "calibration_seconds": perf_counter() - started,
        "risk_reference_panel": risk_receipt,
        "coherence_reference_panel": coherence_receipt,
        "reference": reference.state_dict(),
    }


def _sparse_family_gradient_diagnostics(
    model,
    batch: ObservationBatch,
    data_loss: torch.Tensor,
    combined_loss: torch.Tensor,
    families: Mapping[str, Any],
    banks: Mapping[str, ReferenceBank | None],
    config: Mapping[str, Any],
    *,
    step: int,
    rollout_seed: int,
    device: torch.device,
    raw_family_losses: Mapping[str, torch.Tensor] | None = None,
    scalarized: bool = False,
) -> dict[str, Any]:
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    epsilon = float(config["coherence"].get("family_balance", {}).get("epsilon", 1.0e-12))
    data_gradients = loss_gradients(data_loss, parameters, retain_graph=True)
    combined_gradients = loss_gradients(combined_loss, parameters, retain_graph=True)
    family_gradients = {}
    family_losses = {}
    for name, family in families.items():
        if raw_family_losses is None:
            result, _ = _coherence_objective(
                model,
                batch,
                {name: family},
                {name: banks[name]},
                config,
                step=step,
                generator=torch.Generator(device=device).manual_seed(rollout_seed),
            )
            raw_loss = result.scalar_loss / float(getattr(family, "family_weight", 1.0))
        else:
            raw_loss = raw_family_losses[name]
        family_losses[name] = float(raw_loss.detach())
        family_gradients[name] = loss_gradients(
            raw_loss, parameters, retain_graph=raw_family_losses is not None
        )
    return {
        "family_losses": family_losses,
        **gradient_diagnostics(data_gradients, family_gradients, epsilon=epsilon),
        (
            "total_scalarized_coherence_gradient_norm"
            if scalarized
            else "total_coherence_gradient_norm"
        ): gradient_norm(combined_gradients),
    }


def _coherence_weight(config: Mapping[str, Any], epoch: int) -> float:
    if not bool(config["objectives"]["coherence"].get("enabled", True)):
        return 0.0
    schedule = config["coherence"]["schedule"]
    start = int(schedule.get("start_epoch", 1))
    if epoch < start:
        return 0.0
    weight = float(config["objectives"]["coherence"]["weight"])
    warmup = int(schedule.get("weight_warmup_epochs", 0))
    return weight if warmup <= 0 else weight * min(1.0, (epoch - start + 1) / warmup)


def _data_weight(config: Mapping[str, Any]) -> float:
    settings = config["objectives"]["data_retention"]
    return float(settings["weight"]) if bool(settings.get("enabled", True)) else 0.0


def _balanced_weights(config: Mapping[str, Any], coherence_weight: float) -> tuple[float, float]:
    data_weight = _data_weight(config)
    if (
        "multitask" not in config["optimization"]
        and config["optimization"].get("gradient_balance", "weighted_sum") == "config"
    ):
        data_weight *= float(config["optimization"].get("config_data_grad_scale", 1.0))
        coherence_weight *= float(config["optimization"].get("config_coherence_grad_scale", 1.0))
    return data_weight, coherence_weight


def _build_evaluation_batch(
    dataset: FieldDataset,
    config: Mapping[str, Any],
    protocol: SensorProtocol,
    device: torch.device,
) -> ObservationBatch:
    count = min(int(config.get("evaluation", {}).get("max_samples", 1)), len(dataset))
    if config.get("coherence", {}).get("scalable_anchored_coherence", {}).get("enabled", False):
        count = min(count, max(1, math.ceil(0.1 * len(dataset))))
    if count < 1:
        raise ValueError(f"evaluation split {dataset.split_name!r} contains no samples")
    selection = config.get("evaluation", {}).get("sample_selection", "first")
    explicit = config.get("evaluation", {}).get("sample_indices")
    indices = (
        [int(index) for index in explicit]
        if explicit is not None
        else np.linspace(0, len(dataset) - 1, count).round().astype(int).tolist()
        if selection == "uniform"
        else list(range(count))
    )
    if len(indices) != count or len(set(indices)) != count or any(
        index < 0 or index >= len(dataset) for index in indices
    ):
        raise ValueError("evaluation sample_indices must contain the declared count of unique in-range indices")
    samples = [dataset[index] for index in indices]
    sensor_counts = config.get("evaluation", {}).get("sensor_counts")
    manifest = None
    if sensor_counts is not None:
        protocol = replace(protocol, field_counts=sensor_counts, field_count_ranges=None)
        manifest = {}
        sensor_seed = int(config.get("evaluation", {}).get("sensor_seed", 2047))
        for index, sample in zip(indices, samples):
            generator = torch.Generator().manual_seed(sensor_seed + index)
            sample_id = f"{sample.trajectory_id}:{sample.time_index if sample.time_index is not None else 'all'}"
            manifest[sample_id] = [
                (int(point), sample.field_names.index(field))
                for field, sensors in sensor_counts.items()
                for point in torch.randperm(sample.values.shape[0], generator=generator)[:int(sensors)]
            ]
    return build_observation_batch(
        samples, protocol, query_points=None, manifest_indices=manifest
    ).to(device)


def _build_comparison_batch(
    batch: ObservationBatch,
    config: Mapping[str, Any],
) -> ObservationBatch:
    evaluation = config.get("evaluation", {})
    points = evaluation.get("query_points")
    if "query_points" not in evaluation and "prefit" not in config["coherence"]:
        points = prefit_point_count(config)
    if points is None:
        return batch
    point_count = int(points)
    compute = config["coherence"]["compute_budget"]
    explicit_indices = None
    if compute.get("query_policy", "random_per_sample") == "fixed_shared":
        explicit_indices = fixed_query_indices(
            batch.query_coords.shape[1],
            point_count,
            seed=int(
                compute.get(
                    "query_seed",
                    config["observations"].get("seed", config["runtime"].get("seed", 42)) + 100_003,
                )
            ),
        )
    generator = torch.Generator(device=batch.query_coords.device).manual_seed(
        int(evaluation.get("seed", 2027)) + 100_003
    )
    return subset_query_batch(
        batch,
        point_count,
        generator=generator,
        indices=explicit_indices,
        shared=explicit_indices is not None,
    )


def _evaluate(
    model,
    complete_batch: ObservationBatch,
    comparison_batch: ObservationBatch,
    family,
    bank: ReferenceBank | Mapping[str, ReferenceBank | None] | None,
    field_names: tuple[str, ...],
    config: Mapping[str, Any],
    *,
    normalizer=None,
    family_scales: Mapping[str, float] | None = None,
    scalable_runtime=None,
    _generation_seed=None,
) -> dict[str, Any]:
    if scalable_runtime is not None and config.get("evaluation", {}).get("batch_size") is not None:
        from ..evaluation.scalable_batches import evaluate_scalable_batches

        result = evaluate_scalable_batches(
            _evaluate,
            model,
            complete_batch,
            comparison_batch,
            family,
            bank,
            field_names,
            config,
            normalizer=normalizer,
            family_scales=family_scales,
            scalable_runtime=scalable_runtime,
        )
        result.update(_evaluation_completion_clock())
        return result
    if scalable_runtime is not None and config.get("evaluation", {}).get("group_size") is not None:
        raise ValueError("scalable observer does not support grouped evaluation")
    if config.get("evaluation", {}).get("group_size") is not None:
        from ..evaluation.fixed_groups import evaluate_fixed_groups

        grouped = evaluate_fixed_groups(
            _evaluate,
            model,
            complete_batch,
            comparison_batch,
            family,
            bank,
            field_names,
            config,
            normalizer=normalizer,
            family_scales=family_scales,
        )
        grouped.update(_evaluation_completion_clock())
        return grouped
    target = comparison_batch.target_fields
    if target is None:
        raise ValueError("evaluation requires dense targets for metrics")
    model_batch = (
        complete_batch if model.capabilities.structured_grid_required else comparison_batch
    )
    inference_batch = _without_target(model_batch)
    evaluation = config.get("evaluation", {})
    evaluation_seed = int(evaluation.get("seed", 2027))
    draw_seed = evaluation_seed if _generation_seed is None else int(_generation_seed)
    external = bool(config["optimization"].get("multitask", {}).get("external_policy"))

    def reconstruct(draw_generator):
        if external:
            # Direct regressors' native reconstruct() can return raw outputs.
            # Evaluate the declared observation-consistent endpoint operator.
            return differentiable_reconstruction(
                model,
                inference_batch,
                steps=int(evaluation.get("generation_steps", 2)),
                solver=config["rollout"]["solver"],
                generator=draw_generator,
                observation_config=dict(config["observation_consistency"]),
            )
        return model.reconstruct(
            inference_batch,
            steps=int(evaluation.get("generation_steps", 2)),
            generator=draw_generator,
        ).prediction

    generator = torch.Generator(device=complete_batch.query_coords.device).manual_seed(draw_seed)
    model.eval()
    with evaluation_weight_context(model), torch.no_grad():
        warmup_generator = torch.Generator(device=complete_batch.query_coords.device).manual_seed(
            draw_seed + 1
        )
        reconstruct(warmup_generator)
    if complete_batch.query_coords.device.type == "cuda":
        torch.cuda.synchronize(complete_batch.query_coords.device)
    inference_started = perf_counter()
    with evaluation_weight_context(model), torch.no_grad():
        prediction = reconstruct(generator)
        if model.capabilities.structured_grid_required:
            prediction = _gather_prediction(prediction, complete_batch, comparison_batch)
        if complete_batch.query_coords.device.type == "cuda":
            torch.cuda.synchronize(complete_batch.query_coords.device)
        inference_seconds = perf_counter() - inference_started
        metrics = reconstruction_metrics(
            prediction,
            target,
            comparison_batch,
            field_names,
            normalizer=normalizer,
            include_counts=scalable_runtime is not None,
        )
        if config["optimization"].get("multitask", {}).get("external_policy"):
            # A separate fixed validation SOURCE baseline; TRAIN calibration
            # thresholds are never reused as validation SOURCE measurements.
            metrics["endpoint_mse_model_units"] = dict(
                zip(
                    field_names,
                    field_mse(prediction, target, comparison_batch.query_valid_mask).cpu().tolist(),
                )
            )
        families = dict(family) if isinstance(family, Mapping) else {family.family_name: family}
        conditional_draws = []
        conditional_started = perf_counter()
        draw_count = (
            1
            if scalable_runtime is not None and not model.capabilities.generative
            else int(evaluation.get("members", _conditional_draw_count(families)))
        )
        if draw_count < 1:
            raise ValueError("evaluation.members must be positive")
        for draw in range(1, draw_count):
            draw_generator = torch.Generator(device=prediction.device).manual_seed(
                _conditional_draw_seed(draw_seed, draw)
            )
            value = reconstruct(draw_generator)
            if model.capabilities.structured_grid_required:
                value = _gather_prediction(value, complete_batch, comparison_batch)
            conditional_draws.append(value)
        if conditional_draws and prediction.device.type == "cuda":
            torch.cuda.synchronize(prediction.device)
        conditional_seconds = perf_counter() - conditional_started if conditional_draws else 0.0
        banks = dict(bank) if isinstance(bank, Mapping) else {name: bank for name in families}
        observer_scores = None
        if scalable_runtime is not None:
            from ..evaluation.frozen_coherence import FrozenCoherenceObserver

            measure = batch_measure_context(comparison_batch)
            if "generated_weights" not in measure:
                raise ValueError("scalable evaluation requires declared physical masses")
            observer = FrozenCoherenceObserver(
                scalable_runtime.artifacts,
                families,
                expected_provenance=scalable_runtime.artifacts["provenance"],
                reference=target,
                coordinates=comparison_batch.query_coords,
                sample_ids=comparison_batch.sample_ids,
                member_weights=measure["generated_weights"],
                reference_weights=measure["reference_weights"],
                mode=scalable_runtime.scoring_mode,
                query_seed=evaluation_seed,
            )
            members = torch.stack((prediction, *conditional_draws))
            observer_scores = observer.score(members)
            from ..coherence.physical_risk import physical_field_mse

            native_mass = batch_measure_context(complete_batch)["generated_weights"]
            query_count = comparison_batch.query_coords.shape[-2]
            population = complete_batch.query_coords.shape[-2]
            full = query_count == population
            physical_risk = physical_field_mse(
                members,
                target,
                measure["generated_weights"],
                total_mass=native_mass.sum(-1),
                sampling="full" if full else "without_replacement",
                probabilities=None if full else query_count / population,
            ).mean(dim=(0, 1))
            metrics["physical_member_mse_model_units"] = dict(
                zip(field_names, physical_risk.cpu().tolist())
            )
        family_payloads = {}
        combined_components = {}
        combined_total = prediction.sum() * 0.0
        all_reference_ids: list[str] = []
        for family_name, family_module in families.items():
            if family_module.target_use == "paired_supervised":
                reference, reference_ids = target, comparison_batch.sample_ids
            else:
                family_bank = banks.get(family_name)
                if family_bank is None:
                    raise ValueError(
                        f"target-free evaluation for {family_name} requires a training bank"
                    )
                reference, reference_ids = family_bank.select(
                    prediction.shape[0],
                    step=0,
                    device=prediction.device,
                    dtype=prediction.dtype,
                    current_sample_ids=comparison_batch.sample_ids,
                    strict_distinct=True,
                )
                if reference.shape[1] != prediction.shape[1]:
                    raise ValueError(
                        "evaluation.query_points must equal reference_bank.points_per_sample"
                    )
                query_ids = comparison_batch.metadata.get("query_indices")
                _validate_reference_geometry(
                    family_name,
                    family_module,
                    family_bank,
                    query_ids if isinstance(query_ids, torch.Tensor) else None,
                    bank_rows=family_bank.selection_indices(
                        prediction.shape[0],
                        step=0,
                        current_sample_ids=comparison_batch.sample_ids,
                        strict_distinct=True,
                    ),
                )
            if observer_scores is None:
                family_result = family_module(
                    prediction,
                    reference,
                    coordinates=comparison_batch.query_coords,
                    context=_family_context(
                        family_module,
                        {
                            "sample_ids": comparison_batch.sample_ids,
                            "reference_ids": reference_ids,
                            **batch_measure_context(comparison_batch),
                        },
                        conditional_draws,
                        report_detail=True,
                    ),
                )
            else:
                label = {
                    "global_distribution": "state",
                    "multiscale_spectrum": "scale",
                    "topology": "shape",
                }[family_name]
                values = observer_scores["per_sample"][label].to(prediction)
                family_result = FamilyResult(
                    {},
                    values,
                    values.mean(),
                    diagnostics={
                        "score_definition": observer_scores["score_definitions"][label],
                        "observer_sha256": observer_scores["observer_sha256"],
                    },
                )
            weight = float(getattr(family_module, "family_weight", 1.0))
            calibration_scale = float((family_scales or {}).get(family_name, 1.0))
            combined_total = combined_total + weight * calibration_scale * family_result.scalar_loss
            combined_components.update(_component_scalars(family_result))
            all_reference_ids.extend(reference_ids)
            family_payloads[family_name] = {
                "target_use": family_module.target_use,
                "units": family_module.units,
                "weight": weight,
                "calibration_scale": calibration_scale,
                "total": float(family_result.scalar_loss.cpu()),
                "weighted_total": float(
                    (weight * calibration_scale * family_result.scalar_loss).cpu()
                ),
                "components": _component_reports(family_module, family_result),
                "component_scalars": _component_scalars(family_result),
                "reference_ids": list(reference_ids),
                "diagnostics": _json_safe(family_result.diagnostics),
            }
            component_calibration = getattr(family_module, "component_calibration", None)
            if component_calibration is not None:
                family_payloads[family_name]["selection_score"] = float(
                    calibrated_score(leaf_components(family_result), component_calibration)
                )
                family_payloads[family_name]["selection_score_definition"] = (
                    "fixed_train_source_component_scales"
                )
                family_payloads[family_name]["selection_components"] = {
                    name: {
                        "raw": float(value),
                        "source_scale": component_calibration["scales"][name],
                        "coefficient": component_calibration["coefficients"][name],
                        "weighted_contribution": float(value)
                        * component_calibration["coefficients"][name],
                    }
                    for name, value in leaf_components(family_result).items()
                }
        target_uses = {module.target_use for module in families.values()}
        units = {module.units for module in families.values()}
        coherence_payload = {
            "family": "combined" if len(families) > 1 else next(iter(families)),
            "target_use": next(iter(target_uses)) if len(target_uses) == 1 else "mixed",
            "units": next(iter(units)) if len(units) == 1 else "mixed",
            "total": float(combined_total.cpu()),
            "components": combined_components,
            "reference_ids": list(dict.fromkeys(all_reference_ids)),
            "families": family_payloads,
        }
        native_topology = None
        if evaluation.get("native_topology", False):
            topology = families["topology"]
            native_config = deepcopy(topology.config)
            native_config["geometry"]["grid_shape"] = list(config["dataset"]["grid_shape"])
            # At equal resolution the area map is an exact permutation. Avoid
            # small IDW interpolation errors at floating-point grid coordinates.
            native_config["geometry"]["antialias_downsample"] = True
            native_config["filtration"]["smoothing_sigma"] = 0.0
            native_family = type(topology)(
                native_config,
                DataSpec(
                    field_names,
                    tuple(config["dataset"]["field_units"]),
                    comparison_batch.query_coords.shape[-1],
                    tuple(config["dataset"]["grid_shape"]),
                ),
                normalizer,
            ).to(prediction.device)
            reuse_native = (
                set(families) == {"topology"}
                and getattr(topology, "component_calibration", None) is not None
                and tuple(topology.grid_shape) == tuple(config["dataset"]["grid_shape"])
                and topology.smoothing_sigma == 0.0
                and topology.config["geometry"].get("antialias_downsample", False)
            )
            native = (
                family_result
                if reuse_native
                else native_family(prediction, target, coordinates=comparison_batch.query_coords)
            )
            native_topology = {
                "total": float(native.scalar_loss.cpu()),
                "components": _component_scalars(native),
                "grid_shape": list(config["dataset"]["grid_shape"]),
            }
    return {
        **metrics,
        **_evaluation_completion_clock(),
        "native_topology": native_topology,
        "inference": {
            "seconds": inference_seconds,
            "samples": prediction.shape[0],
            "points_per_sample": prediction.shape[1],
            "generation_steps": int(evaluation.get("generation_steps", 2)),
            "conditional_extra_draws": len(conditional_draws),
            "conditional_extra_seconds": conditional_seconds,
            "all_member_seconds": inference_seconds + conditional_seconds,
        },
        "coherence": coherence_payload,
        "sample_ids": list(comparison_batch.sample_ids),
        "query_ids": (
            comparison_batch.metadata["query_indices"].detach().cpu().tolist()
            if isinstance(comparison_batch.metadata.get("query_indices"), torch.Tensor)
            else None
        ),
        "generation_seed": draw_seed,
        "generation_steps": int(evaluation.get("generation_steps", 2)),
        "evaluation_weight_source": "configured_evaluation_weights",
    }


def _evaluation_completion_clock():
    origin = os.environ.get("PHYCOFLOW_COMMAND_STARTED_MONOTONIC")
    if origin is None:
        return {}
    return {
        "evaluation_completed_utc": datetime.now(timezone.utc).isoformat(),
        "command_elapsed_seconds": perf_counter() - float(origin),
    }


def _reference_bank(
    config: Mapping[str, Any],
    dataset: FieldDataset,
    *,
    existing_path: Path | None = None,
    family_name: str = "global_distribution",
) -> ReferenceBank | None:
    family = config["coherence"]["families"][family_name]
    if family.get("target_use") != "training_reference":
        return None
    settings = family["reference_bank"]
    if existing_path is not None and existing_path.is_file():
        bank = ReferenceBank.load(existing_path)
    elif settings.get("path"):
        source = Path(settings["path"])
        if not source.is_absolute():
            raise ValueError("reference_bank.path must be resolved by the case launcher")
        bank = ReferenceBank.load(source)
    else:
        compute = config["coherence"]["compute_budget"]
        fixed_points = None
        if compute.get("query_policy", "random_per_sample") == "fixed_shared":
            fixed_points = fixed_query_indices(
                math.prod(dataset.data_spec.logical_shape),
                int(settings["points_per_sample"]),
                seed=int(
                    compute.get(
                        "query_seed",
                        config["observations"].get("seed", config["runtime"].get("seed", 42))
                        + 100_003,
                    )
                ),
            )
        bank = fit_reference_bank(
            dataset,
            max_samples=int(settings.get("max_samples", 64)),
            points_per_sample=int(settings["points_per_sample"]),
            seed=int(settings.get("seed", 1234)),
            fixed_point_indices=fixed_points,
        )
    if bank.metadata["dataset_fingerprint"] != dataset_fingerprint(dataset.path):
        raise ValueError("reference bank belongs to another dataset payload")
    if tuple(bank.metadata["field_names"]) != tuple(dataset.field_names):
        raise ValueError("reference bank field order disagrees with the dataset")
    bank_spec = bank.metadata.get("data_spec", {})
    if (
        tuple(bank_spec.get("logical_shape", ())) != tuple(dataset.data_spec.logical_shape)
        or int(bank_spec.get("coordinate_dim", -1)) != dataset.data_spec.coordinate_dim
    ):
        raise ValueError("reference bank geometry disagrees with the dataset")
    if bank.values.shape[1] != prefit_point_count(config):
        raise ValueError("reference bank point count disagrees with coherence compute budget")
    return bank


def _add_source_relative_coherence(before: Mapping[str, Any], after: dict[str, Any]) -> None:
    source_families = before.get("coherence", {}).get("families", {})
    for name, payload in after.get("coherence", {}).get("families", {}).items():
        source = source_families.get(name, {}).get("total")
        current = payload.get("total")
        payload["source_total"] = source
        if (
            source is None
            or current is None
            or not math.isfinite(float(source))
            or float(source) == 0
        ):
            payload["source_normalized_ratio"] = None
            payload["relative_reduction"] = None
        else:
            ratio = float(current) / float(source)
            payload["source_normalized_ratio"] = ratio
            payload["relative_reduction"] = 1.0 - ratio


def _fidelity_guard_report(
    before: Mapping[str, Any], after: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    settings = config.get("posttrain_fidelity", {})
    threshold = settings.get("max_relative_mse_increase")
    before_mse = float(before["mse_normalized"])
    after_mse = float(after["mse_normalized"])
    relative_increase = (
        math.inf
        if before_mse == 0 and after_mse > 0
        else 0.0
        if before_mse == 0
        else (after_mse - before_mse) / before_mse
    )
    exceeded = threshold is not None and relative_increase > float(threshold)
    per_field = None
    if threshold is not None and settings.get("max_relative_field_mse_increase") is not None:
        per_field = fidelity_eligibility(before, after, settings)
        exceeded = not per_field["eligible"]
    return {
        "source_mse_normalized": before_mse,
        "posttrain_mse_normalized": after_mse,
        "relative_mse_increase": relative_increase,
        "max_relative_mse_increase": None if threshold is None else float(threshold),
        "behavior": settings.get("behavior", "report"),
        "status": "exceeded" if exceeded else "passed" if threshold is not None else "reported",
        "exceeded": exceeded,
        "per_field_guard": per_field,
    }


def _phase_milestone_path(run_dir, step, steps_per_epoch, origin_step=0):
    return Path(run_dir) / 'checkpoints' / f'epoch_{(step-origin_step)//steps_per_epoch:03d}.pt'


def _record_checkpoint_clock(run_dir, epoch, global_step, checkpoint_path):
    """Record the wall-clock instant and content identity of a saved milestone."""
    path = Path(checkpoint_path)
    row = {"schema": "checkpoint_clock_v1", "epoch": int(epoch), "global_step": int(global_step),
           "checkpoint_path": str(path.resolve()), "checkpoint_sha256": file_sha256(path),
           "recorded_unix": time()}
    with (Path(run_dir) / "logs" / "checkpoint_timing.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def strict_post_training_algorithms(config):
    """Resolve explicit strict mode without changing historical defaults."""
    return bool(config.get("runtime", {}).get("strict_algorithms", False) or
        config.get("coherence", {}).get("scalable_anchored_coherence", {}).get("common_prefit"))


def prepare_post_training_cuda_workspace(config):
    """Prepare strict CUDA workspace before an outer runner initializes CUDA."""
    strict = strict_post_training_algorithms(config)
    if strict:
        from ..utils.reproducibility import configure_deterministic_cublas_workspace
        configure_deterministic_cublas_workspace()
    return strict


def run_post_training(
    config: Mapping[str, Any],
    *,
    case_dir: str | Path,
    max_steps: int | None = None,
    execution_end_epoch: int | None = None,
    stop_at_epoch: int | None = None,
    resume: str | Path | None = None,
    initial_model_checkpoint: str | Path | None = None,
    scalable_artifacts=None,
    scalable_expected_provenance=None,
    budget_stop_requested=None,
    prepare_only: bool = False,
    capture_score_components: bool = False,
    source_panel_calibration: bool = False,
) -> Path:
    """Create or resume one child run, optionally extending its execution horizon.

    ``execution_end_epoch`` is a run-relative reporting epoch and affects only
    this invocation's execution limit. The saved scientific configuration,
    including its original epoch count and all schedules, remains unchanged.
    ``stop_at_epoch`` pauses within the configured horizon at an absolute
    run-relative milestone, with full resumable state.
    """
    config = resolve_spatial_config(config, resume)
    if (
        "multitask" in config["optimization"]
        or config["optimization"].get("lpc_ordered") is not None
        or config["optimization"].get("gradient_balance")
        in {
            "component_constrained",
            "topology_regularized",
        }
    ):
        # Direct Python callers use the same method and geometry validation as the CLI.
        from ..config.validate import validate_config

        validate_config(config)
    if config["stage"] != "post_training":
        raise ValueError("run_post_training accepts only stage=post_training")
    if max_steps is not None and max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if stop_at_epoch is not None and (
        type(stop_at_epoch) is not int or not 0 < stop_at_epoch <= int(config["optimization"].get("epochs", 1))
        or max_steps is not None or execution_end_epoch is not None
    ):
        raise ValueError("stop_at_epoch requires one positive milestone within the configured horizon")
    if execution_end_epoch is not None:
        if (isinstance(execution_end_epoch, bool) or not isinstance(execution_end_epoch, int)
                or execution_end_epoch <= 0):
            raise ValueError("execution_end_epoch must be a positive integer")
        if execution_end_epoch < int(config["optimization"].get("epochs", 1)):
            raise ValueError("execution_end_epoch cannot shorten the configured epoch horizon")
    if prepare_only and resume is not None:
        raise ValueError("prepare_only requires a fresh immutable attempt")
    if initial_model_checkpoint is not None and (resume is not None or prepare_only):
        raise ValueError("model-only initialization requires a fresh training attempt")
    if source_panel_calibration and not prepare_only:
        raise ValueError("source-panel calibration is only available during fresh preparation")
    _configure_persistence_workers(config)
    seed = int(config["runtime"].get("seed", 42))
    strict_algorithms = strict_post_training_algorithms(config)
    seed_everything(seed, bool(config["runtime"].get("deterministic", True)), strict_algorithms=strict_algorithms)
    device = torch.device(config["runtime"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    source_hashes_before = source_hashes(config)
    model, train_dataset, source_metadata = load_source_model(config, device)
    if "prefit" in config["coherence"]:
        from ..config.spatial_support import validate_native_capacity

        validate_native_capacity(config, len(train_dataset[0].values))
    configure_rollout_execution(model, config["optimization"].get("rollout_execution", {}))
    subset_manifest = None
    if "training_subset" in config["optimization"]:
        from ..data.topology_subset import apply_training_subset

        subset_manifest = apply_training_subset(
            train_dataset, config["optimization"]["training_subset"]
        )
    epoch_batch_sizes = random_epoch_batch_sizes(config, len(train_dataset))
    direct_settings = config["optimization"].get("direct_supervision")
    direct_safeguarded = direct_settings is not None and direct_settings["mode"] == "safeguarded"
    constrained = config["optimization"].get("gradient_balance") in {
        "component_constrained",
        "topology_regularized",
    }
    if direct_safeguarded and len(direct_settings["source_member_mse"]) != len(train_dataset.field_names):
        raise ValueError("direct supervision field values must match dataset field order and count")
    source_for_fit = model
    separate_source_law = (
        config["model"]["name"] == "latent_fm"
        and model.native_velocity_limit != source_metadata.get("native_velocity_limit")
    )
    if separate_source_law:
        # The child may bound its velocity tail while SOURCE keeps its recorded rollout law.
        source_for_fit = deepcopy(model)
        source_for_fit.native_velocity_limit = source_metadata.get("native_velocity_limit")
    source_anchor_model = None
    paired_source_control = (
        config["optimization"].get("multitask", {}).get("external_policy", {}).get("lagrangian", {}).get("control_reference")
        == "paired_source"
    )
    if (constrained or direct_safeguarded or paired_source_control
            or config.get("objectives", {}).get("source_anchor", {}).get("enabled", False)):
        # Snapshot before loading a resumed child: the anchor is always the source.
        source_anchor_model = deepcopy(source_for_fit).eval().requires_grad_(False)
    if not len(train_dataset):
        raise ValueError(f"training split is empty for {config['dataset']['path']}")
    if not model.capabilities.differentiable_rollout:
        raise ValueError("source model does not support differentiable rollout post-training")
    residual = config.get("residual", {})
    if residual.get("enabled", False):
        from ..models.source_residual import FrozenSourceResidual

        model = FrozenSourceResidual(model, coordinate_dim=int(residual["coordinate_dim"]), field_scales=residual["field_scales"], width=int(residual["width"]), max_fraction=float(residual["max_fraction"])).to(device)
    trainable_names = set_trainable_scope(model, config["trainable"])
    if residual.get("enabled", False):
        model.freeze_source()
        trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable_names:
            raise ValueError("residual trainable scope selects no head parameters")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["optimization"].get("lr", 5e-5)),
        weight_decay=float(config["optimization"].get("weight_decay", 0.0)),
        betas=tuple(config["optimization"].get("adam_betas", (0.9, 0.999))),
    )
    multitask = config["optimization"].get("multitask")
    external_settings = resolve_external_policy_settings(config, len(train_dataset))
    fast_settings = config["optimization"].get("fast_lagrangian", {})
    strategy_settings = config["optimization"].get("execution_strategy", {})
    if strategy_settings is None:
        strategy_settings = {}
    ordered_settings = config["optimization"].get("lpc_ordered")
    policy = None
    scalarizer = (
        FamilyScalarizer(multitask.get("family_scalarization", {}))
        if multitask is not None
        else None
    )
    aggregator = (
        OuterAggregator(multitask.get("outer_aggregation", {}))
        if multitask is not None and external_settings is None
        else None
    )
    coherence_aggregator = (
        OuterAggregator(multitask["coherence_aggregation"])
        if multitask is not None and "coherence_aggregation" in multitask
        else None
    )

    origin_step = journal_origin_step = 0
    fork_origin = None
    if resume is None:
        store = RunStore.create(
            case_dir,
            config["output"].get("experiment_name", "global_distribution_posttrain"),
            config,
            parent_run=str(config["source_run"]),
        )
        start_step = 0
        checkpoint = None
        if paired_source_control:
            from .source_preflight import check_paired_source

            receipt = check_paired_source(
                source_for_fit, train_dataset, config, device, source_hashes_before,
            )
            store.write_json("artifacts/source_self_check.json", receipt)
            if not receipt["passed"]:
                raise ValueError("paired SOURCE self-check failed; see artifacts/source_self_check.json")
    else:
        store = RunStore.resume(resume, config)
        config = store.config
        fork_origin = json.loads((store.run_dir / "run_manifest.json").read_text()).get("fork_origin")
        from .fork_control import FIDELITY_MARGIN_FORK_TRANSITION, SCALE_FORK_TRANSITION

        absolute_fork = bool(fork_origin and fork_origin.get("scientific_transition") in (
            SCALE_FORK_TRANSITION, FIDELITY_MARGIN_FORK_TRANSITION,
        ))
        journal_origin_step = int(fork_origin["absolute_step"]) if fork_origin else 0
        origin_step = 0 if absolute_fork else journal_origin_step
        checkpoint = store.load_checkpoint("last")
        if fork_origin and (
            journal_origin_step < 0
            or journal_origin_step % post_training_steps_per_epoch(config, len(train_dataset)) != 0
            or int(checkpoint["global_step"]) < journal_origin_step
            or checkpoint.get("fork_origin") != fork_origin
        ):
            raise ValueError("fork parent binding or absolute origin differs from checkpoint")
        if absolute_fork and checkpoint.get("source_hashes") != source_hashes_before:
            raise ValueError("absolute-clock fork SOURCE identity differs from the saved checkpoint")
        if (
            config["optimization"].get("fast_lagrangian") is not None
            and checkpoint.get("fast_lagrangian_implementation") != implementation_binding()
        ):
            raise ValueError("fast Lagrangian implementation changed; start a fresh arm")
        if strategy_settings.get("enabled", False):
            from .execution_strategy.runtime import implementation_binding as strategy_binding

            if checkpoint.get("execution_strategy_implementation") != strategy_binding():
                raise ValueError("execution strategy implementation changed; start a fresh arm")
        if ordered_settings is not None:
            from .lpc_ordered import implementation_binding as ordered_implementation_binding

            if checkpoint.get("lpc_ordered_implementation") != ordered_implementation_binding():
                raise ValueError("LPC-ordered implementation changed; start a fresh arm")
        elif "lpc_ordered_state" in checkpoint:
            raise ValueError("an ordered checkpoint cannot resume as the summed objective")
        load_model_state_strict(model, checkpoint["model"])
        load_training_aux_state(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["global_step"])
        if direct_settings is not None:
            stream = checkpoint.get("native_stream", {})
            expected = torch.Generator(device=device).manual_seed(seed + 2_000_003 + start_step).get_state()
            if stream.get("scheme") != "per_attempt_seed_v1" or stream.get("next_attempt") != start_step or not torch.equal(stream.get("next_state", torch.empty(0, dtype=torch.uint8)).cpu(), expected.cpu()):
                raise ValueError("direct native random stream checkpoint mismatch")
        store.recover_metric_histories(start_step)
        if (external_settings or {}).get("lagrangian", {}).get("epoch_calibrated_pi") is not None:
            from .journals import recover_journal
            pi_journal = store.run_dir / "logs" / "epoch_calibrated_pi_updates.jsonl"
            if start_step > journal_origin_step and not pi_journal.is_file():
                raise FileNotFoundError("PI checkpoint is missing its action history")
            recover_journal(pi_journal, start_step)
            cursors = [json.loads(line)["step"] for line in pi_journal.read_text().splitlines() if line.strip()] if pi_journal.is_file() else []
            if cursors != list(range(journal_origin_step + 1, start_step + 1)):
                raise ValueError("PI action history is incomplete at checkpoint cursor")
        if direct_settings is not None:
            from .journals import recover_journal
            direct_journal = store.run_dir / "logs" / "direct_updates.jsonl"
            if start_step > journal_origin_step and not direct_journal.is_file():
                raise FileNotFoundError("direct checkpoint is missing its attempt history")
            recover_journal(direct_journal, start_step)
            cursors = ([json.loads(line)["step"] for line in direct_journal.read_text().splitlines() if line.strip()]
                       if direct_journal.is_file() else [])
            if cursors != list(range(journal_origin_step + 1, start_step + 1)):
                raise ValueError("direct attempt history is not contiguous through the checkpoint")
        torch.set_rng_state(checkpoint["rng_state"]["torch_cpu"])
        if device.type == "cuda" and checkpoint["rng_state"].get("torch_cuda"):
            torch.cuda.set_rng_state_all(checkpoint["rng_state"]["torch_cuda"])
        if scalarizer is not None and scalarizer.method == "dwa":
            if "family_scalarizer" not in checkpoint:
                raise ValueError("DWA recovery checkpoint is missing family scalarization state")
            scalarizer.load_state_dict(checkpoint["family_scalarizer"])

    if subset_manifest is not None:
        subset_path = store.run_dir / "artifacts/training_subset.json"
        if resume is not None:
            if not subset_path.is_file() or json.loads(subset_path.read_text()) != subset_manifest:
                raise ValueError("resume training subset differs from the saved selection")
            if checkpoint.get("training_subset_sha256") != subset_manifest["sha256"]:
                raise ValueError("recovery checkpoint does not bind the training subset")
        else:
            store.write_json("artifacts/training_subset.json", subset_manifest)
        store.update_manifest(
            training_subset_sha256=subset_manifest["sha256"],
            training_subset_count=len(train_dataset),
        )
    families = build_enabled_families(
        config["coherence"], train_dataset.data_spec, train_dataset.normalizer
    )
    families = {name: family.to(device) for name, family in families.items()}
    if (
        _conditional_draw_count(families) > 1
        and not model.capabilities.generative
        and not config["coherence"].get("scalable_anchored_coherence", {}).get("enabled", False)
        and scalable_artifacts is None
    ):
        raise ValueError("conditional-draw coherence requires a generative source model")
    banks: dict[str, ReferenceBank | None] = {}
    for family_name in families:
        artifact_name = (
            "coherence_reference.pt"
            if family_name == "global_distribution"
            else f"coherence_reference_{family_name}.pt"
        )
        bank_path = store.run_dir / "artifacts" / artifact_name
        banks[family_name] = _reference_bank(
            config,
            train_dataset,
            existing_path=bank_path if resume else None,
            family_name=family_name,
        )
        if banks[family_name] is not None and not bank_path.exists():
            banks[family_name].save(bank_path)
    scalable_settings = config["coherence"].get("scalable_anchored_coherence", {})
    if scalable_settings.get("enabled", False):
        increment_observer = spatial = None
        if scalable_settings.get("scale_objective") == "increment":
            from .increment_observer import prepare_increment_observer

            increment_path = store.run_dir / "artifacts" / "increment_scale.pt"
            if resume is not None and not increment_path.is_file():
                raise FileNotFoundError("resume requires the frozen TRAIN increment calibration")
            periodic_support = periodic_design(train_dataset, config)
            recorded = (
                json.loads((store.run_dir / "run_manifest.json").read_text())
                if resume is not None else None
            )
            increment_observer = prepare_increment_observer(
                train_dataset, config, device, increment_path, periodic=periodic_support,
                manifest=recorded, checkpoint=checkpoint,
            )
            if "spatial_fraction" in scalable_settings:
                spatial = SpatialObservation(
                    train_dataset, config, increment_observer[0], families["topology"].grid_shape,
                    periodic=periodic_support,
                )
                if spatial.structured:
                    families["topology"].domain_mask = train_dataset.domain.mask.to(device)
                if recorded is not None and recorded.get("sss_spatial_support") != spatial.binding:
                    raise ValueError("resume physical support differs from run manifest")
            if resume is None:
                store.update_manifest(
                    increment_sha256=increment_observer[2],
                    **({"sss_spatial_support": spatial.binding} if spatial is not None else {}),
                )
    # The native profile fits Shape on the physical online plan below. The old
    # spectral slot is retained in checkpoints without fitting an unused basis.
    fit_families = {"global_distribution": families["global_distribution"]} if native_prefit(config) else families
    family_paths = {name: store.run_dir / "artifacts" / f"{name}_family.pt" for name in families}
    if resume is not None:
        manifest = json.loads((store.run_dir / "run_manifest.json").read_text())
        expected_hashes = manifest.get("coherence_family_state_sha256s", {})
        for name, family in families.items():
            path = family_paths[name]
            if not path.is_file():
                raise FileNotFoundError(f"resume is missing coherence family artifact: {path}")
            if expected_hashes.get(name) and file_sha256(path) != expected_hashes[name]:
                raise ValueError(f"resume coherence family artifact hash mismatch: {name}")
            artifact = torch.load(path, map_location=device, weights_only=True)
            if native_prefit(config) and name == "multiscale_spectrum":
                if artifact != _bound_family_artifact(family, train_dataset, config):
                    raise ValueError("resume requires the increment-only Scale slot")
            else:
                family.load_state_artifact(artifact)
            if checkpoint is not None and name in checkpoint.get("family_states", {}):
                family.load_state_dict(checkpoint["family_states"][name])
    else:
        if hasattr(train_dataset, "domain"):
            # Native prefit fits the State bank below. Bind the exact masked receipt
            # here without invoking the legacy all-valid calibration path.
            families["global_distribution"].bind_measure_artifact(
                train_dataset.physical_measure_receipt, weights=train_dataset.physical_weights,
                mask=train_dataset.domain.mask.flatten(),
            )
        else:
            _fit_training_references(
                fit_families,
                train_dataset,
                config,
                device=device,
                structured_grid_required=model.capabilities.structured_grid_required,
            )
        _fit_source_calibrations(
            fit_families,
            source_for_fit,
            train_dataset,
            config,
            device=device,
            source_checkpoint_sha256=source_hashes_before["checkpoint"],
        )
        family_paths = {
            name: store.save_artifact(f"{name}_family.pt", _bound_family_artifact(family, train_dataset, config))
            for name, family in families.items()
        }
    if scalable_settings.get("enabled", False):
        if scalable_artifacts is not None:
            raise ValueError(
                "provide scalable artifacts through the profile or the Python API, not both"
            )
        from .scalable_fitting import _digest as prefit_digest
        from .scalable_prefit import prepare_scalable_artifacts

        artifact_path = store.run_dir / "artifacts" / "scalable_coherence.pt"
        if resume is not None and not artifact_path.is_file():
            raise FileNotFoundError("resume is missing scalable TRAIN artifact")
        scalable_artifacts, scalable_expected_provenance, fit_cost = prepare_scalable_artifacts(
            source_for_fit,
            train_dataset,
            families,
            config,
            source_sha256=source_hashes_before["checkpoint"],
            device=device,
            native_support=spatial.design.full() if native_prefit(config) else None,
            artifact_path=artifact_path,
            runs=(Path(case_dir) / "runs").resolve(),
        )
        if native_prefit(config):
            if resume is not None and manifest.get("native_prefit_sha256") != scalable_artifacts["sha256"]:
                raise ValueError("resume native prefit artifact mismatch")
            store.update_manifest(native_prefit_sha256=scalable_artifacts["sha256"])
        if fit_cost is not None:
            store.save_artifact("scalable_coherence.pt", scalable_artifacts)
            fit_cost["file_sha256"] = file_sha256(artifact_path)
            if "source_calibration" in config["coherence"]:
                fit_cost["provenance_sha256"] = prefit_digest(scalable_expected_provenance)
            store.write_json("artifacts/scalable_fit_cost.json", fit_cost)
        if scalable_settings.get("common_core") is not None:
            common_receipt = store.run_dir / "artifacts" / "common_core_receipt.json"
            receipt_hash = file_sha256(common_receipt)
            if resume is None:
                store.update_manifest(common_core_receipt_sha256=receipt_hash)
            else:
                manifest = json.loads((store.run_dir / "run_manifest.json").read_text())
                if manifest.get("common_core_receipt_sha256") != receipt_hash:
                    raise ValueError("common-core receipt changed since initial training")
    scalable_runtime = None
    if scalable_artifacts is not None:
        if any(
            config["optimization"].get(k) is not None
            for k in ("lpc_ordered", "execution_strategy", "fast_lagrangian")
        ):
            raise ValueError("scalable coherence requires all families at every update")
        if config["coherence"].get("family_balance", {}).get("mode", "none") != "none":
            raise ValueError(
                "scalable coherence uses its own internal calibration; family_balance must be none"
            )
        scalable_objective = config.get("objectives", {}).get("coherence", {})
        if (
            not scalable_objective.get("enabled", False)
            or float(scalable_objective.get("weight", 0.0)) <= 0
        ):
            raise ValueError("scalable coherence objective must have positive enabled weight")
        if set(families) != {"global_distribution", "multiscale_spectrum", "topology"}:
            raise ValueError("scalable coherence requires State, Scale and Shape families")
        if any(f.target_use != "paired_supervised" for f in families.values()):
            raise ValueError("scalable coherence requires matched paired TRAIN endpoints")
        schedule = config["coherence"]["schedule"]
        if (
            int(schedule.get("start_epoch", 1)) != 1
            or int(schedule.get("every_n_steps", 1)) != 1
            or int(schedule.get("weight_warmup_epochs", 0))
        ):
            raise ValueError("scalable coherence requires an active shared rollout on every update")
        if scalable_expected_provenance is None:
            raise ValueError("scalable coherence requires live expected provenance")
        from .scalable_runtime import ScalableRuntime

        position_declaration = scalable_settings.get("position_artifact")
        if position_declaration is not None:
            from .scalable_prefit import attach_position_artifact

            scalable_artifacts = attach_position_artifact(scalable_artifacts, position_declaration)
        scalable_runtime = ScalableRuntime(
            scalable_artifacts,
            families,
            increment_observer=increment_observer,
            spatial=spatial,
            steps_per_epoch=post_training_steps_per_epoch(config, len(train_dataset)),
            expected_provenance=scalable_expected_provenance,
            seed=seed + 800048,
            scoring_mode="conditional" if model.capabilities.generative else "deterministic",
            allocation_mode=scalable_settings.get("allocation", {}).get("mode"),
            uniform_epochs=int(scalable_settings.get("allocation", {}).get("uniform_epochs", 0)),
            condition_query_groups=int(scalable_settings.get("condition_query_groups", 1)),
            scale_objective=scalable_settings.get("scale_objective", "composite"),
            scale_additive_mode=scalable_settings.get("scale_additive_mode", "sampled"),
            scale_joint_kappa=scalable_settings.get("scale_joint_kappa", 1.0),
            shape_mixture=scalable_settings.get("shape_mixture"),
        )
        # Observational capture has a separate append contract, so an unchanged
        # historical run retains its exact saved epoch columns and RNG streams.
        scalable_runtime.capture_score_components = bool(capture_score_components)
        prefit_declaration = scalable_settings.get("common_prefit")
        if prefit_declaration is not None:
            prefit_path = Path(prefit_declaration["path"])
            if file_sha256(prefit_path) != prefit_declaration["sha256"]:
                raise ValueError("common prefit artifact hash mismatch")
            prefit = json.loads(prefit_path.read_text(encoding="utf-8"))
            binding = prefit.get("binding", {})
            for key in ("source_checkpoint_sha256", "normalizer_sha256", "support_sha256", "field_order", "sample_ids"):
                if binding.get(key) != scalable_artifacts["provenance"].get(key):
                    raise ValueError(f"common prefit binding differs: {key}")
            from ..coherence.adaptive_fitting import validate_bank_target_binding

            validate_bank_target_binding(binding, scalable_runtime.bank)
            scalable_runtime.calibration.load_prefit(prefit)
        if checkpoint is not None:
            if "scalable_runtime" not in checkpoint:
                raise ValueError("resume checkpoint lacks scalable runtime state")
            scalable_runtime.load_state_dict(checkpoint["scalable_runtime"])
            if scalable_runtime.step != start_step:
                raise ValueError("scalable runtime checkpoint cursor mismatch")
            from .journals import recover_journal

            journal_path = store.run_dir / "logs" / "scalable_updates.jsonl"
            if start_step > journal_origin_step and not journal_path.is_file():
                raise FileNotFoundError("scalable checkpoint is missing its update history")
            recover_journal(journal_path, start_step)
            if journal_path.is_file():
                cursors = [
                    json.loads(line)["step"]
                    for line in journal_path.read_text().splitlines()
                    if line.strip()
                ]
                if cursors != list(range(journal_origin_step + 1, start_step + 1)):
                    raise ValueError("scalable update history is incomplete at checkpoint cursor")
            coupling_path = store.run_dir / "metrics" / "training_coupling.jsonl"
            if start_step > journal_origin_step and not coupling_path.is_file():
                raise FileNotFoundError("scalable checkpoint is missing training coupling history")
            recover_journal(coupling_path, start_step)
            if coupling_path.is_file():
                cursors = [json.loads(line)["step"] for line in coupling_path.read_text().splitlines() if line.strip()]
                if cursors != list(range(journal_origin_step + 1, start_step + 1)):
                    raise ValueError("training coupling history is incomplete at checkpoint cursor")
        train_dataset.scalable_runtime = scalable_runtime
    elif checkpoint is not None and "scalable_runtime" in checkpoint:
        raise ValueError("scalable checkpoint requires its original TRAIN artifacts")
    dispersion = config["optimization"].get("multitask", {}).get("member_dispersion_floor")
    if dispersion is not None:
        from .member_dispersion import load_dispersion_reference, member_dispersion_penalty

        compute = config["coherence"]["compute_budget"]
        if (scalable_runtime is None or not model.capabilities.generative
                or not model.capabilities.structured_grid_required or compute.get("query_policy") != "fixed_shared"
                or _conditional_draw_count(families) != 2):
            raise ValueError("member dispersion floor requires structured J2 with fixed scalable queries")
        dispersion_reference = load_dispersion_reference(
            dispersion, scalable_runtime.artifacts["provenance"],
            fixed_query_indices(math.prod(train_dataset.data_spec.logical_shape),
                                fidelity_point_count(config), seed=_coherence_query_seed(config)),
            device,
        )
    calibration_path = store.run_dir / "artifacts" / "coherence_calibration.json"
    if resume is None:
        calibration = _calibrate_family_balance(
            model,
            train_dataset,
            families,
            banks,
            config,
            device=device,
            source_hashes_before=source_hashes_before,
        )
        if constrained:
            calibration["topology_components"] = _calibrate_topology_components(
                model,
                train_dataset,
                families,
                banks,
                config,
                device,
                source_hashes_before["checkpoint"],
            )
        if constrained:
            store.write_json(
                "artifacts/topology_optimizer_source.json", optimizer_source_snapshot()
            )
        store.write_json("artifacts/coherence_calibration.json", calibration)
    else:
        if not calibration_path.is_file():
            raise FileNotFoundError("resume is missing artifacts/coherence_calibration.json")
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        calibration_hash = file_sha256(calibration_path)
        manifest = json.loads((store.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("coherence_calibration_sha256") != calibration_hash:
            raise ValueError("resume coherence calibration artifact hash mismatch")
        if checkpoint is None or checkpoint.get("coherence_calibration_sha256") != calibration_hash:
            raise ValueError("resume checkpoint does not bind the exact coherence calibration")
        if calibration.get("source_checkpoint_sha256") != source_hashes_before["checkpoint"]:
            raise ValueError("resume coherence calibration source checkpoint hash mismatch")
        if calibration.get("mode") != config["coherence"].get("family_balance", {}).get(
            "mode", "none"
        ):
            raise ValueError("resume coherence family-balance mode mismatch")
        if checkpoint.get("family_scales") != calibration.get("resolved_scales"):
            raise ValueError("resume checkpoint family scales differ from calibration artifact")
    family_scales = {name: float(calibration["resolved_scales"][name]) for name in families}
    if external_settings is not None:
        schedule_kwargs = {}
        if external_settings.get("lagrangian", {}).get("control_schedule") == "lr_warmup_smoothstep":
            schedule_kwargs["model_lr_warmup_epochs"] = config["optimization"]["lr_warmup"]["epochs"]
        declaration = config["optimization"]["multitask"].get("fidelity_budget", {}).get("reference_artifact")
        reference_config = calibration_config(config)
        reference_binding = _fidelity_reference_binding(
            reference_config, train_dataset, source_hashes_before, source_metadata, scalable_runtime, family_scales
        ) if scalable_runtime is not None else None
        if checkpoint is None:
            ordered_means = {} if ordered_settings is not None else None
            if declaration is not None:
                if ordered_means is not None or reference_binding is None:
                    raise ValueError("shared fidelity reference requires scalable unordered policy")
                reference, reference_report = _load_shared_fidelity_reference(declaration, reference_binding)
                reference_report = {**reference_report, "loaded_from": dict(declaration)}
            else:
                if source_panel_calibration:
                    if ordered_means is not None or scalable_runtime is None:
                        raise ValueError("source-panel calibration requires scalable unordered policy")
                    from .round12_source_calibration import calibrate_cached_point_source

                    reference, reference_report = calibrate_cached_point_source(
                        source_for_fit, train_dataset, families, config, family_scales, device,
                        scalable_runtime, store.run_dir / "artifacts" / "source_panel.pt",
                        store.run_dir / "artifacts" / "source_panel_complement.pt",
                    )
                else:
                    settings = config["coherence"].get("source_calibration")
                    component_bindings, reused = None, {}
                    if settings is not None and reference_binding is not None:
                        component_bindings = source_fidelity_components(
                            reference_config, reference_binding,
                            members=_conditional_draw_count(families) if model.capabilities.generative else 1,
                            train_split=train_split_record(train_dataset),
                        )
                        if settings.get("fidelity_artifact") is not None:
                            reused = load_fidelity_components(
                                settings["fidelity_artifact"], component_bindings, train_dataset,
                            )
                    reference, reference_report = _calibrate_fidelity_budget(
                        source_for_fit, train_dataset, families, banks, reference_config, family_scales, device,
                        family_means=ordered_means, scalable_runtime=scalable_runtime, reused=reused,
                    )
                    if component_bindings is not None:
                        reference_report["component_bindings"] = component_bindings
                        reference_report["reused_components"] = {
                            key: dict(settings["fidelity_artifact"]) for key in reused
                        }
                if reference_binding is not None:
                    reference_report["binding"] = reference_binding
            store.write_json("artifacts/fidelity_budget_reference.json", reference_report)
            policy = ExternalPolicy(external_settings, reference, device, **schedule_kwargs)
        else:
            saved_policy = checkpoint["external_policy"]
            reference = _budget_from_state(saved_policy["reference"])
            if reference_binding is not None:
                stored_report = json.loads((store.run_dir / "artifacts/fidelity_budget_reference.json").read_text())
                if stored_report.get("binding") != reference_binding or stored_report.get("reference") != saved_policy["reference"]:
                    raise ValueError("resumed fidelity reference scientific binding differs")
                if declaration is not None:
                    shared, _ = _load_shared_fidelity_reference(declaration, reference_binding)
                    if shared.state_dict() != reference.state_dict():
                        raise ValueError("resumed shared fidelity reference differs")
            policy = ExternalPolicy(external_settings, reference, device, **schedule_kwargs)
        if int(fast_settings.get("coefficient_interval", 1)) > 1:
            from .periodic_config import PeriodicConfigState

            policy.periodic_config = PeriodicConfigState(
                interval=int(fast_settings["coefficient_interval"]),
                compatibility_key=json.dumps(fast_settings, sort_keys=True),
            )
        if checkpoint is not None:
            policy.load_state_dict(saved_policy)
            if (external_settings.get("lagrangian", {}).get("control_schedule") is not None
                    and policy.completed_updates != start_step):
                raise ValueError("scheduled fidelity recovery PI cursor differs from accepted model updates")
        if ordered_settings is not None:
            from .lpc_ordered import LPCOrderedReference, LPCOrderedState

            ordered_path = store.run_dir / "artifacts/lpc_ordered_reference.json"
            if checkpoint is None:
                ordered_reference = LPCOrderedReference.from_means(
                    ordered_means,
                    source_sha256=source_hashes_before["checkpoint"],
                    denominator_floor=float(ordered_settings.get("denominator_floor", 1e-8)),
                )
                store.write_json(
                    "artifacts/lpc_ordered_reference.json",
                    {
                        "reference": ordered_reference.state_dict(),
                        "settings": dict(ordered_settings),
                        "source_checkpoint_sha256": source_hashes_before["checkpoint"],
                        "calibration": "same full-descriptor SOURCE TRAIN draws as fidelity/C0; no extra forward",
                    },
                )
            else:
                if file_sha256(ordered_path) != checkpoint.get("lpc_ordered_reference_sha256"):
                    raise ValueError("ordered recovery reference artifact changed")
                ordered_report = json.loads(ordered_path.read_text())
                if (
                    ordered_report["settings"] != dict(ordered_settings)
                    or ordered_report["source_checkpoint_sha256"]
                    != source_hashes_before["checkpoint"]
                ):
                    raise ValueError("ordered recovery reference/source settings changed")
                ordered_reference = LPCOrderedReference.from_state_dict(ordered_report["reference"])
            policy.lpc_ordered = LPCOrderedState(
                ordered_reference,
                dual_lr=float(ordered_settings.get("dual_lr", 0.01)),
                device=device,
            )
            policy.lpc_ordered_reference_sha256 = file_sha256(ordered_path)
            if checkpoint is not None:
                policy.lpc_ordered.load_state_dict(checkpoint["lpc_ordered_state"])
                if policy.lpc_ordered.completed_updates != start_step:
                    raise ValueError(
                        "ordered recovery dual cursor differs from accepted model updates"
                    )
                if policy.completed_updates != start_step:
                    raise ValueError(
                        "ordered recovery field dual cursor differs from model updates"
                    )
    if prepare_only:
        store.update_manifest(
            source_kind=source_metadata["kind"], source_hashes=source_hashes_before,
            source_metadata=source_metadata, dataset_path=str(train_dataset.path),
            dataset_fingerprint=dataset_fingerprint(train_dataset.path),
            coherence_family_state_sha256s={name: file_sha256(path) for name, path in family_paths.items()},
            coherence_families=list(families), coherence_family_scales=family_scales,
            coherence_calibration_sha256=file_sha256(calibration_path),
            source_immutable_verified=source_hashes(config) == source_hashes_before,
        )
        store.set_status("prepared", training_updates=0)
        train_dataset.close()
        return store.run_dir
    execution_runtime = None
    if strategy_settings.get("enabled", False):
        from .execution_strategy.runtime import ExecutionRuntime

        execution_runtime = ExecutionRuntime(
            config,
            state=None if checkpoint is None else checkpoint["execution_strategy"],
            start_step=start_step,
            steps_per_epoch=post_training_steps_per_epoch(config, len(train_dataset)),
        )
        execution_runtime.bind_reference(reference)
        policy.execution_runtime = execution_runtime
        if checkpoint is None:
            store.write_json("artifacts/execution_strategy.json", strategy_settings)
    controller = None
    if constrained:
        if "topology_components" not in calibration:
            raise ValueError("constrained resume is missing component calibration")
        if (
            calibration["topology_components"]["optimizer_source_sha256"]
            != optimizer_source_digest()
        ):
            raise ValueError("constrained optimizer implementation changed; start a new experiment")
        families["topology"].component_calibration = calibration["topology_components"]
        if resume is not None and "component_controller" not in checkpoint:
            raise ValueError("constrained resume is missing optimizer controller state")
        controller_type = (
            RegularizedTopologyAdam
            if config["optimization"].get("gradient_balance") == "topology_regularized"
            else ComponentConstrainedAdam
        )
        controller = controller_type(
            model,
            optimizer,
            constraint_settings(config),
            state=checkpoint["component_controller"] if resume is not None else None,
        )
        if controller.counts["attempted"] != start_step:
            raise ValueError("constrained optimizer attempt count differs from recovery step")
        if resume is not None:
            restore_constraint_audit(
                store.run_dir / "metrics" / "constraint_updates.jsonl", start_step
            )
    calibration_hash = file_sha256(calibration_path)
    store.save_artifact("normalization.pt", train_dataset.normalizer.state_dict())
    store.write_json("artifacts/trainable_parameters.json", {"names": list(trainable_names)})
    store.write_json("artifacts/split_manifest.json", train_split_record(train_dataset))
    store.update_manifest(
        source_kind=source_metadata["kind"],
        source_checkpoint=str(source_checkpoint_path(config)),
        source_hashes=source_hashes_before,
        source_metadata=source_metadata,
        effective_child_ema_enabled=getattr(model, "_ema", None) is not None,
        inherited_base_keys=config.get("source", {}).get("inherited_base_keys", []),
        config_origins=config.get("source", {}).get("config_origins", {}),
        trainable_scope=config["trainable"],
        trainable_parameter_names=list(trainable_names),
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        differentiable_adapter=(
            "rectified_flow"
            if hasattr(model, "sample_source") and hasattr(model, "velocity")
            else "native_reconstruction"
        ),
        dataset_path=str(train_dataset.path),
        dataset_fingerprint=dataset_fingerprint(train_dataset.path),
        reference_bank_sha256=(
            None
            if banks.get("global_distribution") is None
            else banks["global_distribution"].digest()
        ),
        reference_bank_sha256s={
            name: None if bank is None else bank.digest() for name, bank in banks.items()
        },
        coherence_family_state_sha256=(
            file_sha256(family_paths["global_distribution"])
            if set(family_paths) == {"global_distribution"}
            else None
        ),
        coherence_family_state_sha256s={
            name: file_sha256(path) for name, path in family_paths.items()
        },
        coherence_families=list(families),
        coherence_calibration_sha256=calibration_hash,
        coherence_family_scales=family_scales,
        coherence_family_balance_mode=calibration["mode"],
    )

    external_assessment = bool(config.get("evaluation", {}).get("external_assessment", False))
    evaluation_split = config.get("evaluation", {}).get("split", "validation")
    evaluation_dataset = evaluation_manifest = before_metrics = source_metrics = None
    if not external_assessment:
        evaluation_split = config.get("evaluation", {}).get("split", "validation")
        evaluation_dataset = open_field_dataset(
            config["dataset"], split=evaluation_split, normalizer=train_dataset.normalizer
        )
        protocol = sensor_protocol_from_config(config)
        evaluation_batch = _build_evaluation_batch(evaluation_dataset, config, protocol, device)
        comparison_batch = _build_comparison_batch(evaluation_batch, config)
        if any(
            getattr(family, "strategy", None) == "cubical_persistence" for family in families.values()
        ):
            contract_batch = (
                evaluation_batch if model.capabilities.structured_grid_required else comparison_batch
            )
            report = verify_rollout_contract(
                model, _without_target(_slice_batch(contract_batch, 1)), config
            )
            store.write_json("evaluation/rollout_contract.json", report)
        # Bind sensors and the exact fixed comparison queries into one replayable
        # evaluation contract. The complete batch remains available only for
        # structured-model reconstruction before gathering these comparison IDs.
        evaluation_manifest = manifest_from_batch(
            comparison_batch, evaluation_dataset.path, evaluation_split
        )
        evaluation_manifest.save(store.run_dir / "artifacts" / "evaluation_sensor_manifest.json")
        query_path = store.save_artifact(
            "evaluation_query_indices.pt",
            {"query_indices": comparison_batch.metadata.get("query_indices")},
        )
        store.update_manifest(evaluation_query_indices_sha256=file_sha256(query_path))
        before_metrics = None
        if resume is None:
            before_metrics = _evaluate(
                source_for_fit if separate_source_law else model,
                evaluation_batch,
                comparison_batch,
                families,
                banks,
                train_dataset.field_names,
                config,
                normalizer=train_dataset.normalizer,
                family_scales=family_scales,
                scalable_runtime=scalable_runtime,
            )
            before_metrics["sensor_manifest_sha256"] = evaluation_manifest.digest()
            store.write_json("evaluation/before.json", before_metrics)
        source_metrics = (
            before_metrics
            if before_metrics is not None
            else json.loads((store.run_dir / "evaluation" / "before.json").read_text(encoding="utf-8"))
        )
    # Evaluation initializes geometry-dependent fixed artifacts. Persist those
    # exact tensors rather than the empty lazy-construction placeholders.
    family_paths = {
        name: store.save_artifact(f"{name}_family.pt", _bound_family_artifact(family, train_dataset, config))
        for name, family in families.items()
    }
    store.update_manifest(
        coherence_family_state_sha256s={
            name: file_sha256(path) for name, path in family_paths.items()
        }
    )

    batch_size = int(config["optimization"].get("batch_size", 1))
    epochs = int(config["optimization"].get("epochs", 1))
    if scalable_runtime is not None and epochs < 10 and max_steps is None:
        raise ValueError(
            "scalable coherence requires at least 10 epochs to freeze calibration; use max_steps only for a truncated qualification"
        )
    fraction = float(config["optimization"].get("train_fraction", 1.0))
    if not 0.0 < fraction <= 1.0:
        raise ValueError("optimization.train_fraction must lie in (0,1]")
    steps_per_epoch = post_training_steps_per_epoch(config, len(train_dataset))
    configured_steps = origin_step + epochs * steps_per_epoch
    execution_steps = (configured_steps if execution_end_epoch is None else
                       origin_step + execution_end_epoch * steps_per_epoch)
    execution_metadata = ({} if execution_end_epoch is None else
                          {"execution_end_epoch": execution_end_epoch,
                           "execution_steps": execution_steps})
    execution_probe_batches = []
    if execution_runtime is not None:
        from .execution_strategy.audit import preserve_rng_and_modes

        with preserve_rng_and_modes(model):
            probe_source = build_training_batch_source(
                train_dataset,
                iter_unique_batch_indices(
                    len(train_dataset),
                    2,
                    batch_size,
                    generator=torch.Generator().manual_seed(700313),
                ),
                config,
                query_points=fidelity_point_count(config),
                device=device,
                start_step=0,
            )
            try:
                execution_probe_batches = list(probe_source)
            finally:
                probe_source.close()
    final_step = (
        min(execution_steps, start_step + max_steps) if max_steps is not None else execution_steps
    )
    if stop_at_epoch is not None:
        final_step = origin_step + stop_at_epoch * steps_per_epoch
    # A preemption can leave the terminal checkpoint intact but interrupt
    # reporting. Resuming that checkpoint must finish evaluation without
    # replaying an optimizer update or changing the configured training budget.
    reporting_only = resume is not None and start_step == execution_steps
    if start_step > execution_steps or (start_step >= final_step and not reporting_only):
        raise ValueError("post-training would perform no optimizer steps")
    index_generator = torch.Generator(device="cpu").manual_seed(seed + 17)
    if checkpoint is not None:
        index_generator.set_state(checkpoint["rng_state"]["index_generator"])
    full_pass = config["optimization"].get("sampling") == "full_pass"
    if epoch_batch_sizes is not None:
        from ..data.topology_subset import iter_shuffled_epoch_indices

        sampled_indices = iter_shuffled_epoch_indices(
            len(train_dataset), final_step - start_step, epoch_batch_sizes,
            seed=seed + 17, start_step=start_step,
        )
        epoch_recording = {
            "epoch_definition": "random_subset_without_replacement",
            "samples_per_reporting_epoch": sum(epoch_batch_sizes),
            "reporting_epoch_batch_sizes": list(epoch_batch_sizes),
        }
    elif full_pass:
        from ..data.topology_subset import iter_full_pass_indices

        sampled_indices = iter_full_pass_indices(
            len(train_dataset),
            final_step - start_step,
            batch_size,
            seed=seed + 17,
            start_step=start_step,
        )
        epoch_recording = {
            "epoch_definition": (
                "fixed_updates_continuous_subset_passes"
                if "steps_per_epoch" in config["optimization"] else "full_subset_pass"
            ),
            "batches_per_dataset_pass": math.ceil(len(train_dataset) / batch_size),
        }
    else:
        sampled_indices = iter_unique_batch_indices(
            len(train_dataset), final_step - start_step, batch_size,
            # Prefetch has its own cursor. Recovery records completed updates only.
            generator=torch.Generator(device="cpu").set_state(index_generator.get_state()),
        )
        epoch_recording = {
            "epoch_definition": "fractional_random_batches",
            "batches_per_dataset_pass": math.ceil(len(train_dataset) / batch_size),
        }
    query_points = (
        None
        if native_rollout(model, config)
        else fidelity_point_count(config)
    )
    batch_source = build_training_batch_source(
        train_dataset,
        sampled_indices,
        config,
        query_points=query_points,
        device=device,
        start_step=start_step,
    )
    store.update_manifest(
        training_data_strategy=batch_source.strategy,
        training_dataset_logical_bytes=dataset_field_bytes(train_dataset),
        steps_per_epoch=steps_per_epoch,
        **epoch_recording,
    )
    if initial_model_checkpoint is not None:
        initial_path = Path(initial_model_checkpoint).resolve(strict=True)
        initial_weights = load_project_checkpoint(initial_path)
        if initial_weights.get("source_checkpoint_sha256") != source_hashes_before["checkpoint"]:
            raise ValueError("model-only initialization is bound to a different SOURCE")
        # All SOURCE fitting is complete. Replace model tensors while the new
        # optimizer, controller, random streams and recording clock are still fresh.
        load_model_state_strict(model, initial_weights["model"])
        store.update_manifest(model_only_initialization={
            "checkpoint": str(initial_path), "sha256": file_sha256(initial_path),
            "source_checkpoint_sha256": source_hashes_before["checkpoint"],
        })
    store.set_status("running", start_step=start_step, final_step=final_step, **execution_metadata)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    training_started = perf_counter()
    post_training_mode(model, config)
    monitor = TrainingMonitor(
        store.run_dir,
        start_step=start_step,
        final_step=final_step,
        configured_steps=execution_steps,
        steps_per_epoch=steps_per_epoch,
        description=f"post:{config['model']['name']}",
        enabled=bool(config["runtime"].get("progress", True)),
        plot_every_steps=int(config["runtime"].get("plot_every_steps", 10)),
        resume_state=None if checkpoint is None else checkpoint.get("training_monitor"),
        origin_step=origin_step,
    )
    train_dataset.training_monitor = monitor
    component_recorder = None
    if capture_score_components:
        if scalable_runtime is None:
            raise ValueError("sampled A/R/S capture requires the existing scalable executor")
        from .training_score_components import ScoreComponentRecorder
        component_recorder = ScoreComponentRecorder(store.run_dir, start_step=start_step,
                                                    steps_per_epoch=steps_per_epoch)
    if fork_origin:
        train_dataset.fork_origin = fork_origin
    preview = TrainingReconstructionPreview(
        config,
        store=store,
        steps_per_epoch=steps_per_epoch,
        device=device,
    )
    checkpoint_manager = PeriodicCheckpointManager(
        config,
        store=store,
        steps_per_epoch=steps_per_epoch,
        origin_step=origin_step,
    )
    panel_metrics_cache = {}
    if not external_assessment and policy is not None and checkpoint_manager.selection_metric == "reconstruction_mse":

        def evaluate_endpoint_panel(step):
            metrics = _evaluate(
                model,
                evaluation_batch,
                comparison_batch,
                families,
                banks,
                train_dataset.field_names,
                config,
                normalizer=train_dataset.normalizer,
                family_scales=family_scales,
                scalable_runtime=scalable_runtime,
            )
            metrics["sensor_manifest_sha256"] = evaluation_manifest.digest()
            if evaluation_split == "train" and step % steps_per_epoch == 0:
                store.write_json(
                    f"evaluation/train_core_epoch_{(step-origin_step) // steps_per_epoch:03d}.json",
                    {"global_step": step, "epoch": (step-origin_step) // steps_per_epoch, "metrics": metrics},
                )
            panel_metrics_cache.clear()
            panel_metrics_cache[step] = metrics
            return {"metrics": metrics}

        checkpoint_manager.panel_evaluator = evaluate_endpoint_panel
    if not external_assessment and checkpoint_manager.selection_metric == "topology_with_fidelity":

        def evaluate_panel(step):
            metrics = (
                source_metrics
                if step == 0
                else _evaluate(
                    model,
                    evaluation_batch,
                    comparison_batch,
                    families,
                    banks,
                    train_dataset.field_names,
                    config,
                    normalizer=train_dataset.normalizer,
                    family_scales=family_scales,
                    scalable_runtime=scalable_runtime,
                )
            )
            metrics["sensor_manifest_sha256"] = evaluation_manifest.digest()
            panel_metrics_cache.clear()
            panel_metrics_cache[step] = metrics
            return topology_selection_report(source_metrics, metrics, config["posttrain_fidelity"])

        checkpoint_manager.panel_evaluator = evaluate_panel
        if resume is None:
            # The unchanged source is a valid candidate. Never fall back to an
            # ineligible child if every post-training checkpoint degrades fidelity.
            checkpoint_manager.save(
                _post_checkpoint_payload(
                    model,
                    optimizer,
                    global_step=0,
                    config=config,
                    train_dataset=train_dataset,
                    families=families,
                    source_hashes_before=source_hashes_before,
                    index_generator=index_generator,
                    device=device,
                    config_sha256=store.config_hash,
                    coherence_calibration_sha256=calibration_hash,
                    family_scales=family_scales,
                    controller=controller,
                    scalarizer=scalarizer,
                    policy=policy,
                ),
                model=model,
                preview=preview,
                global_step=0,
                fallback_metric=0.0,
                force=True,
            )
    if resume is None and config.get("checkpointing", {}).get("save_epoch_zero", False):
        # Capture the fully materialized child, references and random streams
        # after setup and before the first optimizer or query-policy update.
        initial_path = store.save_checkpoint(
            "epoch_000",
            _post_checkpoint_payload(
                model, optimizer, global_step=0, config=config,
                train_dataset=train_dataset, families=families,
                source_hashes_before=source_hashes_before, index_generator=index_generator,
                device=device, config_sha256=store.config_hash,
                coherence_calibration_sha256=calibration_hash, family_scales=family_scales,
                controller=controller, scalarizer=scalarizer, policy=policy,
            ),
        )
        store.update_manifest(epoch_zero_checkpoint_sha256=file_sha256(initial_path))
        _record_checkpoint_clock(store.run_dir, 0, 0, initial_path)
        if not external_assessment and evaluation_split == "train":
            store.write_json(
                "evaluation/train_core_epoch_000.json",
                {"global_step": 0, "epoch": 0, "metrics": source_metrics},
            )
    # A budget pause can coincide with a milestone. Its weights are saved at
    # once, while the expensive panel waits until the resumed budget permits it.
    manifest = json.loads((store.run_dir / "run_manifest.json").read_text())
    if resume is not None and manifest.get("pending_panel_step") == start_step:
        if budget_stop_requested is not None and budget_stop_requested(start_step, store.run_dir):
            batch_source.close()
            monitor.close(checkpoint_checked=False, best_checkpoint_saved=False)
            preview.close()
            store.set_status("budget_paused", global_step=start_step,
                             configured_steps=configured_steps, steps_per_epoch=steps_per_epoch,
                             **execution_metadata,
                             reporting_epoch=(start_step-origin_step) / steps_per_epoch,
                             absolute_reporting_epoch=start_step / steps_per_epoch,
                             source_immutable_verified=True)
            train_dataset.close()
            if evaluation_dataset is not None:
                evaluation_dataset.close()
            return store.run_dir
        checkpoint_manager.save(
            _post_checkpoint_payload(
                model, optimizer, global_step=start_step, config=config,
                train_dataset=train_dataset, families=families,
                source_hashes_before=source_hashes_before, index_generator=index_generator,
                device=device, config_sha256=store.config_hash,
                coherence_calibration_sha256=calibration_hash, family_scales=family_scales,
                controller=controller, scalarizer=scalarizer, policy=policy,
            ), model=model, preview=preview, global_step=start_step, fallback_metric=0.0,
        )
        if checkpoint_manager.milestone_due(start_step):
            _record_checkpoint_clock(store.run_dir, (start_step-origin_step) // steps_per_epoch, start_step,
                                     _phase_milestone_path(store.run_dir, start_step, steps_per_epoch, origin_step))
        store.update_manifest(pending_panel_step=None)
    last_coherence_loss = None
    record_batch_wait = direct_settings is not None or (
        (multitask or {}).get("fidelity_budget", {}).get("reference_law")
        == "training_selected_complement_v1"
    )
    batch_wait_started = perf_counter() if record_batch_wait else None
    for offset, batch in enumerate(batch_source):
        data_wait_seconds = (perf_counter() - batch_wait_started) if batch_wait_started is not None else None
        if direct_settings is not None:
            step_started = perf_counter()
        global_step = start_step + offset
        if not full_pass and epoch_batch_sizes is None:
            torch.randperm(len(train_dataset), generator=index_generator)
        epoch = (global_step - origin_step) // steps_per_epoch + 1
        if scalable_runtime is not None and (direct_settings is None or direct_safeguarded):
            scalable_runtime.begin_step(global_step)
        post_training_mode(model, config)
        if direct_settings is None:
            step_started = perf_counter()
        scheduled_lr = _scheduled_model_lr(config["optimization"], global_step, steps_per_epoch)
        if scheduled_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = scheduled_lr
        if direct_settings is not None:
            from ..models.flows.pointcloud.adapters.gl_rbf_cq_adapter import _generator_rng_context
            native_seed = seed + 2_000_003 + global_step
            native_generator = torch.Generator(device=device).manual_seed(native_seed)
            with _generator_rng_context(native_generator, device):
                data_loss = model.training_loss(batch).total
            from .scalable_fitting import _digest
            direct_native_coupling = {
                "sample_ids": list(batch.sample_ids),
                "observation_sha256": _digest([batch.obs_indices, batch.obs_field_ids, batch.obs_coords, batch.obs_values, batch.obs_valid_mask]),
                "query_sha256": _digest([batch.metadata.get("query_indices"), batch.query_coords, batch.query_valid_mask]),
                "native_seed": native_seed,
                "native_generator_state_after_sha256": _digest(native_generator.get_state()),
            }
        else:
            data_loss = (
                torch.zeros((), device=device)
                if constrained or policy is not None
                else model.training_loss(batch).total
            )
        every = int(config["coherence"]["schedule"].get("every_n_steps", 1))
        coherence_weight = _coherence_weight(config, global_step // steps_per_epoch + 1)
        coherence_active = coherence_weight > 0 and global_step % every == 0
        if direct_settings is not None:
            coherence_active = direct_safeguarded
        retention_active = (
            any(
                config["objectives"].get(name, {}).get("enabled", False)
                for name in ("endpoint", "source_anchor")
            )
            and global_step % every == 0
        )
        row: dict[str, Any] = {
            "step": global_step + 1,
            "epoch": epoch,
            "data_loss": 0.0 if policy is not None else float(data_loss.detach().cpu()),
            "native_data_loss": None if policy is not None else float(data_loss.detach().cpu()),
            "data_retention_objective": (
                "native_plus_endpoint_retention"
                if retention_active
                else "model_native_training_loss"
            ),
            "coherence_applied": coherence_active,
            "coherence_weight": coherence_weight,
        }
        if coherence_active or retention_active:
            step_context = {} if constrained else None
            endpoint_context = {} if policy is not None or scalable_runtime is not None else None
            endpoint_boundary = None
            if coherence_aggregator is not None and coherence_aggregator.family_vjp in {
                "factored", "joint_selected_family_field"
            }:
                if policy is None or policy.method != "lagrangian" or constrained or retention_active or getattr(policy, "periodic_config", None) is not None:
                    raise ValueError("factored VJP requires fresh ConFIG, lagrangian feedback and endpoint-only objectives")
                from .multitask import EndpointBoundary
                endpoint_boundary = EndpointBoundary()
            retention_losses: dict[str, torch.Tensor] = {}
            raw_family_losses = {} if scalarizer is not None or direct_safeguarded else None
            rollout_generator = torch.Generator(device=device).manual_seed(
                seed + 1_000_003 + global_step
            )
            execution = (
                execution_runtime.decision(global_step)
                if execution_runtime is not None
                else training_execution(config, global_step)
            )
            result, reference_ids = _coherence_objective(
                model,
                batch,
                families,
                banks,
                config,
                step=global_step,
                generator=rollout_generator,
                family_scales=family_scales,
                retention_losses=retention_losses,
                source_anchor_model=source_anchor_model,
                step_context=step_context,
                family_losses=raw_family_losses,
                endpoint_context=endpoint_context,
                execution=execution,
                scalable_runtime=scalable_runtime,
                endpoint_boundary=endpoint_boundary,
            )
            if global_step == start_step and hasattr(model, "prepare_paired_rollout"):
                store.update_manifest(paired_rollout_execution=(
                    "accelerated" if endpoint_context and "paired_rollout" in endpoint_context else "reference"
                ))
            if scalable_runtime is not None:
                from .scalable_fitting import _digest

                selected = endpoint_context["coupling_selected_batch"]
                actual_coupling = {
                    "schema": "training_endpoint_coupling_v1",
                    "step": global_step + 1,
                    "sample_ids": list(selected.sample_ids),
                    "observation_sha256": _digest([selected.obs_indices, selected.obs_field_ids, selected.obs_values, selected.obs_valid_mask]),
                    "query_sha256": _digest([selected.metadata.get("query_indices"), selected.query_coords, selected.query_valid_mask]),
                    "member_seeds": [_conditional_draw_seed(seed + 1_000_003 + global_step, member) for member in range(len(endpoint_context["members"]))],
                    "first_member_generator_state_sha256": endpoint_context["rollout_generator_state_sha256"],
                }
                if getattr(scalable_runtime, "spatial", None) is not None:
                    actual_coupling["sss_spatial_support"] = scalable_runtime.spatial.record
            for name, loss in retention_losses.items():
                # Retention has the same sparse cadence as the shared rollout.
                factor = (
                    every if config["coherence"]["schedule"].get("interval_rescale", False) else 1
                )
                data_loss = data_loss + factor * float(config["objectives"][name]["weight"]) * loss
                row[f"{name}_retention_loss"] = float(loss.detach().cpu())
            if retention_losses:
                del loss
            if policy is None:
                row["data_loss"] = float(data_loss.detach().cpu())
            coherence_loss = result.scalar_loss
            coherence_objectives = None
            if execution is not None and any(
                family_execution(execution, name)[1] != 1.0 for name in families
            ):
                # The scalar route can omit T entirely; do not feed a dummy
                # zero task to the scalarizer or internal ConFIG.
                coherence_loss = result.scalar_loss
                row["family_scalarization"] = {"method": "fixed_sum", "sampled": True}
            elif scalarizer is not None and coherence_active:
                family_objective, scalarization = scalarizer(
                    raw_family_losses,
                    scales=family_scales,
                    weights={
                        name: float(getattr(family, "family_weight", 1.0))
                        for name, family in families.items()
                    },
                )
                row["family_scalarization"] = scalarization
                if isinstance(family_objective, Mapping):
                    coherence_objectives = family_objective
                else:
                    coherence_loss = family_objective
                    row["scalarized_coherence_loss"] = float(coherence_loss.detach().cpu())
                del family_objective
            if bool(config["coherence"]["schedule"].get("interval_rescale", False)):
                coherence_loss = coherence_loss * every
                if coherence_objectives is not None:
                    coherence_objectives = {
                        name: loss * every for name, loss in coherence_objectives.items()
                    }
            diagnostic_every = int(
                config["coherence"]
                .get("family_balance", {})
                .get("gradient_diagnostics_every_epochs", 0)
            )
            if (
                diagnostic_every > 0
                and global_step % steps_per_epoch == 0
                and epoch % diagnostic_every == 0
            ):
                row["family_gradient_diagnostics"] = _sparse_family_gradient_diagnostics(
                    model,
                    batch,
                    data_loss,
                    coherence_loss,
                    families,
                    banks,
                    config,
                    step=global_step,
                    rollout_seed=seed + 1_000_003 + global_step,
                    device=device,
                    raw_family_losses=raw_family_losses,
                    scalarized=(
                        scalarizer is not None and scalarizer.method != "none" and coherence_active
                    ),
                )
            data_update_weight, coherence_update_weight = _balanced_weights(
                config, coherence_weight
            )
            row["data_update_weight"] = data_update_weight
            row["coherence_update_weight"] = coherence_update_weight
            if direct_safeguarded:
                row["data_update_weight"] = 1.0 / float(direct_settings["units"]["native"])
                row["coherence_update_weight"] = 1.0 / 3.0
                row["direct_family_units"] = {key: float(direct_settings["units"][key]) for key in ("state", "scale", "shape")}
                if len(endpoint_context["members"]) != 2:
                    raise ValueError("direct safeguard requires exactly two independent endpoint members")
                from .direct_supervision import direct_scalar, finite_field_action
                scalar = direct_scalar(data_loss, raw_family_losses, direct_settings["units"], family_scales, families)
                post_training_mode(source_anchor_model, config)
                def replay(candidate, endpoint_context=endpoint_context,
                           rollout_generator=rollout_generator):
                    members = []
                    for member in range(len(endpoint_context["members"])):
                        gen = torch.Generator(device=device)
                        if member == 0:
                            gen.set_state(endpoint_context["rollout_generator_state"])
                        else:
                            gen.manual_seed(_conditional_draw_seed(rollout_generator.initial_seed(), member))
                        value = differentiable_reconstruction(candidate, endpoint_context["rollout_model_batch"],
                            steps=int(config["rollout"]["steps"]), solver=config["rollout"]["solver"],
                            generator=gen, observation_config=dict(config["observation_consistency"]))
                        if native_rollout(candidate, config):
                            value = _gather_prediction(value, endpoint_context["rollout_complete_batch"], endpoint_context["coupling_selected_batch"])
                        members.append(value)
                    replay_endpoint = dict(endpoint_context, prediction=members[0], members=members)
                    return _physical_endpoint_risk(replay_endpoint, train_dataset, mean_risk=True).mean(dim=0)
                with torch.no_grad():
                    source_risk = replay(source_anchor_model)
                    pre_excess = _physical_endpoint_risk(endpoint_context, train_dataset, mean_risk=True).mean(dim=0) - source_risk
                gradient = finite_field_action(model, optimizer, scalar, pre_excess,
                    direct_settings["source_member_mse"], direct_settings["field_tolerance"],
                    lambda source_risk=source_risk: replay(model) - source_risk,
                    config["optimization"].get("grad_clip"), direct_settings.get("dot_tolerance", 0.0))
                gradient["field_source_risk"] = source_risk.detach().cpu().tolist()
                gradient["field_source_ensemble_checks"] = 1
                gradient["direct_scalar"] = float(scalar.detach().cpu())
                gradient["direct_loss_order"] = ["native", "state", "scale", "shape"]
                row["data_retention_objective"] = "native_with_paired_source_finite_field_filter"
            elif policy is not None:
                ordered = getattr(policy, "lpc_ordered", None)
                if ordered is not None:
                    ordered_losses = {
                        name: raw_family_losses[name]
                        * float(getattr(families[name], "family_weight", 1.0))
                        * family_scales[name]
                        for name in ("global_distribution", "cross_spectrum", "topology")
                    }
                    coherence_loss = ordered.primary(
                        ordered_losses, objective_scale=policy.reference.objective_scale
                    )
                    row["ordered_primary_surrogate"] = float(coherence_loss.detach().cpu())
                fidelity_settings = config["optimization"]["multitask"].get("fidelity_budget", {})
                metric = fidelity_settings.get("metric")
                record_member_diagnostics = monitor._member_mse_recording
                paired_source_risks = None
                dispersion_loss = None
                if dispersion is not None:
                    penalty, ratios = member_dispersion_penalty(
                        endpoint_context["members"], endpoint_context["measure"]["generated_weights"],
                        dispersion_reference, fraction=dispersion["fraction"], weight=dispersion["weight"],
                    )
                    loss_value = float(penalty.detach())
                    if not math.isfinite(loss_value) or not bool(torch.isfinite(ratios).all()):
                        raise FloatingPointError("member dispersion floor produced a non-finite diagnostic")
                    row["member_dispersion_penalty"] = loss_value
                    dispersion_action = {
                        "penalty": loss_value,
                        "field_ratio_to_source": dict(zip(train_dataset.field_names, ratios.detach().cpu().tolist())),
                    }
                    if loss_value > 0:
                        dispersion_loss = penalty
                    del penalty, ratios
                field_complement = None
                if fidelity_settings.get("rotating_complement") is not None:
                    if scalable_runtime is None:
                        raise ValueError("rotating complement requires scalable physical fidelity")
                    from .fidelity_quadrature import rotating_field_risks, stratified_field_risks
                    field_risks, field_complement = rotating_field_risks(model, endpoint_context, train_dataset, config,
                        absolute_step=global_step, rollout_seed=seed + 1_000_003 + global_step,
                        device=device, endpoint_boundary=endpoint_boundary,
                        capture_endpoints=record_member_diagnostics)
                    risks = field_risks.mean(dim=0)
                    if record_member_diagnostics:
                        with torch.no_grad():
                            row["field_member_mse"] = dict(zip(train_dataset.field_names,
                                (float(value) for value in risks.detach().cpu())))
                            signed = None
                            if len(endpoint_context["members"]) >= 2:
                                signed = stratified_field_risks(
                                    torch.stack(endpoint_context["members"], dim=1).detach(), endpoint_context["target"],
                                    torch.stack(endpoint_context["complement_members"], dim=1).detach(), endpoint_context["complement_target"],
                                    endpoint_context["query_indices"], field_complement, train_dataset.physical_weights,
                                    metric="mean_risk").mean(dim=0)
                            row["field_signed_mean_risk"] = (None if signed is None else
                                dict(zip(train_dataset.field_names, (float(value) for value in signed.cpu()))))
                            row["fidelity_estimator"] = {"risk": "member_mse", "units": "model_field_units_squared",
                                "estimator": "selected_plus_rotating_complement", "members": len(endpoint_context["members"])}
                    # Only risks should own this graph until the existing
                    # post-action cleanup, before the next rollout allocates.
                    del field_risks
                    actual_coupling["field_complement_sha256"] = _digest(field_complement)
                    actual_coupling["field_complement_seed"] = fidelity_settings["rotating_complement"]["seed"] + global_step
                    row["field_quadrature"] = {"selected_points": int(endpoint_context["query_indices"].shape[1]), "complement_points": int(field_complement.shape[1]),
                        "native_points": int(train_dataset.physical_weights.numel()),
                        "design": "fixed_S_plus_uniform_complement_without_replacement"}
                else:
                    risks = (
                        _physical_endpoint_risk(endpoint_context, train_dataset, mean_risk=metric == "physical_mean_risk_model_units").mean(dim=0)
                        if scalable_runtime is not None
                        else field_mse(endpoint_context["prediction"], endpoint_context["target"], endpoint_context["mask"])
                    )
                    if record_member_diagnostics:
                        with torch.no_grad():
                            row["field_member_mse"] = dict(zip(train_dataset.field_names,
                                (float(value) for value in risks.detach().cpu())))
                            signed = (_physical_endpoint_risk(endpoint_context, train_dataset, mean_risk=True).mean(dim=0)
                                      if len(endpoint_context["members"]) >= 2 else None)
                            row["field_signed_mean_risk"] = (None if signed is None else
                                dict(zip(train_dataset.field_names, (float(value) for value in signed.cpu()))))
                            row["fidelity_estimator"] = {"risk": "member_mse", "units": "model_field_units_squared",
                                "estimator": "selected_or_native_support", "members": len(endpoint_context["members"])}
                if paired_source_control:
                    from .fidelity_quadrature import paired_source_field_risks

                    paired_source_risks = paired_source_field_risks(
                        source_anchor_model, endpoint_context, train_dataset, config,
                        absolute_step=global_step, rollout_seed=seed + 1_000_003 + global_step,
                        device=device, complement=field_complement,
                    )
                if coherence_aggregator is not None:
                    # This mapping defines three separate parameter gradients.
                    # Keep A/B/T order explicit rather than the alphabetical
                    # construction order of the coherence family modules.
                    family_order = three_family_order(families)
                    families_abt = {name: coherence_objectives[name] for name in family_order}
                    periodic = getattr(policy, "periodic_config", None)
                    reuse_audit = None
                    force_refresh = False
                    if (
                        periodic is not None
                        and not periodic.refresh_due
                        and global_step % (10 * steps_per_epoch) == 1
                    ):
                        from .gradient_balance import _flat_gradient
                        from .periodic_config import extract_config_coefficients

                        parameters = [p for p in model.parameters() if p.requires_grad]
                        matrix = torch.stack(
                            [_flat_gradient(loss, parameters) for loss in families_abt.values()]
                        ).double()
                        recovered = extract_config_coefficients(matrix)
                        reused = matrix.T @ matrix.new_tensor(periodic.coefficients)
                        cosine = float(
                            torch.nn.functional.cosine_similarity(
                                reused, recovered.oracle_direction, dim=0
                            )
                        )
                        force_refresh = not math.isfinite(cosine) or cosine < 0.9
                        reuse_audit = {
                            "age": periodic.age,
                            "cosine": cosine,
                            "fresh_products": (matrix @ recovered.oracle_direction).cpu().tolist(),
                            "reuse_products": (matrix @ reused).cpu().tolist(),
                            "forced_refresh": force_refresh,
                            "extra_family_traversals": 3,
                        }
                        del matrix, recovered, reused, parameters
                    if periodic is not None and not periodic.refresh_due and not force_refresh:
                        surrogate = periodic.reuse_objective(families_abt, scale=1.0)
                        gradient = policy.update(
                            model,
                            optimizer,
                            surrogate,
                            risks,
                            config["optimization"].get("grad_clip"),
                        )
                        gradient.update(
                            update_mode="periodic_config_reuse",
                            coefficient_age=periodic.age,
                            family_gradient_evaluations=0,
                            gradient_traversal_counts={"scalar_with_dense_fidelity": 1},
                        )
                        periodic.advance()
                    else:
                        policy.force_periodic_refresh = force_refresh
                        try:
                            gradient = policy.update_with_coherence_aggregation(
                                model,
                                optimizer,
                                families_abt,
                                risks,
                                config["optimization"].get("grad_clip"),
                                coherence_aggregator,
                                endpoint_boundary=endpoint_boundary,
                                paired_source_risks=paired_source_risks,
                                member_dispersion_penalty=dispersion_loss,
                            )
                        finally:
                            policy.force_periodic_refresh = False
                    del dispersion_loss
                    if reuse_audit is not None:
                        gradient["coefficient_staleness_audit"] = reuse_audit
                    del families_abt
                else:
                    gradient = policy.update(
                        model,
                        optimizer,
                        coherence_loss if coherence_objectives is None else coherence_objectives,
                        risks,
                        config["optimization"].get("grad_clip"),
                    )
                if ordered is not None:
                    if not gradient.get("update_accepted", False):
                        raise RuntimeError("ordered dual action requires an accepted model update")
                    gradient["lpc_ordered"] = ordered.accept(ordered_losses)
                    del ordered_losses
                row["data_loss"] = (
                    gradient["endpoint_data_loss"]
                    if "endpoint_data_loss" in gradient
                    else float(risks.detach().mean())
                )
                row["native_data_loss"] = None
                row["data_retention_objective"] = "paired_endpoint_field_budget"
                del risks
            elif constrained:
                gradient = _constrained_topology_update(
                    controller,
                    result,
                    step_context,
                    families["topology"],
                    config,
                    train_dataset.field_names,
                )
                row["data_retention_objective"] = (
                    "source_relative_fidelity_regularization"
                    if config["optimization"].get("gradient_balance") == "topology_regularized"
                    else "source_bounded_endpoint_and_anchor"
                )
                row["data_loss"] = gradient["endpoint_nmse_before"]
                row["native_data_loss"] = None
                with (store.run_dir / "metrics" / "constraint_updates.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "step": global_step + 1,
                                "sample_ids": list(reference_ids),
                                **gradient,
                                "update_seconds_before_reporting": perf_counter() - step_started,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
            elif aggregator is not None:
                gradient = modular_objective_update(
                    model,
                    optimizer,
                    data_loss,
                    coherence_loss if coherence_objectives is None else coherence_objectives,
                    aggregator=aggregator,
                    data_weight=data_update_weight,
                    coherence_weight=coherence_update_weight,
                    grad_clip=config["optimization"].get("grad_clip"),
                )
            else:
                gradient = legacy_two_objective_update(
                    model,
                    optimizer,
                    data_loss,
                    coherence_loss,
                    mode=config["optimization"].get("gradient_balance", "weighted_sum"),
                    data_weight=data_update_weight,
                    coherence_weight=coherence_update_weight,
                    grad_clip=config["optimization"].get("grad_clip"),
                    config_missing_behavior=config["optimization"].get(
                        "config_missing_behavior", "error"
                    ),
                )
                gradient["optimization_route"] = "legacy"
            row.update(
                coherence_loss=float(result.scalar_loss.detach().cpu()),
                coherence_reference_ids=list(reference_ids),
                **_component_scalars(result),
                **_component_history_report(result, families),
                **_family_scalar_report(result),
                **gradient,
            )
            fidelity_settings = config["optimization"].get("multitask", {}).get("fidelity_budget", {})
            if fidelity_settings.get("reference_law") == "training_selected_complement_v1":
                row["round7_executor"] = {
                    "family_vjp": coherence_aggregator.family_vjp,
                    "vjp_chunk_size": coherence_aggregator.vjp_chunk_size,
                    "rollout_checkpointing": bool(getattr(model, "rollout_checkpointing", False)),
                    "rollout_context_cache": getattr(model, "rollout_context_cache", "none"),
                    "field_reference_sha256": (fidelity_settings["reference_artifact"]["sha256"] if fidelity_settings.get("reference_artifact")
                        else file_sha256(store.run_dir / "artifacts/fidelity_budget_reference.json")),
                    "reference_law": fidelity_settings["reference_law"],
                    "scale_objective": scalable_settings.get("scale_objective", "composite"),
                }
                row["round7_scale_kappa"] = float(scalable_settings.get("scale_joint_kappa", 1.0))
                row["round7_active_field_row"] = bool(gradient["constraint_gradient_evaluations"])
            if policy is not None and policy._pi is not None:
                pi_state = policy.state_dict()["epoch_calibrated_pi"]
                pi_record = {"step": global_step + 1, "epoch": epoch,
                    "field_violation": gradient["field_violation"],
                    "multipliers_before": gradient["multipliers_before"],
                    "multipliers_after": gradient["multipliers_after"], "z_after": pi_state["z"],
                    "action_family_products": gradient["action_family_products"],
                    "action_constraint_product": gradient["action_constraint_product"],
                    "action_displacement_norm": gradient["action_displacement_norm"]}
                if paired_source_control:
                    for key in ("coherence_direction_norm", "constraint_gradient_norm", "gradient_clip_coefficient"):
                        pi_record[key] = gradient[key]
                for key in ("fidelity_control_epoch", "fidelity_control_fraction", "field_control_upper_bound",
                            "field_control_violation", "field_measured_risk_drift"):
                    if key in gradient:
                        pi_record[key] = gradient[key]
                if paired_source_control:
                    for key in ("field_risk", "field_paired_source_risk", "field_paired_risk_drift"):
                        pi_record[key] = gradient[key]
                if "filter_kind" in pi_state:
                    pi_record["filter_kind"] = pi_state["filter_kind"]
                if dispersion is not None:
                    pi_record["member_dispersion_floor"] = dispersion_action
                with (store.run_dir / "logs" / "epoch_calibrated_pi_updates.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(pi_record, allow_nan=False) + "\n")
            if "lpc_ordered" in gradient:
                row["objective_semantics"] = "T_over_T0_with_dense_A_B_and_endpoint_constraints"
                with (store.run_dir / "metrics/lpc_ordered_updates.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            _json_safe(
                                {
                                    "epoch": epoch,
                                    "step": global_step + 1,
                                    "raw_coherence_sum": row["coherence_loss"],
                                    "primary_scalar": gradient["primary_scalar"],
                                    "scaled_primary_scalar": gradient["scaled_primary_scalar"],
                                    "optimized_scalar": gradient["optimized_scalar"],
                                    "ordered": gradient["lpc_ordered"],
                                    "field_risk": gradient["field_risk"],
                                    "multipliers_before": gradient["multipliers_before"],
                                    "multipliers_after": gradient["multipliers_after"],
                                    "update_accepted": gradient["update_accepted"],
                                }
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
            if execution is not None:
                row[
                    "execution_strategy" if execution_runtime is not None else "fast_lagrangian"
                ] = execution
                topology_probability = family_execution(execution, "topology")[1]
                row["T_estimate"] = (
                    float(raw_family_losses["topology"].detach()) * topology_probability
                    if "topology" in raw_family_losses
                    else None
                )
                row["T_importance_contribution"] = (
                    float(raw_family_losses["topology"].detach())
                    if "topology" in raw_family_losses
                    else None
                )
                row["coherence_semantics"] = "training_estimate_full_evaluation_required"
                execution_log = (
                    "execution_strategy_updates"
                    if execution_runtime is not None
                    else "fast_lagrangian_updates"
                )
                with (store.run_dir / f"metrics/{execution_log}.jsonl").open("a") as handle:
                    handle.write(
                        json.dumps(
                            _json_safe(
                                {
                                    "epoch": epoch,
                                    "step": global_step + 1,
                                    "execution": execution,
                                    "T_estimate": row["T_estimate"],
                                    "T_importance_contribution": row["T_importance_contribution"],
                                    "families": result.diagnostics["families"],
                                    "gradient": gradient,
                                }
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
            last_coherence_loss = row["coherence_loss"]
            if component_recorder is not None:
                component_recorder.record(result, step=global_step + 1)
            # The final report needs a scalar, not a retained rollout graph.
            # Release it before the next rollout or large validation panel.
            del result, coherence_loss, coherence_objectives
            del retention_losses, step_context, raw_family_losses, endpoint_context, endpoint_boundary
        else:
            row["data_update_weight"] = (1.0 / float(direct_settings["units"]["native"]) if direct_settings is not None else _data_weight(config))
            row["coherence_update_weight"] = 0.0
            row.update(
                data_only_update(
                    model,
                    optimizer,
                    data_loss,
                    weight=(1.0 / float(direct_settings["units"]["native"]) if direct_settings is not None else _data_weight(config)),
                    grad_clip=config["optimization"].get("grad_clip"),
                )
            )
        if scalable_runtime is not None and (direct_settings is None or direct_safeguarded):
            accepted = row.get("update_accepted", True)
            scalable_runtime.record_occupied_time(perf_counter() - step_started)
            scalable_row = scalable_runtime.finish_step(accepted, consume_rejected=direct_safeguarded)
            if not accepted and not direct_safeguarded:
                raise FloatingPointError(
                    "scalable coherence cannot advance a rejected optimizer update"
                )
            if scalable_settings.get("scale_additive_mode") == "exhaustive":
                counts = {name: scalable_row[name] for name in EXHAUSTIVE_SCALE_RECORDING_COLUMNS}
                row.update(counts)
                row["scalable_coherence"] = {
                    key: value for key, value in scalable_row.items() if key not in counts
                }
            else:
                row["scalable_coherence"] = scalable_row
            with (store.run_dir / "logs" / "scalable_updates.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(json.dumps(scalable_row, allow_nan=False) + "\n")
            coupling = {**actual_coupling, "accepted": bool(accepted)}
            with (store.run_dir / "metrics" / "training_coupling.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(json.dumps(coupling, allow_nan=False) + "\n")
        if direct_settings is not None:
            row["native_coupling"] = direct_native_coupling
            row["data_wait_seconds"] = data_wait_seconds
            row["attempted_condition_visits"] = len(batch.sample_ids)
            row["accepted_objective_condition_visits"] = len(batch.sample_ids) if row.get("update_accepted", True) else 0
        elif record_batch_wait:
            row["data_wait_seconds"] = data_wait_seconds
        if row.get("update_accepted", True):
            after_optimizer_step(model)
        if scalarizer is not None and (global_step + 1) % steps_per_epoch == 0:
            scalarizer.step()
        row["update_seconds"] = perf_counter() - step_started
        if execution_runtime is not None:
            if not row.get("update_accepted", True):
                raise FloatingPointError("execution strategy refuses to advance a rejected update")
            execution_runtime.accept(
                global_step,
                epoch,
                row["update_seconds"],
                row.get("field_violation"),
            )
            if (global_step + 1) % steps_per_epoch == 0 and epoch % 10 == 0:
                from .execution_strategy.audit import fixed_train_probe

                audit = fixed_train_probe(
                    model,
                    execution_probe_batches,
                    families,
                    banks,
                    config,
                    execution_runtime,
                    epoch,
                )
                audit["step"] = global_step + 1
                with (store.run_dir / "metrics/execution_strategy_audits.jsonl").open(
                    "a"
                ) as handle:
                    handle.write(json.dumps(audit, allow_nan=False) + "\n")
        del data_loss
        row["total"] = row["data_update_weight"] * row["data_loss"] + row[
            "coherence_update_weight"
        ] * row.get("coherence_loss", 0.0) * (
            every if config["coherence"]["schedule"].get("interval_rescale", False) else 1
        )
        if direct_settings is not None:
            row["total"] = (row["direct_scalar"] if direct_safeguarded else row["native_data_loss"] / float(direct_settings["units"]["native"]))
            row["total_semantics"] = "native_state_scale_shape_normalized_scalar" if direct_safeguarded else "normalized_native_scalar"
        elif policy is not None:
            # ConFIG supplies a parameter direction, not a scalar surrogate
            # whose derivative equals that direction. Retain scientific A/B/T
            # metrics and leave the scalar-objective history empty for it.
            row["total"] = row.get("optimized_scalar")
            if coherence_aggregator is not None and "optimized_scalar" not in row:
                row["total_semantics"] = "parameter_direction_without_scalar_objective"
        elif constrained:
            row["total"] = row.get("regularized_loss_before", row["balanced_topology_before"])
        elif scalarizer is not None:
            row["total"] = row["data_update_weight"] * row["data_loss"] + row[
                "coherence_update_weight"
            ] * row.get("scalarized_coherence_loss", row.get("coherence_loss", 0.0)) * (
                every if config["coherence"]["schedule"].get("interval_rescale", False) else 1
            )
        row["optimizer_lr"] = float(optimizer.param_groups[0]["lr"])
        if scheduled_lr is not None and global_step < _warmup_updates(
            config["optimization"], steps_per_epoch
        ):
            # Endpoint risks and coherence are measured on the shared prediction
            # before this model step; the LR is the value actually used by AdamW.
            keys = (
                "step",
                "optimizer_lr",
                "field_risk",
                "field_violation",
                "multipliers_before",
                "multipliers_after",
                "scientific_coherence",
                "model_grad_norm",
                "gradient_clip_coefficient",
                "coherence_direction_norm",
                "constraint_gradient_norm",
                "combined_direction_norm",
                "update_accepted",
                "fidelity_penalty_active",
            )
            detail = {key: row.get(key) for key in keys}
            detail["measurement_position"] = "pre_model_step"
            detail["coherence_by_family"] = {
                name: row.get(f"coherence_family/{name}/weighted_contribution")
                for name in (
                    ("global_distribution", "multiscale_spectrum", "topology")
                    if scalable_runtime is not None
                    else ("global_distribution", "cross_spectrum", "topology")
                )
            }
            with (store.run_dir / "metrics/lr_warmup_updates.jsonl").open("a") as handle:
                handle.write(json.dumps(detail, allow_nan=False) + "\n")
        if direct_settings is not None:
            with (store.run_dir / "logs" / "direct_updates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(_json_safe(row), allow_nan=False) + "\n")
        monitor.record(row, lr=row["optimizer_lr"])
        # Campaign accounting is checked only at a durable accepted-update
        # boundary, before potentially expensive inference callbacks. A budget
        # pause preserves optimizer/policy/streams and performs no final scoring.
        if budget_stop_requested is not None and budget_stop_requested(
            global_step + 1, store.run_dir
        ):
            batch_source.close()
            family_paths = {
                name: store.save_artifact(f"{name}_family.pt", _bound_family_artifact(family, train_dataset, config))
                for name, family in families.items()
            }
            store.update_manifest(coherence_family_state_sha256s={name: file_sha256(path) for name, path in family_paths.items()})
            payload = _post_checkpoint_payload(
                model, optimizer, global_step=global_step + 1, config=config,
                train_dataset=train_dataset, families=families,
                source_hashes_before=source_hashes_before, index_generator=index_generator,
                device=device, config_sha256=store.config_hash,
                coherence_calibration_sha256=calibration_hash, family_scales=family_scales,
                controller=controller, scalarizer=scalarizer, policy=policy,
            )
            last_path = store.save_checkpoint("last", payload)
            if checkpoint_manager.milestone_due(global_step + 1):
                milestone = store.save_checkpoint(
                    f"epoch_{(global_step + 1 - origin_step) // steps_per_epoch:03d}", payload
                )
                current_manifest = json.loads((store.run_dir / "run_manifest.json").read_text())
                hashes = dict(current_manifest.get("checkpoint_hashes", {}))
                hashes[f"epoch_{(global_step + 1 - origin_step) // steps_per_epoch:03d}"] = file_sha256(milestone)
                store.update_manifest(
                    checkpoint_hashes=hashes,
                    pending_panel_step=(global_step + 1 if checkpoint_manager.panel_evaluator is not None else None),
                )
                _record_checkpoint_clock(store.run_dir, (global_step+1-origin_step)//steps_per_epoch, global_step+1, milestone)
            monitor.close(checkpoint_checked=False, best_checkpoint_saved=False)
            preview.close()
            if source_hashes(config) != source_hashes_before:
                raise RuntimeError("source run changed before budget recovery save")
            store.update_manifest(
                source_immutable_verified=True,
                budget_recovery_checkpoint_sha256=file_sha256(last_path),
            )
            store.set_status(
                "budget_paused", global_step=global_step + 1,
                configured_steps=configured_steps, steps_per_epoch=steps_per_epoch,
                **execution_metadata,
                reporting_epoch=(global_step + 1 - origin_step) / steps_per_epoch,
                absolute_reporting_epoch=(global_step + 1) / steps_per_epoch,
                source_immutable_verified=True,
            )
            train_dataset.close()
            if evaluation_dataset is not None:
                evaluation_dataset.close()
            return store.run_dir
        checkpoint_result = None
        if checkpoint_manager.due_for_preview_or_checkpoint(global_step + 1, preview):
            # Keep the case artifacts and checkpoint family state at the same
            # recovery boundary.
            family_paths = {
                name: store.save_artifact(f"{name}_family.pt", _bound_family_artifact(family, train_dataset, config))
                for name, family in families.items()
            }
            store.update_manifest(coherence_family_state_sha256s={name: file_sha256(path) for name, path in family_paths.items()})
            checkpoint_result = checkpoint_manager.save(
                _post_checkpoint_payload(
                    model,
                    optimizer,
                    global_step=global_step + 1,
                    config=config,
                    train_dataset=train_dataset,
                    families=families,
                    source_hashes_before=source_hashes_before,
                    index_generator=index_generator,
                    device=device,
                    config_sha256=store.config_hash,
                    coherence_calibration_sha256=calibration_hash,
                    family_scales=family_scales,
                    controller=controller,
                    scalarizer=scalarizer,
                    policy=policy,
                ),
                model=model,
                preview=preview,
                global_step=global_step + 1,
                fallback_metric=row["data_loss"],
            )
        if checkpoint_result is not None:
            if checkpoint_manager.milestone_due(global_step + 1):
                _record_checkpoint_clock(store.run_dir, (global_step+1-origin_step)//steps_per_epoch, global_step+1,
                                         _phase_milestone_path(store.run_dir, global_step+1, steps_per_epoch, origin_step))
            monitor.record_validation(checkpoint_manager.last_validation_report)
            store.write_json(
                "progress.json",
                {
                    "completed_updates": global_step + 1,
                    "reporting_epoch": (global_step + 1 - origin_step) / steps_per_epoch,
                    "absolute_reporting_epoch": (global_step + 1) / steps_per_epoch,
                    **sample_exposure(
                        global_step + 1, len(train_dataset), batch_size,
                        epoch_batch_sizes=epoch_batch_sizes,
                    ),
                    "last_update_seconds": row["update_seconds"],
                    "optimizer_lr": row["optimizer_lr"],
                    "update_mode": row.get("update_mode"),
                },
            )
        monitor.finish_step(
            checkpoint_checked=(
                checkpoint_result is not None and checkpoint_manager.last_best_checked
            ),
            best_checkpoint_saved=(
                checkpoint_result is not None and checkpoint_result[1] is not None
            ),
        )
        if record_batch_wait:
            batch_wait_started = perf_counter()

    batch_source.close()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    post_training_seconds = perf_counter() - training_started
    after_metrics = fidelity_guard = None
    guard_failed = False
    if not external_assessment:
        after_metrics = panel_metrics_cache.get(final_step)
        if after_metrics is None:
            after_metrics = _evaluate(
                model,
                evaluation_batch,
                comparison_batch,
                families,
                banks,
                train_dataset.field_names,
                config,
                normalizer=train_dataset.normalizer,
                family_scales=family_scales,
                scalable_runtime=scalable_runtime,
            )
        after_metrics["sensor_manifest_sha256"] = evaluation_manifest.digest()
        if policy is not None:
            after_metrics["validation_source_endpoint_mse_model_units"] = source_metrics[
                "endpoint_mse_model_units"
            ]
            after_metrics["validation_endpoint_source_ratios"] = {
                name: (
                    value / source_metrics["endpoint_mse_model_units"][name]
                    if source_metrics["endpoint_mse_model_units"][name] > 0
                    else None
                )
                for name, value in after_metrics["endpoint_mse_model_units"].items()
            }
        if scalable_runtime is not None:
            source_physical = source_metrics["physical_member_mse_model_units"]
            after_metrics["validation_source_physical_member_mse_model_units"] = source_physical
            after_metrics["validation_physical_member_source_ratios"] = {
                name: value / source_physical[name] if source_physical[name] > 0 else None
                for name, value in after_metrics["physical_member_mse_model_units"].items()
            }
        _add_source_relative_coherence(source_metrics, after_metrics)
        store.write_json("evaluation/after.json", after_metrics)
        fidelity_guard = _fidelity_guard_report(source_metrics, after_metrics, config)
        store.write_json("evaluation/fidelity_guard.json", fidelity_guard)
        if fidelity_guard["exceeded"] and fidelity_guard["behavior"] == "warn":
            warnings.warn(
                "post-training reconstruction MSE exceeded the configured fidelity guard",
                RuntimeWarning,
                stacklevel=2,
            )
        guard_failed = fidelity_guard["exceeded"] and fidelity_guard["behavior"] == "error"
    family_paths = {
        name: store.save_artifact(f"{name}_family.pt", _bound_family_artifact(family, train_dataset, config))
        for name, family in families.items()
    }
    checkpoint_payload = _post_checkpoint_payload(
        model,
        optimizer,
        global_step=final_step,
        config=config,
        train_dataset=train_dataset,
        families=families,
        source_hashes_before=source_hashes_before,
        index_generator=index_generator,
        device=device,
        config_sha256=store.config_hash,
        coherence_calibration_sha256=calibration_hash,
        family_scales=family_scales,
        controller=controller,
        scalarizer=scalarizer,
        policy=policy,
    )
    if not external_assessment and checkpoint_manager.selection_metric == "topology_with_fidelity":
        checkpoint_manager.panel_evaluator = lambda step: topology_selection_report(
            source_metrics, after_metrics, config["posttrain_fidelity"]
        )
    elif not external_assessment and policy is not None and checkpoint_manager.selection_metric == "reconstruction_mse":
        checkpoint_manager.panel_evaluator = lambda step: {"metrics": after_metrics}
    saved = checkpoint_manager.save(
        checkpoint_payload,
        model=model,
        preview=preview,
        global_step=final_step,
        fallback_metric=(
            0.0 if external_assessment and reporting_only else (float(after_metrics["mse_normalized"]) if reporting_only else float(row["data_loss"]))
        ),
        force=True,
    )
    if saved is None:
        raise RuntimeError("final checkpoint save was unexpectedly skipped")
    if checkpoint_manager.milestone_due(final_step):
        _record_checkpoint_clock(store.run_dir, (final_step-origin_step)//steps_per_epoch, final_step,
                                 _phase_milestone_path(store.run_dir, final_step, steps_per_epoch, origin_step))
    last_path, saved_best_path = saved
    if last_path is None:
        raise RuntimeError("forced final save did not create last.pt")
    monitor.record_validation(checkpoint_manager.last_validation_report)
    best_checkpoint_saved = saved_best_path is not None
    best_path = store.run_dir / "checkpoints" / "best.pt"
    if not external_assessment and not best_path.is_file():
        best_path = store.save_checkpoint("best", checkpoint_payload)
        best_checkpoint_saved = True
    monitor.close(
        checkpoint_checked=True,
        best_checkpoint_saved=best_checkpoint_saved,
    )
    preview.close()
    source_hashes_after = source_hashes(config)
    if source_hashes_after != source_hashes_before:
        raise RuntimeError("source run changed during child post-training")
    status = "completed" if final_step >= execution_steps else "integration_truncated"
    if scalable_runtime is not None and scalable_runtime.calibration.coefficients is None:
        status = "integration_truncated"
    if guard_failed:
        status = "fidelity_guard_failed"
    final_checkpoint_hashes = {
        **json.loads((store.run_dir / "run_manifest.json").read_text()).get(
            "checkpoint_hashes", {}
        ),
        "last": file_sha256(last_path),
        **({"best": file_sha256(best_path)} if best_path.is_file() else {}),
    }
    best_fidelity_path = store.run_dir / "checkpoints" / "best_fidelity.pt"
    if best_fidelity_path.is_file():
        final_checkpoint_hashes["best_fidelity"] = file_sha256(best_fidelity_path)
    store.update_manifest(
        checkpoint_hashes=final_checkpoint_hashes,
        source_hashes_after=source_hashes_after,
        source_immutable_verified=True,
        evaluation_sensor_manifest_sha256=None if evaluation_manifest is None else evaluation_manifest.digest(),
        before_metric=None if before_metrics is None else before_metrics.get("mse_normalized"),
        after_metric=None if after_metrics is None else after_metrics.get("mse_normalized"),
        fidelity_guard=fidelity_guard,
        coherence_family_state_sha256s={
            name: file_sha256(path) for name, path in family_paths.items()
        },
    )
    store.set_status(
        status,
        global_step=final_step,
        configured_steps=configured_steps,
        **execution_metadata,
        segment_start_step=start_step,
        segment_steps=final_step - start_step,
        reporting_epoch=(final_step-origin_step)/steps_per_epoch,
        absolute_reporting_epoch=final_step/steps_per_epoch,
        phase_samples_seen=(
            (final_step-origin_step)*batch_size if epoch_batch_sizes is None
            else sample_exposure(
                final_step-origin_step, len(train_dataset), batch_size,
                epoch_batch_sizes=epoch_batch_sizes,
            )["samples_seen"]
        ),
        steps_per_epoch=steps_per_epoch,
        **sample_exposure(
            final_step, len(train_dataset), batch_size, epoch_batch_sizes=epoch_batch_sizes,
        ),
        source_immutable_verified=True,
        coherence_target_use=(
            next(iter({family.target_use for family in families.values()}))
            if len({family.target_use for family in families.values()}) == 1
            else "mixed"
        ),
        coherence_target_uses={name: family.target_use for name, family in families.items()},
        final_coherence_loss=last_coherence_loss,
        optimizer_lr=float(optimizer.param_groups[0]["lr"]),
        post_training_seconds=post_training_seconds,
        seconds_per_step=post_training_seconds / max(final_step - start_step, 1),
        peak_cuda_memory_bytes=(
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        ),
    )
    train_dataset.close()
    if evaluation_dataset is not None:
        evaluation_dataset.close()
    if guard_failed:
        raise RuntimeError(
            "post-training reconstruction MSE exceeded the fidelity guard; recovery checkpoint saved"
        )
    return store.run_dir


def _post_checkpoint_payload(
    model,
    optimizer,
    *,
    global_step: int,
    config: Mapping[str, Any],
    train_dataset,
    families: Mapping[str, Any],
    source_hashes_before: Mapping[str, Any],
    index_generator: torch.Generator,
    device: torch.device,
    config_sha256: str,
    coherence_calibration_sha256: str,
    family_scales: Mapping[str, float],
    controller=None,
    scalarizer: FamilyScalarizer | None = None,
    policy: ExternalPolicy | None = None,
) -> dict[str, Any]:
    """Build an internally consistent post-training recovery checkpoint."""
    payload = {
        "model": checkpoint_model_state(model),
        "optimizer": optimizer.state_dict(),
        "global_step": int(global_step),
        **sample_exposure(
            global_step, len(train_dataset), int(config["optimization"]["batch_size"]),
            epoch_batch_sizes=random_epoch_batch_sizes(config, len(train_dataset)),
        ),
        "source_run": str(config["source_run"]),
        "source_checkpoint": str(source_checkpoint_path(config)),
        "source_hashes": dict(source_hashes_before),
        "data_spec": asdict(train_dataset.data_spec),
        "normalization": train_dataset.normalizer.state_dict(),
        "family_states": {name: family.state_dict() for name, family in families.items()},
        "family_configs": {name: family.config for name, family in families.items()},
        "config_sha256": config_sha256,
        "coherence_calibration_sha256": coherence_calibration_sha256,
        "family_scales": dict(family_scales),
        "rng_state": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "index_generator": index_generator.get_state(),
        },
    }
    if config["optimization"].get("direct_supervision") is not None:
        next_native = torch.Generator(device=device).manual_seed(int(config["runtime"].get("seed", 42)) + 2_000_003 + int(global_step))
        payload["native_stream"] = {"scheme": "per_attempt_seed_v1", "next_attempt": int(global_step), "next_state": next_native.get_state()}
    if hasattr(train_dataset, "scalable_runtime"):
        payload["scalable_runtime"] = train_dataset.scalable_runtime.state_dict()
    if hasattr(train_dataset, "fork_origin"):
        payload["fork_origin"] = train_dataset.fork_origin
    if hasattr(train_dataset, "training_monitor"):
        payload["training_monitor"] = train_dataset.training_monitor.checkpoint_state()
    if controller is not None:
        payload["component_controller"] = controller.state_dict()
    if scalarizer is not None and scalarizer.method == "dwa":
        payload["family_scalarizer"] = scalarizer.state_dict()
    if policy is not None:
        payload["external_policy"] = policy.state_dict()
        if hasattr(policy, "lpc_ordered"):
            from .lpc_ordered import implementation_binding as ordered_implementation_binding

            payload["lpc_ordered_state"] = policy.lpc_ordered.state_dict()
            payload["lpc_ordered_implementation"] = ordered_implementation_binding()
            payload["lpc_ordered_reference_sha256"] = policy.lpc_ordered_reference_sha256
    if "fast_lagrangian" in config["optimization"]:
        payload["fast_lagrangian_implementation"] = implementation_binding()
    if policy is not None and hasattr(policy, "execution_runtime"):
        from .execution_strategy.runtime import implementation_binding as strategy_binding

        payload["execution_strategy"] = policy.execution_runtime.state_dict()
        payload["execution_strategy_implementation"] = strategy_binding()
    if hasattr(train_dataset, "training_subset_manifest"):
        payload["training_subset_sha256"] = train_dataset.training_subset_manifest["sha256"]
    return add_training_aux_state(payload, model)
