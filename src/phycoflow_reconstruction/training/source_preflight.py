"""Check the paired training signal before fitting or taking an optimizer action."""

from __future__ import annotations

from functools import partial

import torch

from ..coherence import build_enabled_families
from ..config.spatial_support import fidelity_point_count
from ..data.physical_measure import batch_measure_context
from ..data.training_batches import build_training_batch_source
from ..utils.reproducibility import seed_everything
from .coherence_sampling import _conditional_draw_count, _conditional_draw_seed
from .fidelity_quadrature import paired_source_field_risks, rotating_field_risks
from .rollout import configure_rollout_execution
from .scalable_fitting import _digest
from .source import load_source_model, source_hashes
from .spatial_observation import native_rollout, resolve_spatial_config


def _record_step(trace, step, state):
    finite = bool(torch.isfinite(state).all())
    trace.append({"step": step, "finite": finite, "max_abs_state": float(state.abs().amax()) if finite else None})


@torch.no_grad()
def check_paired_source(model, dataset, config, device, hashes):
    """Replay a few independently sampled TRAIN batches with SOURCE in both roles."""
    from .post_training import (
        _coherence_batches,
        _physical_endpoint_risk,
        _rollout_coherence_members,
        _without_target,
    )

    if dataset.split_name != "train" or not model.capabilities.differentiable_rollout:
        raise ValueError("paired SOURCE requires a TRAIN dataset and a differentiable native endpoint")
    family_modules = build_enabled_families(config["coherence"], dataset.data_spec, dataset.normalizer)
    member_count = _conditional_draw_count(family_modules) if model.capabilities.generative else 1
    del family_modules
    size = min(2, int(config["coherence"]["compute_budget"]["batch_size"]), len(dataset))
    seed = int(config["runtime"].get("seed", 42)) + 700_313
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:3 * size]
    batches = indices.split(size)
    native = native_rollout(model, config)
    points = None if native else fidelity_point_count(config)
    # Probing needs only a few batches. Avoid allocating a second resident dataset.
    probe_config = {**config, "runtime": {**config["runtime"], "data_strategy": "async_cpu", "num_workers": 0}}
    risk_settings = config["optimization"]["multitask"]["fidelity_budget"]
    records = []
    modes = {module: module.training for module in model.modules()}
    model.eval()
    loader = None
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            loader = build_training_batch_source(
                dataset, [batch.tolist() for batch in batches], probe_config,
                query_points=points, device=device, start_step=0,
            )
            for step, complete in enumerate(loader):
                draw_seed = seed + step
                generator = torch.Generator(device=device).manual_seed(draw_seed)
                complete, selected = _coherence_batches(model, complete, config, generator)
                model_batch = _without_target(complete if native else selected)
                initial_state = generator.get_state()
                traces = [[] for _ in range(member_count)]
                members, native_members = _rollout_coherence_members(
                    model, model_batch, complete, selected, config, generator, member_count,
                    rollout_seed=draw_seed, step_observers=[
                        partial(_record_step, trace) for trace in traces
                    ] if model.capabilities.generative else None,
                )
                record = {
                    "sample_ids": list(selected.sample_ids),
                    "member_seeds": [_conditional_draw_seed(draw_seed, j) for j in range(member_count)],
                    "first_member_generator_state_sha256": _digest(initial_state),
                    "observations_sha256": _digest([
                        selected.obs_indices, selected.obs_field_ids, selected.obs_values, selected.obs_valid_mask,
                    ]),
                    "quadrature_sha256": _digest([
                        selected.metadata.get("query_indices"), selected.query_valid_mask,
                        batch_measure_context(selected)["generated_weights"],
                    ]),
                }
                records.append(record)
                record["model_queries"] = model_batch.query_coords.shape[1]
                record["valid_queries"] = selected.query_coords.shape[1]
                output = torch.stack(members if hasattr(dataset, "domain") else native_members or members)
                if any(traces):
                    record["rollout_steps_by_member"] = traces
                    if any(not step["finite"] for trace in traces for step in trace):
                        record.update(passed=False, failure="non-finite intermediate rollout state")
                        break
                if not bool(torch.isfinite(output).all()):
                    record.update(passed=False, failure="non-finite native rollout")
                    break
                record["native_max_abs_model_units"] = output.abs().amax(dim=(0, 1, 2)).cpu().tolist()
                if member_count >= 2:
                    record["member_dispersion_model_units_squared"] = output.var(
                        dim=0, unbiased=False,
                    ).mean(dim=(0, 1)).cpu().tolist()
                del output
                endpoint = {
                    "prediction": members[0], "members": members, "native_members": native_members,
                    "target": selected.target_fields, "mask": selected.query_valid_mask,
                    "measure": batch_measure_context(selected), "coupling_selected_batch": selected,
                    "rollout_model_batch": model_batch, "rollout_complete_batch": complete,
                    "rollout_generator_state": initial_state,
                }
                complement = None
                if risk_settings.get("rotating_complement") is not None:
                    risk, complement = rotating_field_risks(
                        model, endpoint, dataset, config, absolute_step=step, rollout_seed=draw_seed, device=device,
                    )
                    record["complement_sha256"] = _digest(complement)
                else:
                    risk = _physical_endpoint_risk(endpoint, dataset)
                exact = paired_source_field_risks(
                    model, endpoint, dataset, config, absolute_step=step, rollout_seed=draw_seed,
                    device=device, complement=complement,
                )
                observed = risk.mean(dim=0)
                if not bool(torch.isfinite(observed).all() and torch.isfinite(exact).all()):
                    record.update(passed=False, failure="non-finite paired field risk")
                    break
                drift = observed.double() - exact.double()
                record.update(
                    passed=bool(torch.equal(observed, exact)),
                    member_mse_model_units=observed.cpu().tolist(),
                    paired_difference_model_units_squared=drift.cpu().tolist(),
                    fields_with_positive_paired_drift=[
                        name for name, value in zip(dataset.field_names, drift.cpu().tolist(), strict=True)
                        if value > 0.0
                    ],
                )
    finally:
        if loader is not None:
            loader.close()
        for module, mode in modes.items():
            module.training = mode
    from .spatial_observation import inspect_increment_support
    return {
        **({"support": inspect_increment_support(dataset, config)} if hasattr(dataset, "domain") else {}),
        "schema": "post_training_source_self_check.v1", "split": "train",
        "test_accessed": False, "source_hashes": hashes, "device": str(device),
        "field_names": list(dataset.field_names), "normalizer_sha256": dataset.normalizer.digest(),
        "rollout": config["rollout"], "observation_consistency": config["observation_consistency"],
        "physical_measure": dataset.physical_measure_receipt, "members": member_count,
        "passed": len(records) == len(batches) and all(row["passed"] for row in records),
        "batches": records,
    }


def preflight_post_training_source(config):
    """Run only the SOURCE self-check through the case entry point."""
    from .post_training import strict_post_training_algorithms

    config = resolve_spatial_config(config, resume=None)
    settings = config["optimization"]["multitask"]["external_policy"]["lagrangian"]
    if settings.get("control_reference") != "paired_source":
        raise ValueError("SOURCE self-check requires paired_source control")
    seed_everything(
        int(config["runtime"].get("seed", 42)), bool(config["runtime"].get("deterministic", True)),
        strict_algorithms=strict_post_training_algorithms(config),
    )
    device = torch.device(config["runtime"].get("device", "cpu"))
    hashes = source_hashes(config)
    model, dataset, metadata = load_source_model(config, device)
    try:
        if "prefit" in config["coherence"]:
            from ..config.spatial_support import validate_native_capacity

            validate_native_capacity(config, len(dataset[0].values))
        if config["model"]["name"] == "latent_fm":
            model.native_velocity_limit = metadata.get("native_velocity_limit")
        configure_rollout_execution(model, config["optimization"].get("rollout_execution", {}))
        if "training_subset" in config["optimization"]:
            from ..data.topology_subset import apply_training_subset

            apply_training_subset(dataset, config["optimization"]["training_subset"])
        report = check_paired_source(model, dataset, config, device, hashes)
        if source_hashes(config) != hashes:
            raise ValueError("SOURCE changed during preflight")
        return report
    finally:
        dataset.close()
