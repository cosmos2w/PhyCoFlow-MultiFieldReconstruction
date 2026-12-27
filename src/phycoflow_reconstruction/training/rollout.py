"""Differentiable rectified-flow rollout shared by post-training sources."""

from __future__ import annotations

from dataclasses import replace

import torch

from ..coherence.observation import (
    MODES,
    clamp_observations,
    guide_endpoint_velocity,
    pointwise_maps,
    smooth_maps,
)
from ..contracts import ObservationBatch
from ..evaluation.fixed_groups import slice_observation_batch


def configure_rollout_execution(model, settings):
    """Apply the case's optional execution settings to the native adapter."""
    for key, attribute in (
        ("context_cache", "rollout_context_cache"),
        ("checkpointing", "rollout_checkpointing"),
        ("native_endpoint_reuse", "rollout_native_endpoint_reuse"),
    ):
        if key not in settings:
            continue
        if key == "context_cache" and not hasattr(model, attribute):
            raise ValueError("rollout_execution requires a compatible CQ model")
        if key == "native_endpoint_reuse" and settings[key] and not model.capabilities.structured_grid_required:
            raise ValueError("native endpoint reuse requires a structured-grid model")
        setattr(model, attribute, settings[key])
    if "condition_chunk_size" in settings:
        chunk_size = settings["condition_chunk_size"]
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("rollout condition_chunk_size must be a positive integer")
        if not getattr(model, "supports_condition_chunking", False):
            raise ValueError("condition-chunked rollout requires GL-RBF/CQ with an RFF prior")
        model.rollout_condition_chunk_size = chunk_size


def subset_query_batch(
    batch: ObservationBatch,
    point_count: int,
    *,
    generator: torch.Generator,
    indices: torch.Tensor | None = None,
    shared: bool = False,
) -> ObservationBatch:
    """Select identical query/target entries while retaining original point IDs."""
    if point_count >= batch.query_coords.shape[1]:
        return batch
    if point_count < 2:
        raise ValueError("coherence query subsets require at least two points")
    batch_size, query_count, coordinate_dim = batch.query_coords.shape
    if indices is not None:
        selected_once = torch.as_tensor(
            indices, device=batch.query_coords.device, dtype=torch.long
        )
        if selected_once.ndim != 1 or selected_once.numel() != point_count:
            raise ValueError("explicit query indices must be one-dimensional and match point_count")
        if torch.any(selected_once < 0) or torch.any(selected_once >= query_count):
            raise ValueError("explicit query indices contain an out-of-range position")
        selected = selected_once[None, :].expand(batch_size, -1)
    elif shared:
        selected_once = torch.randperm(
            query_count, device=batch.query_coords.device, generator=generator
        )[:point_count].sort().values
        selected = selected_once[None, :].expand(batch_size, -1)
    else:
        selected = torch.stack(
            [
                torch.randperm(query_count, device=batch.query_coords.device, generator=generator)[
                    :point_count
                ]
                .sort()
                .values
                for _ in range(batch_size)
            ]
        )
    coordinate_indices = selected.unsqueeze(-1).expand(-1, -1, coordinate_dim)
    query_coords = torch.gather(batch.query_coords, 1, coordinate_indices)
    query_mask = torch.gather(batch.query_valid_mask, 1, selected)
    target = None
    if batch.target_fields is not None:
        field_indices = selected.unsqueeze(-1).expand(-1, -1, batch.target_fields.shape[-1])
        target = torch.gather(batch.target_fields, 1, field_indices)
    metadata = dict(batch.metadata)
    original_query_indices = metadata.get("query_indices")
    if isinstance(original_query_indices, torch.Tensor):
        metadata["query_indices"] = torch.gather(
            original_query_indices.to(selected.device), 1, selected
        )
    context = metadata.get("sample_context")
    if isinstance(context, dict):
        context = dict(context)
        for group_name in ("physics", "auxiliary"):
            group = context.get(group_name)
            if not isinstance(group, dict):
                continue
            group = dict(group)
            for name, value in group.items():
                if (
                    isinstance(value, torch.Tensor)
                    and value.ndim >= 2
                    and value.shape[:2] == batch.query_coords.shape[:2]
                ):
                    gather_shape = (selected.shape[0], selected.shape[1], *value.shape[2:])
                    indices = selected.reshape(*selected.shape, *((1,) * (value.ndim - 2))).expand(
                        gather_shape
                    )
                    group[name] = torch.gather(value, 1, indices)
            context[group_name] = group
        metadata["sample_context"] = context
    return ObservationBatch(
        obs_coords=batch.obs_coords,
        obs_values=batch.obs_values,
        obs_field_ids=batch.obs_field_ids,
        obs_valid_mask=batch.obs_valid_mask,
        query_coords=query_coords,
        query_valid_mask=query_mask,
        target_fields=target,
        sample_ids=batch.sample_ids,
        obs_indices=batch.obs_indices,
        logical_shapes=batch.logical_shapes,
        metadata=metadata,
    )


def differentiable_rf_rollout(
    model,
    batch: ObservationBatch,
    *,
    steps: int,
    solver: str,
    generator: torch.Generator,
    observation_config: dict,
    step_observer=None,
    rff_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate a clean endpoint using sampled or condition-sliced RFF weights."""
    if not getattr(model.capabilities, "differentiable_rollout", False):
        raise ValueError("post-training source does not expose a differentiable rollout")
    if steps < 1 or solver not in {"euler", "heun"}:
        raise ValueError("rollout requires steps>=1 and solver=euler or heun")
    mode = str(observation_config.get("mode", "endpoint_smooth"))
    if mode not in MODES:
        raise ValueError(f"unknown observation consistency mode {mode!r}")
    state = (
        model.sample_source(batch, generator=generator)
        if rff_weights is None else model.source_from_rff_weights(batch.query_coords, rff_weights)
    )
    if step_observer is not None:
        step_observer(0, state.detach())
    guide_strength = (
        float(observation_config.get("strength", 1.0))
        if mode in {"endpoint", "endpoint_smooth"} else 0.0
    )
    num_fields = state.shape[-1]
    value_map = mask_map = None
    if guide_strength and mode == "endpoint":
        value_map, mask_map = pointwise_maps(batch, num_fields)
    elif guide_strength:
        value_map, mask_map = smooth_maps(
            batch,
            num_fields,
            sigma=float(observation_config.get("sigma", 0.05)),
            chunk_size=int(observation_config.get("chunk_size", 4096)),
        )

    times = torch.linspace(0.0, 1.0, steps + 1, device=state.device, dtype=state.dtype)

    # The context belongs to this graph and this model invocation only.
    cache_level = getattr(model, "rollout_context_cache", "none")
    condition = query = None
    if cache_level != "none":
        if model.training:
            raise ValueError("shared rollout context requires eval mode")
        model._validate_batch(batch, require_target=False)
        backbone = model.model
        condition = backbone.prepare_condition_context(
            batch.obs_coords, batch.obs_values, batch.obs_valid_mask, batch.obs_field_ids
        )
        if cache_level != "condition":
            query = backbone.prepare_rollout_query_context(
                batch.query_coords, condition, cache_level=cache_level
            )

    limit_velocity = getattr(model, "_limit_rollout_velocity", None)

    def evaluate(value, time):
        if condition is None:
            learned = model.velocity(batch, value, time)
        else:
            learned = model.model.forward_query_chunk(
                time, value, batch.query_coords, condition, query
            )
        return limit_velocity(learned) if limit_velocity is not None else learned

    def velocity(value, time):
        # Condition chunks already recompute the complete integration.
        if (
            rff_weights is None
            and getattr(model, "rollout_checkpointing", False)
            and torch.is_grad_enabled()
        ):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(
                evaluate, value, time,
                use_reentrant=False, preserve_rng_state=True,
            )
        return evaluate(value, time)

    for step in range(steps):
        time0 = times[step].expand(state.shape[0])
        delta = times[step + 1] - times[step]
        velocity0 = velocity(state, time0)
        if guide_strength:
            velocity0 = guide_endpoint_velocity(
                state,
                velocity0,
                time0,
                value_map,
                mask_map,
                strength=guide_strength,
                schedule_power=float(observation_config.get("schedule_power", 2.0)),
            )
        if solver == "heun":
            euler_state = state + delta * velocity0
            time1 = times[step + 1].expand(state.shape[0])
            velocity1 = velocity(euler_state, time1)
            if guide_strength and step + 1 < steps:
                velocity1 = guide_endpoint_velocity(
                    euler_state,
                    velocity1,
                    time1,
                    value_map,
                    mask_map,
                    strength=guide_strength,
                    schedule_power=float(observation_config.get("schedule_power", 2.0)),
                )
            state = state + 0.5 * delta * (velocity0 + velocity1)
        else:
            state = state + delta * velocity0
        if mode == "hard":
            state = clamp_observations(state, batch)
        if step_observer is not None:
            step_observer(step + 1, state.detach())

    if bool(observation_config.get("final_clamp", True)) and mode != "none":
        state = clamp_observations(state, batch)
    return state


def _condition_chunked_rollout(
    model, batch, *, chunk_size, steps, solver, generator, observation_config, step_observer,
):
    """Bound live rollout activations while preserving each complete conditional draw."""
    if model.training or generator is None:
        raise ValueError("condition-chunked rollout requires eval mode and a seeded generator")
    mode = observation_config.get("mode", "endpoint_smooth")
    if (
        mode not in {"hard", "endpoint", "endpoint_smooth"}
        or not observation_config.get("final_clamp", True)
    ):
        raise ValueError("condition-chunked rollout requires a pointwise final clamp")
    if len(batch.sample_ids) <= chunk_size:
        return differentiable_rf_rollout(
            model, batch, steps=steps, solver=solver, generator=generator,
            observation_config=observation_config, step_observer=step_observer,
        )

    from torch.utils.checkpoint import checkpoint

    model._validate_batch(batch, require_target=False)
    batch = replace(batch, target_fields=None)
    # Draw once with the original shape, even when chunk sizes or generator
    # offsets vary. Splitting the normal draw would change its CUDA stream.
    weights = model.sample_rff_weights(batch.query_coords, generator=generator)

    def integrate(chunk_weights, chunk):
        trace = []

        def record_step(_step, state):
            trace.append(state)

        prediction = differentiable_rf_rollout(
            model, chunk, steps=steps, solver=solver, generator=generator,
            observation_config=observation_config,
            step_observer=record_step if step_observer is not None else None,
            rff_weights=chunk_weights,
        )
        return prediction, trace

    outputs, traces = [], []
    for start in range(0, len(batch.sample_ids), chunk_size):
        stop = min(start + chunk_size, len(batch.sample_ids))
        chunk = slice_observation_batch(batch, start, stop)
        if torch.is_grad_enabled():
            output, trace = checkpoint(
                integrate, weights[start:stop], chunk,
                use_reentrant=False, preserve_rng_state=True,
            )
        else:
            output, trace = integrate(weights[start:stop], chunk)
        outputs.append(output)
        traces.append(trace)

    if step_observer is not None:
        for step, states in enumerate(zip(*traces, strict=True)):
            step_observer(step, torch.cat(states))
    return torch.cat(outputs)


def _endpoint_consistency(
    prediction: torch.Tensor,
    batch: ObservationBatch,
    observation_config: dict,
) -> torch.Tensor:
    """Apply the shared endpoint constraint to non-RF differentiable inference."""
    mode = str(observation_config.get("mode", "endpoint_smooth"))
    if mode not in MODES:
        raise ValueError(f"unknown observation consistency mode {mode!r}")
    if mode == "none":
        return prediction
    if mode == "endpoint_smooth":
        values, mask = smooth_maps(
            batch,
            prediction.shape[-1],
            sigma=float(observation_config.get("sigma", 0.05)),
            chunk_size=int(observation_config.get("chunk_size", 4096)),
        )
        blend = (float(observation_config.get("strength", 1.0)) * mask).clamp(0.0, 1.0)
        prediction = prediction * (1.0 - blend) + values * blend
    else:
        prediction = clamp_observations(
            prediction,
            batch,
            strength=float(observation_config.get("strength", 1.0)),
        )
    if bool(observation_config.get("final_clamp", True)):
        prediction = clamp_observations(prediction, batch)
    return prediction


def differentiable_reconstruction(
    model,
    batch: ObservationBatch,
    *,
    steps: int,
    solver: str,
    generator: torch.Generator,
    observation_config: dict,
    step_observer=None,
) -> torch.Tensor:
    """Dispatch one common coherence path without inspecting model names."""
    chunk_size = getattr(model, "rollout_condition_chunk_size", None)
    if chunk_size is not None:
        return _condition_chunked_rollout(
            model, batch, chunk_size=chunk_size, steps=steps, solver=solver,
            generator=generator, observation_config=observation_config, step_observer=step_observer,
        )
    wrapper = getattr(model, "reconstruct_with_observation_config", None)
    if wrapper is not None:
        return wrapper(batch, steps=steps, solver=solver, generator=generator,
                       observation_config=observation_config)
    native_observer = (
        {"step_observer": step_observer}
        if step_observer is not None and getattr(model, "supports_native_step_observer", False) else {}
    )
    if observation_config.get("mode") == "native":
        expected_solver = getattr(model, "native_solver", None)
        if expected_solver is not None and solver != expected_solver:
            raise ValueError(f"native rollout requires solver={expected_solver}")
        native = getattr(model, "differentiable_reconstruct", None)
        if native is None:
            raise ValueError("native observation mode requires differentiable_reconstruct")
        return native(batch, steps=steps, generator=generator, **native_observer)
    if hasattr(model, "sample_source") and hasattr(model, "velocity"):
        return differentiable_rf_rollout(
            model,
            batch,
            steps=steps,
            solver=solver,
            generator=generator,
            observation_config=observation_config,
            step_observer=step_observer,
        )
    native = getattr(model, "differentiable_reconstruct", None)
    if native is None:
        raise ValueError(
            "post-training source declares differentiable rollout but exposes neither "
            "flow hooks nor differentiable_reconstruct"
        )
    prediction = native(batch, steps=steps, generator=generator, **native_observer)
    return _endpoint_consistency(prediction, batch, observation_config)
