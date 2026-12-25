"""Score spatial errors on the shared Scale support or a complete periodic grid."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from ..contracts import FamilyResult, ObservationBatch, TermResult
from ..evaluation.fixed_groups import slice_observation_batch
from .coherence_sampling import _conditional_draw_seed
from .rollout import differentiable_reconstruction


class _RecordedMean(torch.autograd.Function):
    """Carry a dense chunk's first derivative after releasing its rollout graph."""

    @staticmethod
    def forward(ctx, value, gradients, *parameters):
        ctx.save_for_backward(*gradients)
        return value

    @staticmethod
    def backward(ctx, multiplier):
        return (None, None, *(None if g is None else multiplier * g for g in ctx.saved_tensors))


def _record_mean(loss, model, boundary):
    # The sparse family pass rescales this gradient in the same optimizer update.
    params = tuple(p for p in model.parameters() if p.requires_grad)
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    if all(g is None for g in grads):
        raise ValueError("Spatial Scale disconnected from the model")
    return boundary.leaf(_RecordedMean.apply(loss.detach(), grads, *params))


def _chunk_inputs(complete, start, stop):
    batch = slice_observation_batch(complete, start, stop)
    # Reproduce the original random Fourier features for these conditions,
    # including the full batch shape used by the seeded CUDA noise generator.
    rows = torch.arange(start, stop, device=batch.query_coords.device)
    batch.metadata.update(_rff_rows=(len(complete.sample_ids), rows), _spatial_fast_clamp=True)
    return replace(batch, target_fields=None)


def _check_support(batch: ObservationBatch, step: int, grid_shape=None, periods=None):
    """Reject masks, permutations and nonuniform lattices before applying an FFT."""
    b = len(batch.sample_ids)
    shape = tuple(grid_shape or batch.logical_shapes[0])
    n = math.prod(shape)
    q = batch.metadata.get("query_indices")
    if (
        batch.target_fields is None
        or batch.target_fields.shape[:2] != (b, n)
        or any(tuple(logical) != shape for logical in batch.logical_shapes)
        or not batch.query_valid_mask.all()
        or not isinstance(q, torch.Tensor)
        or not torch.equal(q, torch.arange(n, device=q.device).expand(b, -1))
    ):
        raise ValueError(f"Spatial Scale requires complete ordered fields of shape {shape}")
    if step == 0:
        # Axis order in the coordinate columns can differ from array order.
        # Each active coordinate must span one distinct, uniform array axis.
        coords = batch.query_coords
        active = torch.where(coords[0].amax(0) != coords[0].amin(0))[0].tolist()
        if len(active) != len(shape):
            raise ValueError("Spatial Scale requires one active coordinate per grid axis")
        if periods is not None:
            if len(periods) == coords.shape[-1]:
                periods = [periods[i] for i in active]
            if len(periods) != len(active):
                raise ValueError("Spatial Scale requires one period per active axis")
        for axis, size in enumerate(shape):
            stride = math.prod(shape[axis + 1 :])
            delta = coords[0, stride] - coords[0, 0]
            column = int(delta.abs().argmax())
            expected = torch.linspace(0, 1, size, device=coords.device, dtype=coords.dtype)
            if delta[column] < 0:
                expected = expected.flip(0)
            expected = expected.repeat_interleave(stride).repeat(math.prod(shape[:axis]))
            if not torch.allclose(coords[..., column], expected.expand(b, -1), atol=2e-6, rtol=0):
                raise ValueError("Spatial Scale requires row-major, normalized grid coordinates")
            # The seam must be one more lattice spacing beyond the last site.
            if periods is not None and not math.isclose(
                periods[active.index(column)], size / (size - 1), abs_tol=2e-6
            ):
                raise ValueError("Spatial Scale FFT period must equal grid size times cell spacing")


def _result(loss, attraction, separation, per_sample=None):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite spatial Scale score")
    breakdown = {"attraction": attraction, "separation": separation, "score": loss.detach()}
    return FamilyResult(
        {"multiscale_spectrum.spatial_scale": TermResult(per_sample, loss)},
        per_sample,
        loss,
        {"score_breakdown": {"scale.spatial_scale": breakdown}},
    )


def selected_scale(scale, members, selected):
    """Reuse the fitted Scale support and the already computed prediction leaves."""
    score, attraction, separation = scale.components(torch.stack(members, 1), selected.target_fields)
    result = _result(score.mean(), attraction.detach().mean(), separation.detach().mean(), score)
    return result, {
        "operator": "scale_basis",
        "sample_ids": list(selected.sample_ids),
        "members": len(members),
        "query_points": selected.query_coords.shape[1],
        "batch_size": len(selected.sample_ids),
    }


def dense_scale(
    model, complete, config, *, step, seed, count, scale, boundary, native_members=None
):
    """Reuse full-grid outputs or replay chunked GL draws from their original seeds."""
    if native_members is None and (model.training or boundary is None):
        raise ValueError("Chunked GL Spatial Scale requires an eval-mode model and factored VJP")
    if count != (2 if model.capabilities.generative else 1) or (
        native_members is not None and len(native_members) != count
    ):
        raise ValueError("Spatial Scale requires one deterministic output or two conditional draws")
    spectrum = config["coherence"].get("families", {}).get("multiscale_spectrum", {})
    _check_support(complete, step, scale.grid_shape, spectrum.get("geometry", {}).get("periods"))
    if native_members is not None and boundary is not None:
        # Grid models already generated full fields. Keep the live model graph
        # shared so the endpoint VJP combines sparse and dense derivatives.
        native_members = tuple(boundary.leaf(value) for value in native_members)

    total = len(complete.sample_ids)
    chunk_size = config["coherence"]["scalable_anchored_coherence"].get("spatial_chunk_size", total)
    parts, checks = [], []
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        b = stop - start
        if native_members is None:
            batch = _chunk_inputs(complete, start, stop)
            members = [
                differentiable_reconstruction(
                    model,
                    batch,
                    steps=config["rollout"]["steps"],
                    solver=config["rollout"]["solver"],
                    generator=torch.Generator(device=batch.query_coords.device).manual_seed(
                        _conditional_draw_seed(seed, j)
                    ),
                    observation_config=dict(config["observation_consistency"]),
                )
                for j in range(count)
            ]
        else:
            members = [member[start:stop] for member in native_members]
        fields = torch.stack(members, 1)
        if step == 0:
            checks.append(fields.detach())
        score, attraction, separation = scale.components(fields, complete.target_fields[start:stop])
        loss = score.mean()
        if native_members is None:
            loss = _record_mean(loss, model, boundary)
        parts.append((b / total, loss, attraction.detach().mean(), separation.detach().mean()))

    # Weight by condition count, including a short final chunk.
    loss, attraction, separation = (sum(part[0] * part[i] for part in parts) for i in (1, 2, 3))
    result = _result(loss, attraction, separation)
    evidence = {
        "operator": "periodic_fft",
        "sample_ids": list(complete.sample_ids),
        "groups": len(parts),
        "members": count,
        "query_points": scale.point_count,
        "batch_size": total,
    }
    return result, evidence, torch.cat(checks) if checks else None


def compare_shared_sites(check, sparse, selected):
    """Reject mismatched policy or draw replay before the first update."""
    idx = selected.metadata["query_indices"][0].to(check.device)
    reference = torch.stack([m.detach() for m in sparse], 1)
    diff = (check.index_select(2, idx) - reference).float()
    relative = float(
        torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(reference).clamp_min(1e-8)
    )
    if not relative < 1e-3:
        raise ValueError(f"Spatial Scale shared-site rollout mismatch, relative L2={relative}")
    return {"shared_site_relative_l2": relative, "shared_site_max_abs": float(diff.abs().max())}


def add_spatial_scale(original: FamilyResult, spatial: FamilyResult, settings) -> FamilyResult:
    """Combine both terms in one Scale row after the original probes and sampling."""
    c = settings["spatial_c"]
    factor = settings["spatial_weight"] * settings["spatial_r"]
    loss = c * (original.scalar_loss + factor * spatial.scalar_loss)
    diagnostics = dict(original.diagnostics)
    diagnostics["score_definition"] = "composite_plus_spatial_scale"
    diagnostics["weights"] = {key: c * weight for key, weight in diagnostics["weights"].items()}
    diagnostics["weights"]["spatial_scale"] = c * factor
    components = {
        path: {
            **item,
            "weight": c * item["weight"],
            "weighted_scalar_contribution": c * item["weighted_scalar_contribution"],
        }
        for path, item in diagnostics["components"].items()
    }
    raw = float(spatial.scalar_loss.detach())
    components["multiscale_spectrum.spatial_scale"] = {
        "weight": c * factor,
        "executed": True,
        "raw_scalar_loss": raw,
        "weighted_scalar_contribution": c * factor * raw,
    }
    diagnostics["components"] = components
    if "score_breakdown" in diagnostics:
        diagnostics["score_breakdown"] = {
            key: {term: multiplier * value for term, value in parts.items()}
            for block, multiplier in ((original, c), (spatial, c * factor))
            for key, parts in block.diagnostics["score_breakdown"].items()
        }
    per_sample = None
    if original.per_sample_cost is not None and spatial.per_sample_cost is not None:
        per_sample = c * (original.per_sample_cost + factor * spatial.per_sample_cost)
    terms = {**original.component_results, **spatial.component_results}
    return FamilyResult(terms, per_sample, loss, diagnostics)
