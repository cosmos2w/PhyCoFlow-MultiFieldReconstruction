"""Add the full-grid spatial score to the existing sampled Scale family."""

from __future__ import annotations

from dataclasses import replace

import torch

from ..coherence.spatial_scale import SIDE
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


def _check_support(batch: ObservationBatch, step: int):
    b = len(batch.sample_ids)
    q = batch.metadata.get("query_indices")
    if (
        batch.target_fields is None
        or batch.target_fields.shape != (b, SIDE**2, 3)
        or not batch.query_valid_mask.all()
        or not isinstance(q, torch.Tensor)
        or not torch.equal(q, torch.arange(SIDE**2, device=q.device).expand(b, -1))
    ):
        raise ValueError("Spatial Scale requires complete ordered 256x256 fields")
    if step == 0:
        axis = torch.linspace(0, 1, SIDE, device=batch.query_coords.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        xy = torch.stack([x, y], -1).reshape(1, -1, 2)
        coords = batch.query_coords[..., :2]
        if not torch.allclose(coords, xy.to(coords).expand(b, -1, -1), atol=2e-6, rtol=0):
            raise ValueError("Spatial Scale requires row-major, normalized grid coordinates")


def dense_scale(
    model, complete, config, *, step, seed, count, scale, boundary, native_members=None
):
    """Use the same sensors, two independent draws and final clamp as sampled SSS."""
    if model.training or boundary is None:
        raise ValueError("Spatial Scale requires an eval-mode model and factored VJP")
    if count != 2 or (native_members is not None and len(native_members) != count):
        raise ValueError("Spatial Scale requires two independent conditional draws")
    _check_support(complete, step)
    if native_members is not None:
        # Grid models already generated full fields. Keep the live model graph
        # shared so the endpoint VJP combines sparse and dense derivatives.
        native_members = tuple(boundary.leaf(value) for value in native_members)

    total = len(complete.sample_ids)
    chunk_size = config["coherence"]["scalable_anchored_coherence"]["spatial_chunk_size"]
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
        draws = fields.transpose(-1, -2).reshape(b, count, 3, SIDE, SIDE)
        target = complete.target_fields[start:stop].transpose(-1, -2).reshape(b, 3, SIDE, SIDE)
        score, attraction, separation = scale.components(draws, target)
        loss = score.mean()
        if native_members is None:
            loss = _record_mean(loss, model, boundary)
        parts.append((b / total, loss, attraction.detach().mean(), separation.detach().mean()))

    # Weight by condition count, including a short final chunk.
    loss, attraction, separation = (sum(part[0] * part[i] for part in parts) for i in (1, 2, 3))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite spatial Scale score")
    breakdown = {"attraction": attraction, "separation": separation, "score": loss.detach()}
    result = FamilyResult(
        {"multiscale_spectrum.spatial_scale": TermResult(None, loss)},
        None,
        loss,
        {"score_breakdown": {"scale.spatial_scale": breakdown}},
    )
    evidence = {
        "sample_ids": list(complete.sample_ids),
        "groups": len(parts),
        "members": count,
        "query_points": SIDE**2,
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
    # The recorded dense adjoint only exposes a batch scalar.
    terms = {**original.component_results, **spatial.component_results}
    return FamilyResult(terms, None, loss, diagnostics)
