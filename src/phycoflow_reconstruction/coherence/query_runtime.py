"""Explicit integration adapter for scalable selected Scale and pooled Shape."""

from __future__ import annotations

import math

import torch

from ..contracts import FamilyResult, TermResult
from .families.multiscale_spectrum.statistics import (
    piecewise_fluctuations,
    piecewise_means,
    spectral_coefficients,
)
from .families.topology.betti_curves import gaussian_blur
from .families.topology.geometry import rasterize_fields
from .scale_compute import exhaustive_additive_scale, sampled_scale
from .query_sampling import ConditionQueryGroups


def _scale_statistics(family, fields, *, include_band_power=False):
    selected = family._select(fields)
    g = family._geometry_tensors(family.compute_dtype)
    fluctuations = piecewise_fluctuations(selected, g["piece_measures"], g["pieces"])
    coef = spectral_coefficients(fluctuations, g["basis"] * g["mass"][:, None])
    means = piecewise_means(selected, g["piece_measures"])
    power = torch.einsum("sk,bkc->bsc", g["filters"].square(), coef.square())
    logpower = torch.log1p(power / family.power_floor.to(power)).reshape(len(fields), -1)
    denominator = family.relation_self_scale.to(logpower) * math.sqrt(
        family.relation_self_scale.numel()
    )
    result = (coef, means, logpower / denominator)
    return (*result, power) if include_band_power else result


def _sampled_scale_feedback(leaves, batch, condition_count):
    groups = (batch.slices(condition_count) if isinstance(batch, ConditionQueryGroups)
              else ((slice(None), batch),))
    selected = {kind: {} for kind in leaves}
    for conditions, group in groups:
        for kind, draws in (("self", group.self_queries), ("pair", group.pair_queries)):
            for draw in draws:
                selected[kind].setdefault(draw.index, []).append(leaves[kind][draw.index][conditions])
    return {
        kind: {index: values[0] if len(values) == 1 else torch.cat(values)
               for index, values in rows.items()}
        for kind, rows in selected.items()
    }


def _shape_raster(family, fields, support):
    return gaussian_blur(
        rasterize_fields(
            fields,
            family.neighbor_indices if support is None else support.cell_ids,
            (family.neighbor_weights if support is None else support.cell_weights).to(fields),
            family.grid_shape,
        ),
        family.smoothing_sigma,
        family.periodic,
        radius=family.smoothing_radius,
    ).float()


def _shape_grid(family, fields, reference, support=None):
    fields, _ = family._units_and_fields(fields, reference)
    return _shape_raster(family, fields, support)


def _shape_grid_pair(family, fields, reference, support):
    fields, reference = family._units_and_fields(fields, reference.detach())
    with torch.no_grad():
        target = _shape_raster(family, reference, support)
    return _shape_raster(family, fields, support), target


def _draws(context, first, count):
    supplied = tuple((context or {}).get("conditional_draws", ()))
    if len(supplied) < count - 1:
        raise ValueError("missing independent conditional draws")
    all_draws = (
        supplied
        if (context or {}).get("score_all_conditional_draws", False)
        else supplied[: count - 1]
    )
    if any(x.shape != first.shape for x in all_draws):
        raise ValueError("conditional draw shape mismatch")
    return (first, *all_draws)


def _result(blocks, weights, family, *, total=None):
    result = {}
    for name, value in blocks.items():
        if value is not None:
            result[f"{family}.{name}"] = TermResult(value, value.mean())
    if total is None:
        total = sum(weights[name] * value for name, value in blocks.items() if value is not None)
    if not torch.isfinite(total).all():
        raise FloatingPointError("nonfinite scalable query objective")
    components = {
        f"{family}.{name}": {
            "weight": weights[name],
            "executed": True,
            "raw_scalar_loss": float(value.mean().detach()),
            "weighted_scalar_contribution": float((weights[name] * value.mean()).detach()),
        }
        for name, value in blocks.items()
        if value is not None
    }
    return FamilyResult(
        result,
        total,
        total.mean(),
        diagnostics={
            "definition": "round8_query_adapter_v1",
            "weights": weights,
            "components": components,
        },
    )


def score(
    name, original_family, prediction, reference, coordinates, context, sampler_batch, coefficients
):
    """Return (FamilyResult, scalar semantic blocks).

    ``coefficients`` supplies positive frozen ``signed/joint/log_power_self/rho``
    or ``self/mutual`` multipliers. Shape also requires ``shape_object`` fitted on
    the exact raster, field ordering and TRAIN transform. Family physical weights
    are applied before these multipliers. This function never draws a batch.
    """
    capture_score_components = bool((context or {}).get("_capture_score_components", False))
    score_breakdown = {}
    if name in ("multiscale_spectrum", "scale") and (context or {}).get("_increment_observer"):
        from .increment_scale import sampled_increment_scale

        geometry, scales, _ = context["_increment_observer"]
        deterministic = context.get("scoring_mode") == "deterministic"
        draws = (prediction,) if deterministic else _draws(context, prediction, 2)
        mode = "paired" if deterministic else ("empirical" if context.get("_empirical_teacher") else "conditional")
        members = torch.stack(draws)
        groups = (sampler_batch.slices(len(reference)) if isinstance(sampler_batch, ConditionQueryGroups)
                  else ((slice(None), sampler_batch),))
        results = [
            sampled_increment_scale(
                members[:, conditions], reference[conditions].detach(), group, geometry, scales,
                position=context.get("_increment_position"), mode=mode,
                capture_score_components=capture_score_components,
            )
            for conditions, group in groups
        ]
        values = dict(results[0])
        if len(results) > 1:
            for key in ("score", "self", "mutual"):
                if values[key] is not None:
                    values[key] = torch.cat([row[key] for row in results])
            values["leaves"] = {}
            for kind in ("self", "pair"):
                by_index = {}
                for row in results:
                    for index, leaf in row["leaves"][kind].items():
                        by_index.setdefault(index, []).append(leaf)
                values["leaves"][kind] = {
                    index: torch.cat(leaves) for index, leaves in by_index.items()
                }
            if capture_score_components:
                values["score_breakdown"] = {
                    group: {
                        term: torch.cat([row["score_breakdown"][group][term] for row in results])
                        for term in parts
                    }
                    for group, parts in values["score_breakdown"].items()
                }
        blocks = {"increment_self": values["self"]}
        if values["mutual"] is not None:
            blocks["increment_mutual"] = values["mutual"]
        weights = {key: 1 / len(blocks) for key in blocks}
        result = _result(blocks, weights, "multiscale_spectrum", total=values["score"])
        result.diagnostics.update(score_definition=values["version"], scoring_mode=mode)
        if capture_score_components:
            result.diagnostics["score_breakdown"] = {
                f"scale.increment_{group}": {
                    term: value.detach().mean() / len(blocks) for term, value in parts.items()
                }
                for group, parts in values["score_breakdown"].items() if group != "increment"
            }
        return result, {"increment": result.scalar_loss}, values["leaves"]
    if name in ("multiscale_spectrum", "scale"):
        f = original_family
        if not f.fitted or not hasattr(f, "relation_extension") or not f.mean_augmented:
            raise ValueError("fitted mean-augmented relation Scale family required")
        if f.settings.almost_fair_alpha != 1 or f.settings.coherence_crps_weight != 0:
            raise ValueError("fair alpha one and relation rho configuration required")
        f._require_ready(prediction, coordinates)
        exhaustive_additive = bool((context or {}).get("_scale_exhaustive_additive", False))
        stats_options = {"include_band_power": True} if exhaustive_additive else {}
        exhaustive_exposure = None
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            with torch.no_grad():
                cached = (context or {}).get("compiled_scale_reference")
                target_stats = (
                    _scale_statistics(f, reference, **stats_options) if cached is None else cached
                )
                target, target_means, target_desc = target_stats[:3]
            deterministic = (context or {}).get("scoring_mode") == "deterministic"
            draws = (
                (prediction,) if deterministic else _draws(context, prediction, f.conditional_draws)
            )
            stats = [_scale_statistics(f, x, **stats_options) for x in draws]
            draw_coef, draw_means, desc = (
                torch.stack([item[i] for item in stats]) for i in range(3)
            )
            if context is not None and context.get("_reuse_scale_for_expanded", False):
                context["_expanded_scale_coefficients"] = (draw_coef, target)
            scale_args = dict(
                filters=f.filters,
                scales=f.band_scale,
                mass=f.mass,
                power_floor=f.power_floor,
                band_weights=f._band_weights(f.compute_dtype, prediction.device),
                mode="paired" if deterministic else ("empirical" if context.get("_empirical_teacher") else "conditional"),
                capture_score_components=capture_score_components,
            )
            mean_args = {
                "draw_piece_means": draw_means,
                "target_piece_means": target_means,
                "piece_weights": f.piece_measures.sum(dim=1),
                "mean_scales": f.piece_mean_scale,
                "mean_weight": f.settings.mean_weight,
            }
            joint_only = (context or {}).get("_scale_joint_anchor", False)
            if joint_only:
                from .families.multiscale_spectrum.losses import (
                    joint_spectral_energy_score, paired_joint_spectral_mean_distance,
                )
                if deterministic:
                    paired_args = dict(mean_args)
                    paired_args["prediction_piece_means"] = paired_args.pop("draw_piece_means")[0]
                    joint = paired_joint_spectral_mean_distance(
                        draw_coef[0], target, filters=f.filters, scales=f.band_scale,
                        mass=f.mass, **paired_args)
                    if capture_score_components:
                        score_breakdown["joint"] = {"attraction": joint.detach(),
                                                    "separation": torch.zeros_like(joint),
                                                    "score": joint.detach()}
                else:
                    joint_values = joint_spectral_energy_score(
                        draw_coef, target, filters=f.filters, scales=f.band_scale,
                        mass=f.mass, empirical=bool(context.get("_empirical_teacher")), **mean_args)
                    joint = joint_values[0]
                    if capture_score_components:
                        score_breakdown["joint"] = dict(zip(
                            ("score", "attraction", "separation"),
                            (value.detach() for value in joint_values),
                        ))
                blocks = {"version": "joint_anchor_v1", "joint": joint,
                          "leaves": {"self": {}, "pair_signed": {}, "pair_rho": {}}}
            elif exhaustive_additive:
                blocks = exhaustive_additive_scale(
                    draw_coef, target, self_descriptors=desc, target_self_descriptor=target_desc,
                    mean_kwargs=mean_args, **scale_args,
                    band_power=(torch.stack([item[3] for item in stats]),
                                target_stats[3] if len(target_stats) == 4 else None),
                )
                exhaustive_exposure = {
                    "scale_exhaustive_self_condition_leaves": len(prediction) * len(blocks["leaves"]["self"]),
                    "scale_exhaustive_pair_condition_leaves": len(prediction) * len(blocks["leaves"]["pair_signed"]),
                }
            elif isinstance(sampler_batch, ConditionQueryGroups):
                groups = list(sampler_batch.slices(len(prediction)))
                blocks = sampled_scale(draw_coef, target, groups[0][1],
                    self_descriptors=desc, target_self_descriptor=target_desc,
                    mean_kwargs=mean_args, _anchors_only=True, **scale_args)
                pieces = []
                for sl, group in groups:
                    group_means = {**mean_args, "draw_piece_means": draw_means[:, sl],
                                   "target_piece_means": target_means[sl]}
                    pieces.append(sampled_scale(draw_coef[:, sl], target[sl], group,
                        self_descriptors=desc[:, sl], target_self_descriptor=target_desc[sl],
                        mean_kwargs=group_means, _skip_anchors=True, **scale_args))
                for key in ("signed", "rho"):
                    blocks[key] = None if pieces[0][key] is None else torch.cat([part[key] for part in pieces])
                    if capture_score_components and key in pieces[0]["score_breakdown"]:
                        blocks["score_breakdown"][key] = {
                            term: torch.cat([part["score_breakdown"][key][term] for part in pieces])
                            for term in ("attraction", "separation", "score")
                        }
                blocks["leaves"] = {
                    kind: {index: torch.cat([part["leaves"][kind][index] for part in pieces if index in part["leaves"][kind]])
                           for index in set().union(*(part["leaves"][kind] for part in pieces))}
                    for kind in ("self", "pair_signed", "pair_rho")
                }
            else:
                blocks = sampled_scale(
                draw_coef,
                target,
                sampler_batch,
                **scale_args,
                self_descriptors=desc,
                target_self_descriptor=target_desc,
                mean_kwargs=mean_args,
                )
        score_version = blocks.pop("version")
        raw_leaves = blocks.pop("leaves")
        score_breakdown.update(blocks.pop("score_breakdown", {}))
        unit = coefficients.get("_difficulty_units", {})
        signed_unit, rho_unit = (
            float(unit.get("scale.signed", 1.0)),
            float(unit.get("scale.rho", 1.0)),
        )
        leaves = {
            "self": {i: v / signed_unit for i, v in raw_leaves["self"].items()},
            "pair": {
                i: raw_leaves["pair_signed"][i] / signed_unit
                + f.relation_extension["rho_weight"] * v / rho_unit
                for i, v in raw_leaves["pair_rho"].items()
            },
        }
        if exhaustive_exposure is not None:
            leaves = _sampled_scale_feedback(leaves, sampler_batch, len(prediction))
        physical = {
            "signed": 1.0,
            "joint": f.settings.joint_energy_score_weight,
            "log_power_self": f.relation_extension["self_weight"],
            "rho": f.relation_extension["rho_weight"],
        }
        if joint_only:
            # The fitted multiplier applies to the raw joint score, independent
            # of the composite's physical and calibration coefficients.
            physical["joint"] = float(context["_scale_joint_kappa"])
    elif name in ("topology", "shape"):
        f = original_family
        shape = coefficients["shape_object"]
        declaration = (context or {}).get("_shape_mixture")
        mixture = None
        shape_weights = {}
        if declaration is not None:
            from .shape_compute import resolve_shape_mixture
            mixture = resolve_shape_mixture(
                declaration,
                step=(context or {}).get("_shape_reporting_step"),
                steps_per_epoch=(context or {}).get("_shape_steps_per_epoch"),
            )
            if mixture["location_coefficient"] > 0 and shape.position is None:
                raise ValueError("Shape mixture requires a fitted positional observer")
            shape_weights = {
                "ph_coefficient": mixture["ph_coefficient"],
                "location_coefficient": mixture["effective_location_coefficient"],
            }
        if tuple(f.field_names) != tuple((context or {}).get("field_order", f.field_names)):
            raise ValueError("Shape field order differs from sampler")
        support = (context or {}).get("_spatial_support")
        if support is None:
            f._raster_map(coordinates)
        elif shape.position is not None:
            raise ValueError("spatial SSS does not accept a separate Shape position observer")
        elif f.native_masked and tuple(f.domain_mask.shape) != tuple(f.grid_shape):
            raise ValueError("native Shape requires the frozen physical domain mask")
        shape.bind_position_geometry(f)
        deterministic = (context or {}).get("scoring_mode") == "deterministic"
        draws = (prediction,) if deterministic else _draws(context, prediction, 2)

        def grid(x):
            if support is None:
                return _shape_grid(f, x, reference)
            return _shape_grid(f, x, reference, support=support)

        capture_component_tensors = bool((context or {}).get("_shape_capture_components", False))
        capture_unweighted = bool((context or {}).get("_shape_capture_unweighted_components", False))
        capture_components = capture_component_tensors or capture_score_components or capture_unweighted
        component_parts = None
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            if (support is not None and prediction.device == reference.device
                    and prediction.dtype == reference.dtype):
                # Convert the selected prediction and target together. The
                # reference conversion uses the generated endpoint's dtype.
                first_grid, target = _shape_grid_pair(f, prediction, reference, support)
            else:
                with torch.no_grad():
                    target = grid(reference.detach())
                first_grid = grid(prediction)
            grids = (first_grid, *(grid(x) for x in draws[1:]))
            mask = f.domain_mask if f.native_masked else None
            if isinstance(sampler_batch, ConditionQueryGroups):
                pieces = [shape.score(grids[0][sl], None if deterministic else grids[1][sl],
                    target[sl], group, valid_mask=mask, return_leaves=True,
                    exhaustive=bool(context.get("exhaustive_shape_queries", False)),
                    mode="paired" if deterministic else "conditional",
                    additional_members=tuple(value[sl] for value in grids[2:]),
                    empirical=bool(context.get("_empirical_teacher")),
                    return_components=capture_components,
                    capture_score_components=capture_score_components,
                    capture_unweighted_components=capture_unweighted,
                    **shape_weights)
                    for sl, group in sampler_batch.slices(len(prediction))]
                blocks = {key: torch.cat([p[0][key] for p in pieces]) for key in ("self", "mutual")}
                leaves = {kind: {index: torch.cat([p[1][kind][index] for p in pieces if index in p[1][kind]])
                    for index in set().union(*(p[1][kind] for p in pieces))} for kind in ("self", "pair")}
                if capture_components:
                    component_parts = {key: torch.cat([p[2][key] for p in pieces]) for key in pieces[0][2]}
            else:
                output = shape.score(
                    grids[0],
                    None if deterministic else grids[1],
                    target,
                    sampler_batch,
                    valid_mask=mask,
                    return_leaves=True,
                    exhaustive=bool((context or {}).get("exhaustive_shape_queries", False)),
                    mode="paired" if deterministic else "conditional",
                    additional_members=grids[2:],
                    empirical=bool(context.get("_empirical_teacher")),
                    return_components=capture_components,
                    capture_score_components=capture_score_components,
                    capture_unweighted_components=capture_unweighted,
                    **shape_weights,
                )
                blocks, leaves = output[:2]
                if capture_components:
                    component_parts = output[2]
        physical = {
            "self": f.spatial_objective.weights.get("self.persistence", 0.0),
            "mutual": f.spatial_objective.weights.get("mutual.persistence", 0.0),
        }
        unit = coefficients.get("_difficulty_units", {})
        leaves = {
            "self": {
                i: physical["self"] * v / float(unit.get("shape.self", 1.0))
                for i, v in leaves["self"].items()
            },
            "pair": {
                i: physical["mutual"] * v / float(unit.get("shape.mutual", 1.0))
                for i, v in leaves["pair"].items()
            },
        }
    else:
        raise ValueError("unsupported scalable query family")
    weights = {}
    for key in blocks:
        prefix = "scale" if name in ("multiscale_spectrum", "scale") else "shape"
        value = (1.0 if prefix == "scale" and (context or {}).get("_scale_joint_anchor", False)
                 else float(coefficients.get(f"{prefix}.{key}", coefficients.get(key, 1.0))))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("positive finite frozen block coefficient required")
        weights[key] = physical[key] * value
    family = "multiscale_spectrum" if name in ("multiscale_spectrum", "scale") else "topology"
    result = _result(blocks, weights, family)
    if family == "multiscale_spectrum":
        result.diagnostics["score_definition"] = score_version
        if exhaustive_exposure is not None:
            result.diagnostics["scale_exhaustive_exposure"] = exhaustive_exposure
        result.diagnostics["scoring_mode"] = (
            "deterministic" if deterministic else ("empirical_v" if context.get("_empirical_teacher") else "conditional_fair")
        )
    if family == "topology":
        from .query_sampling import SHAPE_SAMPLING_VERSION
        from .shape_compute import PAIRED_VERSION as PAIRED_SHAPE_VERSION
        from .shape_compute import VERSION as SHAPE_VERSION

        result.diagnostics["score_definition"] = (
            PAIRED_SHAPE_VERSION if deterministic else ("round4_empirical_v_shape_v1" if context.get("_empirical_teacher") else SHAPE_VERSION)
        )
        result.diagnostics["shape_sampling"] = SHAPE_SAMPLING_VERSION
        result.diagnostics["shape_observation"] = (
            "ph_plus_fixed_position" if shape.position is not None else "ph_only"
        )
        if mixture is not None:
            result.diagnostics["shape_mixture"] = {
                **mixture,
                "location_unit": float(shape.position.unit) if shape.position is not None else None,
            }
        result.diagnostics["scoring_mode"] = (
            "deterministic" if deterministic else ("empirical_v" if context.get("_empirical_teacher") else "conditional_fair")
        )
        if capture_component_tensors:
            labels = ("ph", "position") if shape.position is not None else ("ph",)
            result.diagnostics["shape_component_tensors"] = {
                label: sum(component_parts[f"{kind}.{label}"].mean() * weights[kind]
                           for kind in ("self", "mutual"))
                for label in labels
            }
        if capture_unweighted:
            result.diagnostics["shape_unweighted_component_tensors"] = {
                label: sum(component_parts[f"{kind}.unweighted.{label}"].mean() * weights[kind]
                           for kind in ("self", "mutual"))
                for label in ("ph", "position")
            }
        if capture_score_components:
            categories = ("ph.finite", "ph.essential", "position") if shape.position is not None else ("ph.finite", "ph.essential")
            result.diagnostics["score_breakdown"] = {
                f"shape.{kind}.{category}": {
                    term: component_parts[f"{kind}.{category}.{term}"].detach().mean() * weights[kind]
                    for term in ("attraction", "separation", "score")
                }
                for kind in ("self", "mutual") for category in categories
            }
            if mixture is not None:
                result.diagnostics["raw_score_breakdown"] = {
                    f"shape.{kind}.{category}": {
                        term: component_parts[f"{kind}.raw.{category}.{term}"].detach().mean()
                        for term in ("attraction", "separation", "score")
                    }
                    for kind in ("self", "mutual") for category in categories
                }
    elif capture_score_components:
        result.diagnostics["score_breakdown"] = {
            f"scale.{key}": {
                term: value.detach().mean() * weights[key]
                for term, value in values.items()
            }
            for key, values in score_breakdown.items()
        }
    semantic = {
        key: physical[key] * value.mean() for key, value in blocks.items() if value is not None
    }
    return result, semantic, leaves


class ScalableQueryAdapter:
    def __init__(self, families, shape_artifact):
        from .shape_compute import LazyPooledShape

        self.families = families
        self.shape = LazyPooledShape.from_state_dict(shape_artifact)

    def score(self, name, prediction, reference, *, coordinates, context, batch, coefficients):
        key = "multiscale_spectrum" if name in ("scale", "multiscale_spectrum") else "topology"
        config = dict(coefficients)
        if key == "topology":
            config["shape_object"] = self.shape
        result, blocks, leaves = score(
            key, self.families[key], prediction, reference, coordinates, context, batch, config
        )
        prefix = "scale" if key == "multiscale_spectrum" else "shape"
        if context.get("_adaptive_capture_leaves", False):
            return result, {f"{prefix}.{k}": v for k, v in blocks.items()}, leaves
        return (
            result,
            {f"{prefix}.{k}": v for k, v in blocks.items()},
            {
                kind: {i: float(v.detach().mean()) for i, v in values.items()}
                for kind, values in leaves.items()
            },
        )


def fit_pooled_shape(
    family,
    source,
    reference,
    coordinates,
    batches,
    *,
    field_mean,
    field_scale,
    provenance,
    dimensions=(0, 1),
    projections=32,
    floors=(1e-6, 1e-6),
    prepared_grids=None,
    frame_chunk_size=None,
):
    """Fit from bounded preselected query batches on cached matched TRAIN tensors.

    ``field_mean`` and ``field_scale`` are the already fitted TRAIN raster units;
    query batches are reproducible and never require enumerating field pairs.
    """
    from .shape_compute import LazyPooledShape

    if source.shape != reference.shape or len(provenance.get("sample_ids", ())) != len(source):
        raise ValueError("TRAIN source/reference and sample IDs must align")
    if prepared_grids is None:
        family._raster_map(coordinates)

    def grid(value):
        value, _ = family._units_and_fields(value, reference)
        return gaussian_blur(
            rasterize_fields(
                value, family.neighbor_indices, family.neighbor_weights.to(value), family.grid_shape
            ),
            family.smoothing_sigma,
            family.periodic,
            radius=family.smoothing_radius,
        ).float()

    with torch.no_grad():
        a, b = (grid(source), grid(reference)) if prepared_grids is None else prepared_grids
        if a.shape != b.shape or a.shape != (len(source), source.size(-1), *family.grid_shape):
            raise ValueError("prepared Shape grids must match the calibration panel")
        obj = LazyPooledShape(
            field_mean,
            field_scale,
            dimensions=dimensions,
            projections=projections,
            periodic=family.periodic,
            floors=floors,
        )
        obj.prefit_frame_chunk_size = frame_chunk_size
        for batch in batches:
            obj.accumulate(
                a, b, batch, valid_mask=family.domain_mask if family.native_masked else None
            )
    return obj.freeze(provenance=provenance)
