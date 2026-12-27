"""Read-only, matched native SSS assessment from cached model-unit endpoints."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..coherence import build_enabled_families
from ..coherence.increment_position import IncrementPosition
from ..coherence.query_runtime import ScalableQueryAdapter
from ..coherence.query_sampling import full_target_query_batch
from ..coherence.state_compute import score_family
from ..config import load_config
from ..config.spatial_support import native_prefit
from ..data.manifest import dataset_fingerprint
from ..training.increment_observer import native_increment_geometry, validate_increment_identity
from ..training.run_store import file_sha256, load_project_checkpoint
from ..training.scalable_fitting import _digest, validate_scalable_artifacts
from ..training.spatial_observation import (
    NATIVE_PREFIT_VERSION,
    native_prefit_binding,
    observation_design,
    periodic_design,
    spatial_coordinates,
)
from .increment_comparison import render_increment_comparison
from .increment_panel import Lag, PanelSpec, measure_increment_panel


def load_observer(run, dataset):
    """Read one frozen observer for both endpoints. Never fit missing artifacts."""
    run = Path(run)
    config = load_config(run / "resolved_config.yaml")
    settings = config["coherence"]["scalable_anchored_coherence"]
    if settings.get("scale_objective") != "increment" or "spatial_fraction" not in settings:
        raise ValueError("requires a spatial increment run")

    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    recorded = manifest["sss_spatial_support"]
    if (
        recorded.get("increment_position") != settings.get("increment_position")
        or recorded["fraction"] != settings["spatial_fraction"]
        or recorded.get("position_version") not in (None, "physical_origin_v1")
    ):
        raise ValueError("recorded spatial support differs from the resolved run configuration")

    def read(name):
        return torch.load(run / "artifacts" / name, map_location="cpu", weights_only=True)

    families = build_enabled_families(config["coherence"], dataset.data_spec, dataset.normalizer)
    for name in ("global_distribution", "topology"):
        path = run / "artifacts" / (name + "_family.pt")
        if file_sha256(path) != manifest["coherence_family_state_sha256s"][name]:
            raise ValueError(f"frozen family identity mismatch for {name}")
        families[name].load_state_artifact(read(path.name))
    core = read("scalable_coherence.pt")
    validate_scalable_artifacts(core, core["provenance"])
    native = native_prefit(config)
    if native != (core["provenance"]["definition_version"] == NATIVE_PREFIT_VERSION):
        raise ValueError("frozen prefit version does not match native support policy")
    frozen = read("increment_scale.pt")
    # Older archives may distribute the observer without model weights. Where
    # retained, the last checkpoint independently attests the legacy calibration.
    last = run / "checkpoints/last.pt"
    checkpoint = None
    if "increment_sha256" not in manifest and "manifest_bound" not in frozen and last.is_file():
        checkpoint = load_project_checkpoint(last, mmap=True)
    validate_increment_identity(manifest, frozen, checkpoint)
    del checkpoint
    binding, scales = frozen["binding"], frozen["scales"]
    if "increment_sha256" in manifest and binding["dataset"] != dataset_fingerprint(dataset.path):
        raise ValueError("assessment field archive differs from the frozen TRAIN calibration")
    coords = spatial_coordinates(dataset, config)
    vectors = settings["increment_displacements"]
    periodic = periodic_design(dataset, config)
    geometry, support = native_increment_geometry(dataset, config, periodic=periodic, frozen=frozen)
    if (
        binding["support"] != support
        or binding["split"] != "train"
        or binding["fields"] != list(dataset.field_names)
        or binding["normalizer"] != dataset.normalizer.digest()
        or binding["displacements"] != vectors
        or frozen["sha256"] != _digest([binding, scales])
    ):
        raise ValueError("native support, normalization or TRAIN calibration mismatch")
    design = observation_design(dataset, coords, geometry, families["topology"].grid_shape, periodic)
    if hasattr(dataset, "domain") and (
        recorded.get("domain") != dataset.physical_measure_receipt["sha256"]
        or not torch.equal(families["topology"].domain_mask, dataset.domain.mask)
    ):
        raise ValueError("frozen physical domain or Shape mask differs")
    if recorded["native_points"] != geometry.point_count or tuple(recorded["grid_shape"]) != tuple(
        families["topology"].grid_shape
    ):
        raise ValueError("recorded native support or Shape raster differs")
    if native and (recorded.get("prefit") != native_prefit_binding(design.full())
                   or manifest.get("native_prefit_sha256") != core["sha256"]):
        raise ValueError("frozen native prefit or physical Shape projection mismatch")
    position = None
    if "increment_position" in settings:
        position = IncrementPosition.build(
            coords,
            design.full().edges,
            settings["increment_position"],
            sites=design.full().sites,
            full_geometry=design.geometry,
            periods=config["dataset"]["physical_measure"]["periods"] if periodic else None,
        )
    lags = tuple(
        Lag(str(tuple(v)), math.hypot(*v), 1 / len(vectors), len(s.origin_indices))
        for v, s in zip(vectors, geometry.stencils, strict=True)
    )
    return {
        "families": families,
        "core": core,
        "design": design,
        "position": position,
        "scales": scales,
        "lags": lags,
        "support": support,
        "train_calibration": frozen["sha256"],
    }


@torch.no_grad()
def measure_full_domain(
    reference,
    models,
    *,
    families,
    core,
    design,
    scales,
    lags,
    support,
    train_calibration,
    dataset,
    split,
    sample_ids,
    distance_unit,
    chunk_size=1,
    position=None,
    include_field_mse=False,
):
    """Return the existing increment panel plus per-condition family scores."""
    validate_scalable_artifacts(core, core["provenance"])
    fields = tuple(core["provenance"]["field_order"])
    plan = design.full()
    topology = families["topology"]
    state = families["global_distribution"]
    if (
        any(tuple(f.field_names) != fields for f in (state, topology))
        or len(plan.cell_ids) != math.prod(topology.grid_shape)
        or reference.shape[1] != design.geometry.point_count
    ):
        raise ValueError("native field order or support differs")
    if topology.native_masked and not torch.equal(topology.domain_mask.flatten(), design.cell_valid_mask):
        raise ValueError("physical Shape domain differs")
    queries = full_target_query_batch(len(fields))
    spec = PanelSpec(
        dataset,
        split,
        tuple(sample_ids),
        fields,
        ("model",) * len(fields),
        support,
        train_calibration,
        distance_unit,
        lags,
        queries,
    )
    panel = measure_increment_panel(
        spec, plan.edges, scales, reference, models, chunk_size=chunk_size, position=position,
        storage_sites=plan.sites if len(plan.sites) != reference.shape[1] else None
    )
    adapter = ScalableQueryAdapter(families, core["shape_artifact"])
    scores = {}
    for name, model in models.items():
        parts, risks = [], []
        for start in range(0, len(reference), chunk_size):
            sl = slice(start, start + chunk_size)
            y = torch.as_tensor(reference[sl], dtype=torch.double)
            x = torch.as_tensor(model.values[sl], dtype=torch.double).transpose(0, 1)
            if len(plan.sites) != reference.shape[1]:
                y, x = y[:, plan.sites], x[:, :, plan.sites]
            mass = plan.state_mass.double().expand(len(y), -1)
            if include_field_mse:
                from ..coherence.physical_risk import physical_field_mse
                risks.append(physical_field_mse(x, y, mass).mean(0))
            converted = [state._in_declared_units(draw, y) for draw in x]
            occupation, _ = score_family(
                torch.stack([pair[0] for pair in converted]),
                converted[0][1],
                mass,
                mass,
                core["state_bank"],
                mode=model.mode,
                channel_weights=state.components_by_key["self_marginal_w2"].channel_weights,
                marginal_weight=state.component_weights["self_marginal_w2"],
                mixed_weight=state.component_weights.get("cross_joint_topk_swd", 0.0),
            )
            context = {
                "_spatial_support": plan,
                "exhaustive_shape_queries": True,
                "field_order": fields,
                "conditional_draws": tuple(x[1:]),
                "score_all_conditional_draws": True,
                "scoring_mode": "deterministic" if model.mode == "paired" else "conditional",
            }
            shape = adapter.score(
                "topology",
                x[0],
                y,
                coordinates=None,
                context=context,
                batch=queries,
                coefficients={},
            )[0]
            parts.append(torch.stack([occupation.per_sample_cost, shape.per_sample_cost]))
        occupation, shape = torch.cat(parts, dim=1).numpy()
        scores[name] = {
            "State": occupation,
            "Shape": shape,
            **{
                k: v["score"]
                for k, v in panel.scores(name).items()
                if k in ("Scale", "Self", "Mutual")
            },
        }
        if include_field_mse:
            mse = torch.cat(risks).numpy()
            scores[name].update({f"{field} member MSE (model units²)": mse[:, i]
                                 for i, field in enumerate(fields)})
        if not all(np.isfinite(v).all() for v in scores[name].values()):
            raise ValueError("nonfinite SSS scores")
    return panel, scores, core["sha256"]


def render_full_domain(result, output, *, before, after, **options):
    """Keep the signed lag plots and add matched family scores on separate axes."""
    import matplotlib.pyplot as plt

    panel, scores, observer = result
    output = Path(output)
    render_increment_comparison(panel, output, before=before, after=after, **options)
    panel.save(output / "increments.npz")
    (output / "observer.txt").write_text(
        f"core={observer}\nsupport={panel.spec.support}\nincrement={panel.spec.train_calibration}\n"
    )
    keys = list(scores[before])
    with (output / "sss.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "sample_id", *keys])
        for name in (before, after):
            for i, sample in enumerate(panel.spec.sample_ids):
                writer.writerow([name, sample, *[scores[name][k][i] for k in keys]])
    fig, axes = plt.subplots(1, len(keys), figsize=(3 * len(keys), 3.6), layout="constrained")
    for ax, key in zip(axes, keys, strict=True):
        means = [scores[name][key].mean() for name in (before, after)]
        bars = ax.bar([0, 1], means, color=["#63788a", "#127d73"])
        ax.set_xticks([0, 1], ["Before", "After"])
        ax.bar_label(bars, fmt="%.4g")
        ax.set_title(key)
        ax.margins(y=0.2)
    fig.suptitle(f"{panel.spec.dataset} · {panel.spec.split} · {before} → {after} · mean score")
    if panel.roots is not None:
        fig.suptitle(
            f"{panel.spec.dataset} · {panel.spec.split} · regional Scale α={panel.locality:g}, bins {panel.bins} · {before} → {after}"
        )
    for ext in ("pdf", "png"):
        fig.savefig(output / f"sss.{ext}", dpi=160)
    plt.close(fig)
