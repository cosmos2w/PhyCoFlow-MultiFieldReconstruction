"""Resolve and cache the common SSS support independently of field-risk quadrature."""

from pathlib import Path

import torch
import yaml

from ..coherence.increment_position import IncrementPosition
from ..coherence.spatial_support import SpatialDesign
from ..config.spatial_support import native_prefit
from .coherence_sampling import _coherence_query_seed
from .scalable_fitting import _digest


def resolve_spatial_config(config, resume):
    """Mark new increment runs explicitly. An unmarked historical resume stays unmarked."""
    coherence = config.get("coherence", {})
    settings = coherence.get("scalable_anchored_coherence", {})
    if settings.get("scale_objective") != "increment" or "spatial_fraction" in settings:
        return config
    fraction = 1.0
    if resume is not None:
        saved = yaml.safe_load((Path(resume) / "resolved_config.yaml").read_text(encoding="utf-8"))
        fraction = saved["coherence"]["scalable_anchored_coherence"].get("spatial_fraction")
        if fraction is None:
            if "increment_position" in settings:
                raise ValueError("legacy resumes cannot add position measurements")
            return config
    return {
        **config,
        "coherence": {
            **coherence,
            "scalable_anchored_coherence": {**settings, "spatial_fraction": fraction},
        },
    }


def native_rollout(model, config):
    settings = config.get("coherence", {}).get("scalable_anchored_coherence", {})
    return model.capabilities.structured_grid_required or "spatial_fraction" in settings


def spatial_coordinates(dataset, config):
    """Use only verified physical axes. Preserve all columns in the model batch."""
    raw = dataset[0].coordinates_raw.double().cpu()
    measure = config["dataset"].get("physical_measure")
    if isinstance(measure, dict) and measure.get("provider") == "uniform_periodic_grid":
        if raw.shape[1] not in (2, 3) or (raw.shape[1] == 3 and not (raw[:, 2] == raw[0, 2]).all()):
            raise ValueError(
                "periodic SSS requires an x,y plane with an optional constant third column"
            )
        return raw[:, :2]
    return raw


def periodic_design(dataset, config):
    """Share the same wrapped native edges between TRAIN fitting and scoring."""
    measure = config["dataset"].get("physical_measure")
    if not isinstance(measure, dict) or measure.get("provider") != "uniform_periodic_grid":
        return None
    from ..coherence.periodic_support import periodic_lattice_design

    raster = config["coherence"]["families"]["topology"]["geometry"]
    raw = spatial_coordinates(dataset, config)
    period = torch.tensor(measure["periods"], dtype=torch.float64)
    # The prefit families see min-max normalized coordinates. Native edges
    # and the physical measure use the unscaled coordinate columns.
    normalized = period / (raw.amax(0) - raw.amin(0))
    if not torch.allclose(normalized, torch.tensor(raster["periods"], dtype=torch.float64)):
        raise ValueError("periodic Shape and Scale periods disagree with the native grid")
    return periodic_lattice_design(
        raw,
        config["coherence"]["scalable_anchored_coherence"]["increment_displacements"],
        periods=period,
        grid_shape=raster["grid_shape"],
    )


NATIVE_PREFIT_VERSION = "native_state_shape_v1"


def native_prefit_binding(plan):
    """Bind native quadrature and Shape projection independently of online thinning."""
    return {
        "version": NATIVE_PREFIT_VERSION,
        "points": len(plan.sites),
        "support_sha256": _digest(
            [plan.sites, plan.state_ids, plan.state_mass, plan.cell_ids, plan.cell_weights]
        ),
    }


class SpatialObservation:
    """One deterministic epoch plan for the reference, members and probe."""

    def __init__(self, dataset, config, geometry, grid_shape, *, periodic=None):
        self.coordinates = spatial_coordinates(dataset, config)
        self.design = (
            periodic
            if periodic is not None
            else SpatialDesign.rectangular(
                self.coordinates,
                dataset.physical_weights,
                geometry.to("cpu"),
                grid_shape=grid_shape,
            )
        )
        self.fraction = config["coherence"]["scalable_anchored_coherence"]["spatial_fraction"]
        self.seed = _coherence_query_seed(config)
        self.binding = {
            "version": "physical_overlap_increment_v1",
            "fraction": self.fraction,
            "seed": self.seed,
            "grid_shape": list(grid_shape),
            "native_points": geometry.point_count,
        }
        if native_prefit(config):
            self.binding["prefit"] = native_prefit_binding(self.design.full())
        if periodic is not None:
            self.binding.update(
                version="periodic_block_increment_v1",
                periods=config["dataset"]["physical_measure"]["periods"],
            )
        self.position_settings = config["coherence"]["scalable_anchored_coherence"].get(
            "increment_position"
        )
        if self.position_settings is not None:
            self.binding["increment_position"] = dict(self.position_settings)
            self.binding["position_version"] = "physical_origin_v1"
        self._key = None

    def support(self, epoch, device):
        key = (1 if self.fraction == 1 else epoch, torch.device(device))
        if key != self._key:
            plan = self.design.plan(self.fraction, key[0], seed=self.seed)
            self.record = {
                "draw_epoch": key[0],
                "state_draws": len(plan.state_ids),
                "unique_sites": len(plan.sites),
                "edges_per_lag": [len(x.origin_indices) for x in plan.edges.stencils],
                "shape_cells": len(plan.cell_ids),
                "sha256": _digest(
                    [
                        plan.sites,
                        plan.state_ids,
                        plan.state_mass,
                        [vars(edge) for edge in plan.edges.stencils],
                        plan.cell_ids,
                        plan.cell_weights,
                    ]
                ),
            }
            self._plan = plan.to(device)
            if self.position_settings is not None:
                self.position = IncrementPosition.build(
                    self.coordinates,
                    self._plan.edges,
                    self.position_settings,
                    sites=plan.sites,
                    full_geometry=self.design.geometry,
                    periods=self.binding.get("periods"),
                )
                self.record["increment_position"] = self.binding["increment_position"]
            self._key = key
        return self._plan

    def select(self, name, epoch, prediction, reference, coordinates, context):
        """Select native IDs only after reconstructing the same state for all observers."""
        plan = self.support(epoch, prediction.device)
        if (
            prediction.size(1) != self.binding["native_points"]
            or reference.shape != prediction.shape
        ):
            raise ValueError("spatial SSS requires complete matched native states")
        indices = None
        if name == "global_distribution":
            mass = plan.state_mass.expand(len(prediction), -1)
            context.update(
                generated_weights=mass,
                reference_weights=mass,
                generated_mask=None,
                reference_mask=None,
            )
            if self.fraction != 1:
                indices = plan.sites[plan.state_ids]
        else:
            if self.fraction != 1:
                indices = plan.sites
            if name == "topology":
                context["_spatial_support"] = plan
            elif name == "multiscale_spectrum":
                _, units, digest = context["_increment_observer"]
                context["_increment_observer"] = (plan.edges, units, digest)
                if self.position_settings is not None:
                    context["_increment_position"] = self.position
        if indices is None:
            return prediction, reference, coordinates
        context["conditional_draws"] = tuple(
            x.index_select(1, indices) for x in context.get("conditional_draws", ())
        )
        return tuple(x.index_select(1, indices) for x in (prediction, reference, coordinates))


def inspect_increment_support(dataset, config):
    """Build the first TRAIN geometry using the training code without fitting or rollout."""
    from ..config.spatial_support import (
        fidelity_point_count,
        prefit_point_count,
        validate_native_capacity,
    )
    from .increment_observer import native_increment_geometry

    config = resolve_spatial_config(config, None)
    settings = config["coherence"].get("scalable_anchored_coherence", {})
    if settings.get("scale_objective") != "increment" or dataset.split_name != "train":
        raise ValueError("support inspection requires an increment TRAIN configuration")
    native = len(dataset[0].values)
    validate_native_capacity(config, native)
    periodic = periodic_design(dataset, config)
    geometry, digest = native_increment_geometry(dataset, config, periodic=periodic)
    grid = config["coherence"]["families"]["topology"]["geometry"]["grid_shape"]
    observer = SpatialObservation(dataset, config, geometry, grid, periodic=periodic)
    observer.support(1, "cpu")
    budget = config["optimization"]["multitask"].get("fidelity_budget", {})
    return {
        "fields": list(dataset.field_names),
        "native_points": native,
        "prefit_points": min(prefit_point_count(config), native),
        "fidelity_selected": min(fidelity_point_count(config), native),
        "fidelity_complement": (budget.get("rotating_complement") or {}).get("points", 0),
        "full_edges_per_lag": [len(edge.origin_indices) for edge in geometry.stencils],
        "support_sha256": digest,
        "policy": observer.binding,
        "epoch_one": observer.record,
        "occupied_regions_per_lag": (
            [int((root > 0).sum()) for _, _, root in observer.position.regions]
            if observer.position_settings
            else None
        ),
    }
