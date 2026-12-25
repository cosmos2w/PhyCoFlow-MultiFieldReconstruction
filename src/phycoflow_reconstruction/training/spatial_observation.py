"""Resolve and cache the common SSS support independently of field-risk quadrature."""

from pathlib import Path

import torch
import yaml

from ..coherence.spatial_support import SpatialDesign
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


class SpatialObservation:
    """One deterministic epoch plan for the reference, members and probe."""

    def __init__(self, dataset, config, geometry, grid_shape):
        self.design = SpatialDesign.rectangular(
            dataset[0].coordinates_raw.double(),
            dataset.physical_weights,
            geometry.to("cpu"),
            grid_shape=grid_shape,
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
        if indices is None:
            return prediction, reference, coordinates
        context["conditional_draws"] = tuple(
            x.index_select(1, indices) for x in context.get("conditional_draws", ())
        )
        return tuple(x.index_select(1, indices) for x in (prediction, reference, coordinates))
