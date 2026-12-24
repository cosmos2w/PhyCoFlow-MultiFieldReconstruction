"""Fixed-geometry, anti-aliased coherence objectives for the scale-up study."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch
from fast_topology import FastTopologyFamily
from fourier_coherence import fourier_components
from physical_metrics import derivative
from physics import KolmogorovPhysics
from scale_metrics import periodic_resample

from phycoflow_reconstruction.coherence.families.cross_spectrum.family import CrossSpectrumFamily
from phycoflow_reconstruction.coherence.families.global_distribution.family import (
    GlobalDistributionFamily,
)
from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


def arm_terms(arm):
    if arm == "Data":
        return ()
    if arm == "ABC_omega":
        return ("A_omega", "B", "C")
    if arm == "ABC_fourier":
        return ("A", "B_fourier", "C")
    if arm in ("PDE", "A_self", "B_energy", "C_self", "A_omega", "B_fourier"):
        return (arm,)
    if arm not in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
        raise ValueError(f"undeclared arm {arm}")
    return tuple(arm)


class ScaleAuxiliary:
    def __init__(self, cfg, data, directory, *, vorticity_scale):
        self.data, self.grid = data, cfg["coherence_grid"]
        if vorticity_scale <= 0:
            raise ValueError("positive training-only vorticity scale required")
        self.vorticity_scale = vorticity_scale
        self.physics = KolmogorovPhysics(
            {"temporal_derivative_source": "DNS_instantaneous_vorticity_RHS"},
            data.spec,
            data.normalizer,
        )
        configs = copy.deepcopy(cfg["coherence"])
        configs["A_self"] = copy.deepcopy(configs["A"])
        for name in ("mutual", "cross"):
            configs["A_self"]["components"][name]["enabled"] = False
        configs["B_energy"] = copy.deepcopy(configs["B"])
        configs["B_energy"]["components"]["band_energy"] = {"enabled": True, "weight": 1.0}
        configs["C_self"] = copy.deepcopy(configs["C"])
        configs["C_self"]["components"]["mutual"]["enabled"] = False
        classes = {"A": GlobalDistributionFamily, "B": CrossSpectrumFamily, "C": FastTopologyFamily}
        self.families = {
            k: classes[k[0]](c, data.spec, data.normalizer).to(data.device)
            for k, c in configs.items()
        }
        axis = torch.arange(self.grid, device=data.device, dtype=torch.float32) * (
            2 * torch.pi / self.grid
        )
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.xy = torch.stack((xx, yy), -1).reshape(-1, 2)
        self.torus = torch.stack(
            (self.xy[:, 0].sin(), self.xy[:, 0].cos(), self.xy[:, 1].sin(), self.xy[:, 1].cos()), -1
        )
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(
            json.dumps({"grid": self.grid, "B": configs["B"]}, sort_keys=True).encode()
        ).hexdigest()
        path = directory / "graph_basis.pt"
        attributes = (
            "eigenvalues",
            "eigenvectors",
            "band_ids",
            "geometry_sha256",
            "resolved_sigma",
            "zero_mode_eigenvalue",
            "first_retained_eigengap",
        )
        family = self.families["B"]
        if path.exists():
            state = torch.load(path, map_location=data.device, weights_only=True)
            if state["identity"] != identity:
                raise ValueError("persisted coherence geometry configuration changed")
        else:
            family._basis(self.torus[None], torch.float32)
            state = {"identity": identity, **{k: getattr(family, k) for k in attributes}}
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(path)
        for name in ("B", "B_energy"):
            for attr in attributes:
                setattr(self.families[name], attr, state[attr])
        omega_config = {
            "fields": ["omega"],
            "target_use": "paired_supervised",
            "components": {
                "self": {"enabled": True},
                "mutual": {"enabled": False},
                "cross": {"enabled": False},
            },
        }
        self.omega_family = GlobalDistributionFamily(
            omega_config,
            DataSpec(("omega",), ("1",), 2, (data.n, data.n)),
            FieldNormalizer.identity(1),
        ).to(data.device)

    def grid_fields(self, values):
        return values.transpose(1, 2).reshape(-1, 3, self.data.n, self.data.n)

    def omega(self, values):
        physical = self.grid_fields(self.data.normalizer.decode(values))
        omega = derivative(physical[:, 1], -1) - derivative(physical[:, 0], -2)
        return omega.flatten(1)[..., None] / self.vorticity_scale

    def terms(self, prediction, batch, names):
        result = {}
        if "PDE" in names:
            result["PDE"] = self.physics.loss(prediction, batch).total
        if any(name != "PDE" for name in names):
            pred = (
                periodic_resample(self.grid_fields(prediction), self.grid)
                .flatten(2)
                .transpose(1, 2)
            )
            ref = (
                periodic_resample(self.grid_fields(batch.target_fields), self.grid)
                .flatten(2)
                .transpose(1, 2)
            )
            for name in names:
                if name == "PDE":
                    continue
                if name == "B_fourier":
                    parts = fourier_components(
                        self.grid_fields(prediction), self.grid_fields(batch.target_fields)
                    )
                    result[name] = (parts["power"] + parts["phase"]) / 2
                    continue
                key = "A" if name == "A_omega" else name
                coords = self.torus if key.startswith("B") else self.xy
                result[name] = self.families[key](
                    pred, ref, coordinates=coords[None].expand(pred.shape[0], -1, -1)
                ).scalar_loss
                if name == "A_omega":
                    result[name] = (
                        result[name]
                        + self.omega_family(
                            self.omega(prediction), self.omega(batch.target_fields)
                        ).scalar_loss
                    ) / 2
        return result
