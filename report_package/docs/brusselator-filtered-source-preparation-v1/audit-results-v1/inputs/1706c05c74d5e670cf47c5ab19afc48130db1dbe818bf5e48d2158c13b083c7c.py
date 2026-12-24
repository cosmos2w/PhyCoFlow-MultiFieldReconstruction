"""Separate family/PDE study using the historical immutable-source endpoint trainer."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from canonical_benchmark import file_sha256, write_json
from physics import KolmogorovPhysics
from scale_auxiliary import ScaleAuxiliary
from scale_mechanism import mechanism_matrix
from scale_posttrain import ScalePostExperiment
from spectral_mechanism import spectral_loss
from static_physics import KolmogorovStaticPhysics

from phycoflow_reconstruction.training.coherence_calibration import (
    gradient_diagnostics,
    gradient_norm,
    loss_gradients,
)


class FamilyAuxiliary:
    def __init__(
        self,
        cfg,
        data,
        directory,
        *,
        regime,
        beta=1.0,
        factors=None,
        vorticity_scale=1.0,
        component_weights=None,
    ):
        if regime not in {"coherence", "static", "assisted"} or beta not in {0.1, 1.0, 10.0}:
            raise ValueError("undeclared PDE regime or component balance")
        self.regime = regime
        self.cfg, self.data, self.directory = cfg, data, directory
        self.factors, self.vorticity_scale = factors, vorticity_scale
        self.legacy = None
        if regime == "coherence":
            if factors not in mechanism_matrix().values() or beta != 1:
                raise ValueError(
                    "coherence requires declared B factors and no PDE component balance"
                )
        elif regime == "static":
            self.physics = KolmogorovStaticPhysics(
                {"weights": {"pressure_poisson": beta}}, data.spec, data.normalizer
            )
        else:
            self.physics = KolmogorovPhysics(
                {
                    "temporal_derivative_source": "DNS_instantaneous_vorticity_RHS",
                    "weights": {"momentum_u": beta, "momentum_v": beta},
                },
                data.spec,
                data.normalizer,
            )
        if component_weights is not None:
            if regime == "coherence" or beta != 1:
                raise ValueError("frozen PDE component weights require a PDE regime and beta=1")
            if set(component_weights) != set(self.physics.weights) or any(
                not math.isfinite(v) or v <= 0 for v in component_weights.values()
            ):
                raise ValueError("positive finite weights for every PDE component required")
            self.physics.weights = dict(component_weights)

    def terms(self, prediction, batch, names):
        if self.regime == "coherence":
            if not names or set(names) - {"A", "B", "C"} or len(set(names)) != len(names):
                raise ValueError("coherence regime requires distinct A/B/C families")
            legacy_names = tuple(k for k in names if k != "B")
            result = {}
            if legacy_names:
                if self.legacy is None:
                    self.legacy = ScaleAuxiliary(
                        self.cfg, self.data, self.directory, vorticity_scale=self.vorticity_scale
                    )
                result.update(self.legacy.terms(prediction, batch, legacy_names))
            if "B" in names:
                n = self.data.n
                result["B"] = spectral_loss(
                    prediction.transpose(1, 2).reshape(-1, 3, n, n),
                    batch.target_fields.transpose(1, 2).reshape(-1, 3, n, n),
                    **self.factors,
                )
            return {k: result[k] for k in names}
        if tuple(names) != ("PDE",):
            raise ValueError("PDE regime cannot evaluate coherence families")
        return {"PDE": self.physics.loss(prediction, batch).total}


class FamilyExperiment(ScalePostExperiment):
    def __init__(
        self,
        experiment,
        settings,
        *,
        regime,
        beta=1.0,
        factors=None,
        component_weights=None,
        profile,
    ):
        if regime not in {"coherence", "static", "assisted"} or beta not in {0.1, 1, 10}:
            raise ValueError("undeclared family regime or balance")
        if regime == "coherence" and (factors not in mechanism_matrix().values() or beta != 1):
            raise ValueError("coherence requires an explicit declared spectral definition")
        if regime != "coherence" and factors is not None:
            raise ValueError("PDE regime does not accept spectral factors")
        if component_weights is not None and (regime == "coherence" or beta != 1):
            raise ValueError("frozen PDE component weights require a PDE regime and beta=1")
        if settings["calibration_batches"] < 1:
            raise ValueError("at least one calibration batch required")
        self.regime = regime
        settings = {
            **settings,
            "family_regime": regime,
            "pde_beta": beta,
            "pde_component_weights": copy.deepcopy(component_weights),
            "spectral_factors": copy.deepcopy(factors),
            "implementation_hashes": {
                name: file_sha256(Path(__file__).with_name(name))
                for name in (
                    "scale_family.py",
                    "scale_posttrain.py",
                    "scale_auxiliary.py",
                    "scale_mechanism.py",
                    "spectral_mechanism.py",
                    "static_physics.py",
                    "physics.py",
                )
            },
        }
        super().__init__(experiment, settings, profile=profile)

    def aux(self):
        if self.auxiliary is None:
            cfg = copy.deepcopy(self.cfg)
            cfg["coherence_grid"] = self.settings["coherence_grid"]
            cfg["coherence"]["C"]["geometry"]["grid_shape"] = [cfg["coherence_grid"]] * 2
            cfg["coherence"]["B"]["graph"]["num_modes"] = min(
                cfg["coherence"]["B"]["graph"]["num_modes"], cfg["coherence_grid"] ** 2 - 2
            )
            self.auxiliary = FamilyAuxiliary(
                cfg,
                self.data,
                self.output,
                regime=self.regime,
                beta=self.settings["pde_beta"],
                factors=self.settings["spectral_factors"],
                vorticity_scale=self.settings["vorticity_scale"],
                component_weights=self.settings["pde_component_weights"],
            )
        return self.auxiliary

    def calibration(self):
        path = self.output / "calibration.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["post_hash"] != self.post_hash:
                raise ValueError("calibration protocol changed")
            return result["scales"]
        names = ("A", "B", "C") if self.regime == "coherence" else ("PDE",)
        model = self.model()
        parameters = tuple(model.parameters())
        records, trajectories, diagnostics = [], set(), []
        component_diagnostics = []
        for i in range(self.settings["calibration_batches"]):
            seed = 700000 + i
            torch.manual_seed(seed)
            batch = self.data.training_batch(self.cfg["batch_size"], seed=seed)
            ids = set(batch.metadata["trajectory_ids"])
            if not ids.issubset(self.data.splits["train"]):
                raise ValueError("calibration received non-training trajectories")
            trajectories.update(ids)
            prediction = self.experiment.reconstruct(model, batch, seed=800000 + i)
            retention = (prediction - batch.target_fields).square().mean()
            retention = retention + self.cfg["native_retention"] * model.training_loss(batch).total
            data_gradients = loss_gradients(retention, parameters, retain_graph=True)
            norms = {"Data": gradient_norm(data_gradients)}
            family_gradients = {}
            for name in names:
                loss = self.aux().terms(prediction, batch, (name,))[name]
                family_gradients[name] = loss_gradients(loss, parameters, retain_graph=True)
                norms[name] = gradient_norm(family_gradients[name])
            if any(not math.isfinite(v) or v <= 1e-12 for v in norms.values()):
                raise FloatingPointError(f"invalid family calibration gradients: {norms}")
            records.append(norms)
            diagnostics.append(
                gradient_diagnostics(data_gradients, family_gradients, epsilon=1e-12)
            )
            if self.regime != "coherence":
                provider = self.aux().physics
                components = {}
                for name, residual in provider.residuals(prediction, batch).items():
                    loss = residual.square().mean()
                    norm = gradient_norm(loss_gradients(loss, parameters, retain_graph=True))
                    if not math.isfinite(norm) or not bool(torch.isfinite(loss)):
                        raise FloatingPointError(f"nonfinite PDE component: {name}")
                    components[name] = {
                        "loss": float(loss.detach()),
                        "gradient_norm": norm,
                        "weight": provider.weights[name],
                        "weighted_gradient_norm": norm * provider.weights[name],
                    }
                component_diagnostics.append(components)
            print(
                json.dumps({"calibration_batch": i, "regime": self.regime, "norms": norms}),
                flush=True,
            )
        medians = {k: float(np.median([r[k] for r in records])) for k in records[0]}
        scales = {k: min(1e6, max(1e-6, medians["Data"] / medians[k])) for k in names}
        if file_sha256(self.source) != self.source_hash:
            raise RuntimeError("source changed during calibration")
        write_json(
            path,
            {
                "post_hash": self.post_hash,
                "source_hash": self.source_hash,
                "records": records,
                "gradient_diagnostics": diagnostics,
                "pde_component_diagnostics": component_diagnostics,
                "median_norms": medians,
                "scales": scales,
                "training_trajectory_ids": sorted(trajectories),
                "policy": "training-only fixed parameter-gradient norm calibration",
            },
        )
        return scales

    def train_child(self, arm, weight, *, max_updates=None):
        allowed = (
            {"A", "B", "C", "AB", "AC", "BC", "ABC"} if self.regime == "coherence" else {"PDE"}
        )
        if arm not in allowed | {"Data"}:
            raise ValueError("arm does not belong to the declared information regime")
        return super().train_child(arm, weight, max_updates=max_updates)
