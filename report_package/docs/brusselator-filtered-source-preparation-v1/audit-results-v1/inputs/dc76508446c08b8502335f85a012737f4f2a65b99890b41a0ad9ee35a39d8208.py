"""Case-specific restrictions of A/C and explicitly named single-field B_SF."""

import torch

from cases.brusselator.physics import BrusselatorPhysics
from cases.kolmogorov.fast_topology import FastTopologyFamily, fast_betti_curves
from cases.kolmogorov.scale_metrics import periodic_resample
from cases.kolmogorov.spectral_mechanism import spectral_loss
from cases.ks.physics import KSSpaceTimePhysics
from cases.ks.single_field_spectrum import single_field_components
from phycoflow_reconstruction.coherence.families.global_distribution.family import (
    GlobalDistributionFamily,
)


def spatial_resample(fields, n):
    size = fields.shape[-1]
    if n < 4 or n % 2 or size % 2:
        raise ValueError("spatial resampling requires even grids of at least four")
    cutoff = min(size, n) // 2
    spectrum = torch.fft.fftshift(torch.fft.fft(fields, dim=-1, norm="forward"), dim=-1)
    output = spectrum.new_zeros(*fields.shape[:-1], n)
    output[..., n // 2 - cutoff + 1 : n // 2 + cutoff] = spectrum[
        ..., size // 2 - cutoff + 1 : size // 2 + cutoff
    ]
    return torch.fft.ifft(torch.fft.ifftshift(output, dim=-1), dim=-1, norm="forward").real


def ks_topology_loss(prediction, reference, *, slices):
    if (
        prediction.shape != reference.shape
        or prediction.ndim != 3
        or slices < 1
        or slices > prediction.shape[1]
    ):
        raise ValueError("KS topology needs matched trajectories and valid slice count")
    indices = (
        torch.linspace(0, prediction.shape[1] - 1, slices, device=prediction.device).round().long()
    )
    quantiles = prediction.new_tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    costs = []
    for a, b in zip(
        prediction[:, indices].flatten(0, 1), reference.detach()[:, indices].flatten(0, 1)
    ):
        for sign in (1.0, -1.0):
            levels = torch.unique(torch.quantile(sign * b, quantiles), sorted=True)
            left = fast_betti_curves(sign * a[None], levels, (0,), sharpness=12.0, periodic=True)[0]
            right = fast_betti_curves(sign * b[None], levels, (0,), sharpness=12.0, periodic=True)[
                0
            ]
            costs.append((left - right).square().mean())
    return torch.stack(costs).mean()


class CanonicalAuxiliary:
    def __init__(self, data, settings):
        self.data, self.settings = data, dict(settings)
        self.training_ids = {
            data.readers["train"].trajectory_ids[row] for row in data.splits["train"]
        }
        self.A = GlobalDistributionFamily(
            {
                "target_use": "paired_supervised",
                "units": "model_units",
                "components": {
                    "self": {"enabled": True},
                    "mutual": {
                        "enabled": data.case == "brusselator",
                        "directions": 16,
                        "seed": 1234,
                    },
                    "cross": {
                        "enabled": data.case == "brusselator",
                        "directions": 32,
                        "seed": 1234,
                    },
                },
            },
            data.spec,
            data.normalizer,
        ).to(data.device)
        self.physics = (
            KSSpaceTimePhysics(
                {"domain_length": data.metadata["domain_length"]}, data.spec, data.normalizer
            )
            if data.case == "ks"
            else BrusselatorPhysics(
                {
                    "domain_length": data.metadata["domain_length"],
                    "temporal_derivative_source": "paired_finite_difference",
                    "weights": {"pde_u": 1.0, "pde_v": 1.0, "positivity": 0.0},
                },
                data.spec,
                data.normalizer,
            )
        )
        if data.case == "brusselator":
            n, length = settings["brusselator_grid"], data.metadata["domain_length"]
            self.C = FastTopologyFamily(
                {
                    "target_use": "paired_supervised",
                    "units": "model_units",
                    "geometry": {
                        "grid_shape": [n, n],
                        "periodic": True,
                        "periods": [length, length],
                    },
                    "filtration": {
                        "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9],
                        "dimensions": [0, 1],
                        "directions": ["superlevel", "sublevel"],
                        "sharpness": 12.0,
                        "smoothing_sigma": 0.8,
                    },
                    "components": {
                        "self": {"enabled": True},
                        "mutual": {"enabled": True, "lines": 3},
                    },
                },
                data.spec,
                data.normalizer,
            ).to(data.device)
            axis = torch.arange(n, device=data.device, dtype=torch.float32) * length / n
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            self.xy = torch.stack((xx, yy), -1).reshape(1, -1, 2)
        self.last_diagnostics = {}

    def terms(self, prediction, batch, names, *, split):
        if split != "train" or any(
            s.rsplit(":", 1)[0] not in self.training_ids for s in batch.sample_ids
        ):
            raise ValueError("post-training objectives require verified training trajectories")
        allowed = (
            {"A", "B_SF", "B_SF_lag", "B_SF_band", "C", "PDE"}
            if self.data.case == "ks"
            else {"A", "B", "C", "PDE"}
        )
        if any(name not in allowed for name in names):
            raise ValueError("requested coherence is not applicable to this case")
        result = {}
        self.last_diagnostics = {}
        if "PDE" in names:
            result["PDE"] = self.physics.loss(prediction, batch).total
        if all(name == "PDE" for name in names):
            return result
        a, b = [
            f.transpose(1, 2).reshape(
                f.shape[0], len(self.data.spec.field_names), *self.data.logical_shape
            )
            for f in (prediction, batch.target_fields.detach())
        ]
        if self.data.case == "ks":
            a, b = a[:, 0], b[:, 0]
            small_a, small_b = [
                spatial_resample(f, self.settings["ks_spatial_grid"]) for f in (a, b)
            ]
            if "A" in names:
                result["A"] = self.A(
                    small_a.flatten(1)[..., None], small_b.flatten(1)[..., None]
                ).scalar_loss
            spectral = [name for name in names if name.startswith("B_SF")]
            if spectral:
                parts = single_field_components(
                    a,
                    b,
                    times=self.data.times.to(a),
                    domain_length=self.data.metadata["domain_length"],
                    lag_steps=self.settings["ks_lag_steps"],
                    band_edges=self.settings["ks_band_edges"],
                    floor=self.settings["ks_floor"],
                    support_fraction=self.settings["ks_support_fraction"],
                )
                for name in spectral:
                    result[name] = parts[
                        {"B_SF": "total", "B_SF_lag": "lag", "B_SF_band": "band"}[name]
                    ]
                self.last_diagnostics["B_SF"] = parts["diagnostics"]
            if "C" in names:
                result["C"] = ks_topology_loss(
                    small_a, small_b, slices=self.settings["ks_topology_slices"]
                )
                self.last_diagnostics["C"] = {
                    "variant": "self_spatial_slice_H0",
                    "periodic_space": True,
                    "periodic_time": False,
                    "slice_count": self.settings["ks_topology_slices"],
                    "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9],
                    "sharpness": 12.0,
                }
        else:
            small_a, small_b = [
                periodic_resample(f, self.settings["brusselator_grid"]).flatten(2).transpose(1, 2)
                for f in (a, b)
            ]
            if "A" in names:
                result["A"] = self.A(small_a, small_b).scalar_loss
            if "B" in names:
                power = (
                    torch.fft.fft2(b, norm="forward").flatten(2)[:, :, 1:].abs().square().mean(0)
                )
                active = (
                    power
                    > torch.maximum(power.amax(-1, keepdim=True) * 1e-8, power.new_tensor(1e-12))
                ).all(0)
                if not bool(active.any()):
                    raise ValueError("Brusselator B has no shared reference spectral support")
                result["B"] = spectral_loss(
                    a, b, coherence="complex", support="full", power=False, bands=True
                )
                self.last_diagnostics["B"] = {
                    "variant": "same_mode_complex_plus_cross_band_energy",
                    "component_weights": [0.5, 0.5],
                    "log_power_matching": False,
                    "active_same_modes": int(active.sum()),
                    "mode_radius_band_edges": [0, 4, 12, "resolved_max"],
                    "floor": 1e-12,
                    "support_fraction": 1e-8,
                    "ensemble_size": a.shape[0],
                }
            if "C" in names:
                result["C"] = self.C(
                    small_a, small_b, coordinates=self.xy.expand(a.shape[0], -1, -1)
                ).scalar_loss
        if not all(torch.isfinite(v) for v in result.values()):
            raise FloatingPointError("nonfinite canonical auxiliary objective")
        return result
