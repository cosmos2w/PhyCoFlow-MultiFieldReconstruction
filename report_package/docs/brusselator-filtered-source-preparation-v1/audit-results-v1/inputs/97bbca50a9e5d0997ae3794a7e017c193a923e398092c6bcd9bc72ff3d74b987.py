"""Matched spectral ablations using the immutable-source endpoint trainer."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

from canonical_benchmark import file_sha256
from scale_posttrain import ScalePostExperiment
from spectral_mechanism import spectral_loss


def mechanism_matrix():
    matrix = {}
    for support, coherence, power, bands in product(
        ("restricted", "full"), ("magnitude", "complex"), (False, True), (False, True)
    ):
        matrix[f"{support}_{coherence}_p{int(power)}_b{int(bands)}"] = {
            "support": support,
            "coherence": coherence,
            "power": power,
            "bands": bands,
        }
    matrix["power_only"] = {"support": "full", "coherence": "none", "power": True, "bands": False}
    return matrix


class SpectralAuxiliary:
    def __init__(self, grid_size, factors):
        self.grid_size, self.factors = grid_size, dict(factors)

    def terms(self, prediction, batch, names):
        if tuple(names) != ("B_fourier",):
            raise ValueError("mechanism adapter only replaces B_fourier")
        n = self.grid_size
        a = prediction.transpose(1, 2).reshape(-1, 3, n, n)
        b = batch.target_fields.transpose(1, 2).reshape(-1, 3, n, n)
        return {"B_fourier": spectral_loss(a, b, **self.factors)}


class MechanismExperiment(ScalePostExperiment):
    def __init__(self, experiment, settings, factors, family_scale, *, profile):
        if not math.isfinite(family_scale) or family_scale <= 0:
            raise ValueError("positive finite frozen family scale required")
        settings = {
            **settings,
            "fourier_extension": True,
            "mechanism_factors": dict(factors),
            "fixed_family_scale": family_scale,
            "implementation_hashes": {
                name: file_sha256(Path(__file__).with_name(name))
                for name in ("scale_mechanism.py", "spectral_mechanism.py", "scale_posttrain.py")
            },
        }
        super().__init__(experiment, settings, profile=profile)

    def calibration(self):
        return {"B_fourier": self.settings["fixed_family_scale"]}

    def aux(self):
        if self.auxiliary is None:
            self.auxiliary = SpectralAuxiliary(self.data.n, self.settings["mechanism_factors"])
        return self.auxiliary
