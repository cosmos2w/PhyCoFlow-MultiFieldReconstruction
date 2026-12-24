"""Fresh Re=40 data with an explicit donor-bound, evaluation-only contract."""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from stress_data import StressData


class ConfirmationData(StressData):
    """Preserve established observation batches; do not silently repurpose development data."""

    def __init__(self, path, reference, **options):
        reference = Path(reference).resolve()
        with h5py.File(path, "r") as h, h5py.File(reference, "r") as donor:
            meta = json.loads(h["metadata/json"][()])
            if (
                not h.attrs.get("complete", False)
                or meta.get("role") != "confirmation_only"
                or meta.get("Re") != 40
                or meta.get("temporal_derivative_source") != "DNS_instantaneous_vorticity_RHS"
            ):
                raise ValueError("completed Re=40 confirmation-only DNS required")
            if (
                not donor.attrs.get("complete", False)
                or json.loads(donor["metadata/json"][()]).get("statistics_split") != "train"
                or Path(meta["statistics_source"]).resolve() != reference
            ):
                raise ValueError("confirmation normalization donor identity differs")
            for key in ("statistics/train_mean", "statistics/train_std", "coordinates"):
                if not np.array_equal(h[key][:], donor[key][:]):
                    raise ValueError("confirmation normalization/grid must match the source")
            n = int(meta["n"])
            count, frames = len(h["seed"]), len(h["time"])
            if (
                json.loads(h.attrs["grid_shape"]) != [n, n]
                or h.attrs["grid_shape"] != donor.attrs["grid_shape"]
                or h["fields"].shape != (count, frames, n * n, 1, 1, 3)
                or h["velocity_time_derivative"].shape != (count, frames, n * n, 2)
            ):
                raise ValueError("confirmation grid and stored array shape disagree")
            seeds = list(map(int, h["seed"][:]))
            if seeds != meta["seeds"] or len(set(seeds)) != count:
                raise ValueError("confirmation stored seed identity differs")
            if set(seeds) & set(map(int, donor["seed"][:])):
                raise ValueError("confirmation seeds overlap the development corpus")
            if (
                h["splits/train"].size
                or h["splits/validation"].size
                or not np.array_equal(h["splits/test"][:], np.arange(count))
            ):
                raise ValueError("confirmation data require exhaustive test-only splits")
        super().__init__(path, **options)
        if not torch.isfinite(self.velocity_derivatives).all():
            raise ValueError("confirmation DNS derivatives must be finite")

    def training_batch(self, batch_size, *, seed):
        raise ValueError("held-out confirmation cannot supply training batches")
