"""Fit an immutable native-grid Scale observer on TRAIN reference states."""

from pathlib import Path

import torch

from ..coherence.increment_scale import fit_increment_scales, rectangular_increment_geometry
from ..data.manifest import dataset_fingerprint
from ..data.training_batches import _sample_ids
from .scalable_fitting import _digest


def native_increment_geometry(dataset, config, *, periodic=None):
    """Rebuild the ordered native operator identically for TRAIN and cached assessments."""
    coordinates = dataset[0].coordinates_raw.double()
    displacements = config["coherence"]["scalable_anchored_coherence"]["increment_displacements"]
    if periodic is None:
        from .spatial_observation import periodic_design

        periodic = periodic_design(dataset, config)
    geometry = (
        periodic.geometry
        if periodic is not None
        else rectangular_increment_geometry(
            coordinates, displacements, origin_masses=dataset.physical_weights.double()
        )
    )
    return geometry, _digest(
        [coordinates, dataset.physical_weights, [vars(s) for s in geometry.stencils]]
    )


def prepare_increment_observer(dataset, config, device, artifact_path, *, periodic=None):
    """Use every tenth TRAIN state, matching the native increment replay."""
    if dataset.split_name != "train" or dataset.selection.split != "train":
        raise ValueError("increment calibration requires TRAIN")
    settings = config["coherence"]["scalable_anchored_coherence"]
    displacements = settings["increment_displacements"]
    family = config["coherence"]["families"]["multiscale_spectrum"]
    tolerance = family.get("calibration", {}).get("field_unit_floor", 1e-4)
    indices = range(0, len(dataset), 10)
    geometry, support = native_increment_geometry(dataset, config, periodic=periodic)
    binding = {
        "version": "native_increment_train_rms_v1",
        "split": "train",
        "sample_ids": list(_sample_ids(dataset, indices)),
        "fields": list(dataset.field_names),
        "normalizer": dataset.normalizer.digest(),
        "dataset": dataset_fingerprint(dataset.path),
        "displacements": displacements,
        "tolerance": tolerance,
        "support": support,
        "valid_origins": [s.origin_indices.numel() for s in geometry.stencils],
    }
    path = Path(artifact_path)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        scales = saved["scales"]
        if saved["binding"] != binding or saved["sha256"] != _digest([binding, scales]):
            raise ValueError("increment calibration identity mismatch")
    else:

        def reference_batches():
            for start in range(0, len(indices), 8):
                yield torch.stack([dataset[i].values for i in indices[start : start + 8]]).double()

        scales = fit_increment_scales(reference_batches(), geometry, tolerance=tolerance)
        if not torch.isfinite(scales).all() or (scales <= tolerance).any():
            raise ValueError("unresolved increment support, declare a resolved common bank")
        saved = {"binding": binding, "scales": scales, "sha256": _digest([binding, scales])}
        temp = path.with_suffix(".tmp")
        torch.save(saved, temp)
        temp.replace(path)
    return (
        geometry.to(device, dtype=torch.float32),
        scales.to(device, torch.float32),
        saved["sha256"],
    )
