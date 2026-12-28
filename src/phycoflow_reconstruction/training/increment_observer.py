"""Fit an immutable native-grid Scale observer on TRAIN reference states."""

from pathlib import Path

import torch

from ..coherence.increment_position import IncrementPosition
from ..coherence.increment_scale import (
    IncrementGeometry,
    IncrementStencil,
    fit_increment_scales,
    rectangular_increment_geometry,
)
from ..data.manifest import dataset_fingerprint
from ..data.training_batches import _sample_ids
from .scalable_fitting import _digest


def validate_increment_identity(manifest, frozen, checkpoint=None):
    """The artifact self-hash cannot establish which TRAIN calibration a run used."""
    digest = frozen["sha256"]
    # Only v1 artifacts written before manifest binding can lack this entry.
    legacy = (
        "increment_sha256" not in manifest
        and "manifest_bound" not in frozen
        and frozen["binding"]["version"] == "native_increment_train_rms_v1"
    )
    if not legacy and manifest.get("increment_sha256") != digest:
        raise ValueError("frozen increment calibration differs from run manifest")
    if (
        checkpoint is not None
        and checkpoint.get("scalable_runtime", {}).get("increment_sha256") != digest
    ):
        raise ValueError("frozen increment calibration differs from checkpoint")


def _domain_operator(dataset, settings, frozen):
    """Cache only a validated, versioned physical operator. Never cache field data."""
    identity = _digest(
        [
            dataset.physical_measure_receipt["sha256"],
            settings["increment_displacements"],
            settings.get("increment_position"),
        ]
    )
    if frozen is not None:
        saved = frozen.get("operator")
        if (
            not saved
            or saved["identity"] != identity
            or _digest(saved) != frozen["binding"]["support"]
        ):
            raise ValueError("frozen physical operator identity mismatch")
        geometry = IncrementGeometry(
            len(dataset.domain.xy), tuple(IncrementStencil(**row) for row in saved["stencils"])
        )
        return geometry, saved

    cached = getattr(dataset, "_domain_operator", None)
    if cached is not None and cached[1]["identity"] == identity:
        return cached
    geometry = dataset.domain.increments(settings["increment_displacements"])
    saved = {"identity": identity, "stencils": [vars(edge) for edge in geometry.stencils]}
    if "increment_position" in settings:
        position = IncrementPosition.build(
            dataset.domain.xy, geometry, settings["increment_position"]
        )
        saved["regions"] = position.regions
    dataset._domain_operator = (geometry, saved)
    return geometry, saved


def native_increment_geometry(dataset, config, *, periodic=None, frozen=None):
    """Rebuild the ordered native operator identically for TRAIN and cached assessments."""
    settings = config["coherence"]["scalable_anchored_coherence"]
    displacements = settings["increment_displacements"]
    if hasattr(dataset, "domain"):
        geometry, operator = _domain_operator(dataset, settings, frozen)
        return geometry, _digest(operator)
    coordinates = dataset[0].coordinates_raw.double()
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


def prepare_increment_observer(
    dataset, config, device, artifact_path, *, periodic=None, manifest=None, checkpoint=None
):
    """Use every tenth TRAIN state, matching the native increment replay."""
    if dataset.split_name != "train" or dataset.selection.split != "train":
        raise ValueError("increment calibration requires TRAIN")
    settings = config["coherence"]["scalable_anchored_coherence"]
    displacements = settings["increment_displacements"]
    family = config["coherence"]["families"]["multiscale_spectrum"]
    tolerance = family.get("calibration", {}).get("field_unit_floor", 1e-4)
    indices = range(0, len(dataset), 10)
    path = Path(artifact_path)
    saved = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    geometry, support = native_increment_geometry(dataset, config, periodic=periodic, frozen=saved)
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
    if saved is not None:
        if manifest is not None:
            validate_increment_identity(manifest, saved, checkpoint)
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
        saved = {
            "manifest_bound": True,
            "binding": binding,
            "scales": scales,
            "sha256": _digest([binding, scales]),
        }
        if hasattr(dataset, "domain"):
            saved["operator"] = dataset._domain_operator[1]
        temp = path.with_suffix(".tmp")
        torch.save(saved, temp)
        temp.replace(path)
    return (
        # SpatialObservation transfers the compact plan once. Keep its master in FP64.
        geometry if hasattr(dataset, "domain") else geometry.to(device, dtype=torch.float32),
        scales.to(device, torch.float32),
        saved["sha256"],
    )
