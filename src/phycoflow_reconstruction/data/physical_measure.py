"""Case-selected physical measures, carried independently of model inputs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import ExitStack

import numpy as np
import torch

from ..coherence.measures import measure_fingerprint, rectilinear_nodal_weights


def _coordinate_identity(coords):
    """Bind logical axes and ordered original triples, including the storage-only axis."""
    ordered = np.ascontiguousarray(coords, dtype="<f8")
    digest = hashlib.sha256(repr(ordered.shape).encode())
    digest.update(ordered)
    return digest.hexdigest()


def write_structured_geometry(
    path,
    *,
    model_coordinates,
    valid,
    placement,
    units,
    crs,
    xy=None,
    area=None,
    metric="euclidean",
    colocated,
):
    """Create an exclusive sidecar from arrays already aligned in native [H,W] order."""
    import h5py

    from ..coherence.structured_domain import StructuredDomain

    coords = np.asarray(model_coordinates)
    if (
        np.ndim(valid) != 2
        or min(np.shape(valid)) < 2
        or coords.shape != (*np.shape(valid), 3)
        or not np.isfinite(coords).all()
        or not (coords[..., 2] == coords[0, 0, 2]).all()
        or colocated is not True
    ):
        raise ValueError("provide colocated, finite native [H,W,3] planar model coordinates")
    StructuredDomain.build(
        coords[..., :2] if xy is None else xy,
        valid,
        weights=area,
        placement=placement,
        units=units,
        crs=crs,
        metric=metric,
    )
    with h5py.File(path, "x") as handle:
        group = handle.create_group("sss_geometry")
        group.attrs.update(
            model_coordinates_sha256=_coordinate_identity(coords),
            placement=placement,
            units=units,
            crs=crs,
            metric=metric,
            colocated=colocated,
        )
        for name, values in (("valid", valid), ("xy", xy), ("area", area)):
            if values is not None:
                group[name] = values


def _structured_domain(dataset, policy):
    import h5py

    from ..coherence.structured_domain import StructuredDomain
    from .h5_dataset import H5FieldDataset

    if (
        not isinstance(dataset, H5FieldDataset)
        or dataset.reconstruction_unit != "snapshot"
        or dataset.augmentation
        or dataset.include_temporal_derivative
        or not torch.equal(dataset.point_permutation, torch.arange(len(dataset.point_permutation)))
    ):
        raise ValueError(
            "structured_domain requires stored-order HDF5 snapshots without augmentation or derivatives"
        )
    if (
        set(policy) - {"geometry_path"}
        != {"provider", "placement", "units", "metric", "crs", "colocated"}
        or policy["colocated"] is not True
    ):
        raise ValueError(
            "declare placement, units, metric, crs and colocated: true after field colocation"
        )
    with ExitStack() as stack:
        handle = stack.enter_context(h5py.File(dataset.path, "r"))
        geometry = handle
        if "geometry_path" in policy:
            if "sss_geometry" in handle:
                raise ValueError("SOURCE already contains sss_geometry. Remove geometry_path.")
            geometry = stack.enter_context(h5py.File(policy["geometry_path"], "r"))
        group = geometry.get("sss_geometry")
        if group is None or "valid" not in group or set(group) - {"valid", "area", "xy"}:
            raise ValueError(
                "provide static sss_geometry/valid and optional area; changing masks need a fixed common support"
            )
        if tuple(group["valid"].shape) != dataset.grid_shape:
            raise ValueError(
                "static valid mask must align with dataset.grid_shape; changing masks are unsupported"
            )
        coords = handle["coordinates"][:].reshape(*dataset.grid_shape, 3)
        if geometry is not handle:
            if group.attrs.get("model_coordinates_sha256") != _coordinate_identity(coords):
                raise ValueError(
                    "geometry_path must match ordered SOURCE coordinates and logical shape"
                )
            for key in ("placement", "units", "metric", "crs", "colocated"):
                if group.attrs.get(key) != policy[key]:
                    raise ValueError(f"geometry_path metadata disagrees with {key}")
        if dataset.data_spec.coordinate_dim != 2 or not (coords[..., 2] == coords[0, 0, 2]).all():
            raise ValueError(
                "structured_domain requires a planar x,y slice with constant third coordinate"
            )
        if not torch.isfinite(dataset.spatial_coords).all():
            raise ValueError(
                "model storage coordinates must be finite even outside the physical mask"
            )
        physical = group["xy"] if "xy" in group else handle["coordinates"]
        units = str(physical.attrs.get("units", "")).lower()
        if "deg" in units or "rad" in units:
            raise ValueError("angular model coordinates require projected sss_geometry/xy")
        if units in {"m", "km"} and units != policy["units"]:
            raise ValueError("physical coordinate units disagree with the geometry declaration")
        return StructuredDomain.build(
            group["xy"][:] if "xy" in group else coords[..., :2],
            group["valid"][:],
            weights=group["area"][:] if "area" in group else None,
            **{k: policy[k] for k in ("placement", "units", "metric", "crs")},
        )


def configure_physical_measure(dataset, policy):
    if policy is None:
        return dataset
    if isinstance(policy, Mapping) and policy.get("provider") == "structured_domain":
        domain = _structured_domain(dataset, policy)
        dataset.domain = domain
        dataset.valid_sites = domain.sites
        dataset.physical_weights = domain.mass
        metadata = domain.describe()
        metadata.update(
            logical_shape=list(domain.mask.shape),
            field_units=list(dataset.field_units),
            model_coordinates_sha256=hashlib.sha256(
                dataset.raw_spatial_coords.numpy().tobytes()
            ).hexdigest(),
            coordinates_sha256=hashlib.sha256(domain.xy.numpy().tobytes()).hexdigest(),
            mask_sha256=hashlib.sha256(domain.mask.numpy().tobytes()).hexdigest(),
        )
        dataset.physical_measure_receipt = measure_fingerprint(
            domain.mass, mask=domain.mask.flatten(), metadata=metadata
        )
        return dataset
    sample = dataset[0]
    if sample.reconstruction_unit != "snapshot":
        raise ValueError("physical measure requires snapshot data")
    if policy == "native_rectilinear_area":
        if sample.valid_points is not None and not bool(sample.valid_points.all()):
            raise ValueError("masked physical measures require explicit native weights")
        weights = rectilinear_nodal_weights(sample.coordinates_raw.double(), sample.logical_shape)
        metadata = {
            "provider": policy,
            "boundary": "outermost_coordinate_rectangle",
            "coordinate_units": "dataset_raw_units_unspecified",
        }
    elif isinstance(policy, Mapping) and policy.get("provider") == "uniform_periodic_grid":
        from ..coherence.periodic_support import validate_periodic_lattice

        if (
            set(policy) - {"geometry_path"} != {"provider", "periods"}
            or not isinstance(policy["periods"], (list, tuple))
            or any(type(period) not in (int, float) for period in policy["periods"])
        ):
            raise ValueError("uniform_periodic_grid requires explicit raw-coordinate periods")
        lattice = validate_periodic_lattice(
            sample.coordinates_raw,
            periods=policy["periods"],
            grid_shape=sample.logical_shape,
            mask=sample.valid_points,
        )
        cell_mass = lattice.pitch.prod()
        if not bool(torch.isfinite(cell_mass * len(lattice.indices)) and cell_mass > 0):
            raise ValueError("periodic lattice must have positive finite physical cell mass")
        weights = torch.full((len(lattice.indices),), float(cell_mass), dtype=torch.float64)
        metadata = {
            "provider": "uniform_periodic_grid",
            "boundary": "endpoint_free_periodic",
            "coordinate_units": "dataset_raw_units_unspecified",
            "active_coordinate_axes": list(lattice.axes),
            "periods": lattice.periods.tolist(),
        }
        dataset.periodic_lattice = lattice
    elif isinstance(policy, Mapping) and policy.get("provider") == "explicit_weights":
        if (
            set(policy) - {"geometry_path"} != {"provider", "weights", "receipt"}
            or not isinstance(policy["receipt"], Mapping)
            or not policy["receipt"]
        ):
            raise ValueError("explicit_weights requires weights and a nonempty provider receipt")
        weights = torch.as_tensor(policy["weights"], dtype=torch.float64).detach().cpu().clone()
        if (
            weights.shape != (sample.coordinates_raw.shape[0],)
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not bool(weights.sum() > 0)
        ):
            raise ValueError(
                "explicit physical weights must match support and be finite nonnegative with positive mass"
            )
        if sample.valid_points is not None and bool(
            (weights[~sample.valid_points.cpu()] != 0).any()
        ):
            raise ValueError("explicit physical weights must be zero outside the valid domain")
        metadata = {"provider": "explicit_weights", "provider_receipt": dict(policy["receipt"])}
    else:
        raise ValueError("unsupported dataset.physical_measure")
    metadata.update(
        {
            "coordinates_sha256": hashlib.sha256(
                sample.coordinates_raw.double().contiguous().numpy().tobytes()
            ).hexdigest(),
            "logical_shape": list(sample.logical_shape),
        }
    )
    receipt = measure_fingerprint(weights, mask=sample.valid_points, metadata=metadata)
    dataset.physical_weights = weights
    dataset.physical_measure_receipt = receipt
    return dataset


def attach_sample_measure(dataset, sample):
    weights = getattr(dataset, "physical_weights", None)
    if weights is not None:
        sample.metadata.setdefault("auxiliary", {})["physical_weights"] = weights
        sample.metadata["measure_metadata"] = dataset.physical_measure_receipt
        sample.metadata["physical_measure"] = dataset.physical_measure_receipt["metadata"][
            "provider"
        ]
    return sample


def attach_batch_measure(dataset, batch):
    weights = getattr(dataset, "physical_weights", None)
    if weights is not None:
        ids = batch.metadata["query_indices"]
        batch.metadata.setdefault("sample_context", {}).setdefault("auxiliary", {})[
            "physical_weights"
        ] = weights.to(ids.device)[ids]
        batch.metadata["measure_metadata"] = {
            "native_measure_sha256": dataset.physical_measure_receipt["sha256"],
            "query_policy": "native_nodal_mass_self_normalized",
        }
    return batch


def batch_measure_context(batch):
    weights = batch.metadata.get("sample_context", {}).get("auxiliary", {}).get("physical_weights")
    if weights is None:
        return {}
    return {
        "generated_weights": weights,
        "reference_weights": weights,
        "generated_mask": batch.query_valid_mask,
        "reference_mask": batch.query_valid_mask,
        "measure_metadata": batch.metadata.get("measure_metadata", {}),
    }
