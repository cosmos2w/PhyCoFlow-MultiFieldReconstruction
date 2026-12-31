#!/usr/bin/env python
"""Write canonical planar HDF5 snapshots from compact static wet-point storage."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from phycoflow_reconstruction.data.splits import resolve_split


def expand_masked_grid(
    source: Path,
    destination: Path,
    grid_coordinates: np.ndarray,
    *,
    indices_key: str = "native_grid_indices",
    physical_xy: np.ndarray | None = None,
    area: np.ndarray | None = None,
) -> None:
    """Stream a new dense file and compute TRAIN moments using only declared wet sites."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    coords = np.asarray(grid_coordinates)
    if coords.ndim != 3 or min(coords.shape[:2]) < 2 or coords.shape[-1] not in (2, 3):
        raise ValueError("grid coordinates must have shape [H,W,2] or [H,W,3]")
    if coords.shape[-1] == 2:
        coords = np.pad(coords, ((0, 0), (0, 0), (0, 1)))
    if not np.isfinite(coords).all() or not (coords[..., 2] == coords[0, 0, 2]).all():
        raise ValueError("provide finite planar coordinates for the complete native grid")
    height, width = coords.shape[:2]
    with h5py.File(source, "r") as compact:
        fields = compact["fields"]
        if (
            fields.ndim != 6
            or min(fields.shape) < 1
            or fields.shape[3:5] != (1, 1)
            or not np.issubdtype(fields.dtype, np.floating)
        ):
            raise ValueError("compact fields must use floating-point [B,T,P,1,1,C] storage")
        batch_count, time_count, points, _, _, channels = fields.shape
        pairs = compact[indices_key][:]
        if pairs.shape != (points, 2) or not np.issubdtype(pairs.dtype, np.integer):
            raise ValueError("native grid indices must be integer [P,2] row/column pairs")
        if (pairs < 0).any() or (pairs[:, 0] >= height).any() or (pairs[:, 1] >= width).any():
            raise ValueError("native grid index outside the supplied grid")
        rows, cols = pairs.astype(np.int64, copy=False).T
        if np.unique(rows * width + cols).size != points:
            raise ValueError("native grid indices must identify distinct sites")
        stored = compact["coordinates"][:]
        dims = stored.shape[-1] if stored.ndim >= 2 else 0
        if (
            dims not in (2, 3)
            or stored.size != points * dims
            or not np.array_equal(
                stored.reshape(points, dims).astype(np.float32),
                coords[rows, cols, :dims].astype(np.float32),
            )
        ):
            raise ValueError("compact coordinates disagree with native coordinates in index order")
        valid = np.zeros((height, width), dtype=bool)
        valid[rows, cols] = True
        if "bbox_static_mask" in compact and not np.array_equal(
            compact["bbox_static_mask"][:], valid
        ):
            raise ValueError("bbox_static_mask disagrees with native grid indices")
        if physical_xy is not None and (
            physical_xy.shape != (height, width, 2) or not np.isfinite(physical_xy).all()
        ):
            raise ValueError("projected coordinates must be finite and use [H,W,2] layout")
        if area is not None and (
            area.shape != valid.shape
            or not np.isfinite(area[valid]).all()
            or (area[valid] <= 0).any()
        ):
            raise ValueError(
                "cell area must use [H,W] layout with positive, finite wet-site values"
            )
        train = resolve_split(compact, "train")
        if not train.trajectory_indices or not train.frame_indices:
            raise ValueError("cannot fit statistics on an empty TRAIN split")
        # A sibling temporary file keeps a partly written output out of the case catalog.
        with tempfile.TemporaryDirectory(prefix=".expand-grid-", dir=destination.parent) as scratch:
            staged = Path(scratch) / "native.h5"
            with h5py.File(staged, "w") as output:
                output.attrs.update(compact.attrs)
                output.attrs["grid_shape"] = json.dumps([height, width])
                for name in ("time", "conditions", "trajectory_id", "splits"):
                    if name in compact:
                        compact.copy(name, output)
                coordinates = output.create_dataset("coordinates", data=coords[:, :, None])
                coordinates.attrs.update(compact["coordinates"].attrs)
                native = output.create_dataset(
                    "fields",
                    (batch_count, time_count, height, width, 1, channels),
                    dtype=fields.dtype,
                    compression="lzf",
                    shuffle=True,
                    chunks=(1, 1, height, width, 1, channels),
                )
                native.attrs.update(fields.attrs)
                geometry = output.create_group("sss_geometry")
                geometry["valid"] = valid
                if physical_xy is not None:
                    geometry["xy"] = physical_xy
                if area is not None:
                    geometry["area"] = np.where(valid, area, 0)
                count, mean, m2 = _write_frames(fields, native, rows, cols, train)
                stats = output.create_group("statistics")
                stats["train_mean"] = mean
                stats["train_std"] = np.maximum(np.sqrt(m2 / count), 1e-8)
                stats.attrs["valid_training_sites_per_field"] = count
            os.link(staged, destination)


def _write_frames(fields, native, rows, cols, train):
    batch_count, time_count = fields.shape[:2]
    height, width, channels = native.shape[2], native.shape[3], native.shape[-1]
    train_trajectories = set(train.trajectory_indices)
    train_frames = set(train.frame_indices)
    block_size = max(1, (32 * 1024**2) // (height * width * channels * fields.dtype.itemsize))
    count = 0
    mean = np.zeros(channels)
    m2 = np.zeros(channels)
    for trajectory in range(batch_count):
        for start in range(0, time_count, block_size):
            stop = min(time_count, start + block_size)
            block = fields[trajectory, start:stop, :, 0, 0, :]
            if not np.isfinite(block).all():
                raise ValueError(
                    f"non-finite wet-site values in trajectory {trajectory}, frames {start}:{stop}"
                )
            expanded = np.zeros((len(block), height, width, 1, channels), dtype=fields.dtype)
            expanded[:, rows, cols, 0, :] = block
            native[trajectory, start:stop] = expanded
            if trajectory in train_trajectories:
                fit = block[[frame in train_frames for frame in range(start, stop)]].reshape(
                    -1, channels
                )
                if len(fit):
                    local_mean = fit.mean(axis=0, dtype=np.float64)
                    delta = local_mean - mean
                    total = count + len(fit)
                    m2 += ((fit - local_mean) ** 2).sum(axis=0) + delta**2 * count * len(
                        fit
                    ) / total
                    mean += delta * len(fit) / total
                    count = total
    if not count:
        raise ValueError("TRAIN split contains no valid snapshots")
    return count, mean, m2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--grid-coordinates", type=Path, required=True)
    parser.add_argument("--indices-key", default="native_grid_indices")
    parser.add_argument("--physical-xy", type=Path)
    parser.add_argument("--area", type=Path)
    args = parser.parse_args()
    expand_masked_grid(
        args.source,
        args.destination,
        np.load(args.grid_coordinates, allow_pickle=False),
        indices_key=args.indices_key,
        physical_xy=None
        if args.physical_xy is None
        else np.load(args.physical_xy, allow_pickle=False),
        area=None if args.area is None else np.load(args.area, allow_pickle=False),
    )
    print(args.destination)


if __name__ == "__main__":
    main()
