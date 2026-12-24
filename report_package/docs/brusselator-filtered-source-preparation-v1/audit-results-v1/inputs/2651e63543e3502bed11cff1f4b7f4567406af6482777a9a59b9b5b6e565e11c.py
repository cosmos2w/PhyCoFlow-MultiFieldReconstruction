"""Training-only DNS resolution audit and independent flow characterization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from canonical_benchmark import write_json
from physical_metrics import characterize, compare_fields
from scale_metrics import periodic_resample


def fields(h, trajectory, frames, device):
    n = json.loads(h.attrs["grid_shape"])[0]
    return torch.as_tensor(
        h["fields"][trajectory, frames].reshape(-1, n, n, 3), device=device, dtype=torch.float64
    ).permute(0, 3, 1, 2)


@torch.no_grad()
def audit(directory, device="cuda:0"):
    directory = Path(directory)
    rows, statistics, spectra, controls = [], [], [], []
    with (
        h5py.File(directory / "kolmogorov_scale256.h5") as primary,
        h5py.File(directory / "kolmogorov_halfdt256.h5") as half,
        h5py.File(directory / "kolmogorov_refine512.h5") as fine,
    ):
        train = list(map(int, primary["splits/train"][:]))
        frames = [0, 20, 40, 60]
        for i in range(12):
            if i not in train:
                raise ValueError("resolution audit must not use held-out trajectories")
            if not (primary["seed"][i] == half["seed"][i] == fine["seed"][i]):
                raise ValueError("resolution audit initial conditions differ")
            np.testing.assert_array_equal(primary["time"][:], half["time"][:])
            np.testing.assert_array_equal(primary["time"][:], fine["time"][:])
            a, b, c = (fields(h, i, frames, device) for h in (primary, half, fine))
            for label, pred, ref in (
                ("time_step", a, b),
                ("spatial_grid", b, periodic_resample(c, 256)),
            ):
                values = compare_fields(pred, ref)
                for j, frame in enumerate(frames):
                    rows.append(
                        {
                            "comparison": label,
                            "trajectory": i,
                            "time": float(primary["time"][frame]),
                            **{k: float(v[j]) for k, v in values.items()},
                        }
                    )
        omega_squared = 0.0
        points = 0
        for i in train:
            a = fields(primary, i, slice(None), device)
            metrics = characterize(a)
            omega_squared += float(metrics["vorticity"].square().sum())
            points += metrics["vorticity"].numel()
            spectra.append(metrics["energy_spectrum"].mean(0).cpu().tolist())
            for j, time in enumerate(primary["time"][:]):
                statistics.append(
                    {
                        "trajectory": i,
                        "time": float(time),
                        **{k: float(v[j]) for k, v in metrics.items() if v.ndim == 1},
                    }
                )
            if i < 12:
                source = a[frames]
                shifted = source.roll(256 // 4, -1)
                values = compare_fields(shifted, source)
                histogram_mse = (
                    (shifted.flatten(2).sort(-1).values - source.flatten(2).sort(-1).values)
                    .square()
                    .mean((1, 2))
                )
                for j, frame in enumerate(frames):
                    controls.append(
                        {
                            "trajectory": i,
                            "frame": frame,
                            "full_grid_marginal_mse": float(histogram_mse[j]),
                            **{k: float(v[j]) for k, v in values.items()},
                        }
                    )
        result = {
            "scope": "training trajectories only; no forecasting",
            "resolution_rows": rows,
            "training_statistics": statistics,
            "training_spectra": spectra,
            "negative_control_x_translation": controls,
            "vorticity_train_rms": (omega_squared / points) ** 0.5,
            "files": {
                str(h.filename): {
                    "size": Path(h.filename).stat().st_size,
                    "mtime_ns": Path(h.filename).stat().st_mtime_ns,
                    "identity": json.loads(h.attrs["identity"]),
                }
                for h in (primary, half, fine)
            },
        }
    write_json(directory / "dns_audit.json", result)
    for label in ("time_step", "spatial_grid"):
        subset = [r for r in rows if r["comparison"] == label]
        print(
            label,
            {
                key: float(np.mean([r[key] for r in subset]))
                for key in (
                    "velocity_relative_l2",
                    "vorticity_relative_l2",
                    "energy_spectrum_relative_l1",
                )
            },
            flush=True,
        )
    print("training vorticity RMS", result["vorticity_train_rms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit(args.directory, args.device)
