"""Paired shifted-regime DNS screening; no reconstruction model is loaded."""

import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch
from canonical_benchmark import file_sha256, write_json
from regime_metrics import regime_measures
from scale_audit import fields
from scale_metrics import periodic_resample

from phycoflow_reconstruction.data.normalization import FieldNormalizer


@torch.no_grad()
def audit_regime(primary, half, fine, output, *, reynolds, device="cuda:0"):
    paths, output = [Path(p).resolve() for p in (primary, half, fine)], Path(output)
    if len(set(paths)) != 3 or not math.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("three distinct files and a positive finite Reynolds number required")
    records, metadata, rows = [], [], []
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(p, "r")) for p in paths]
        for path, h in zip(paths, handles):
            manifest = json.loads(path.with_suffix(".manifest.json").read_text())
            digest = file_sha256(path)
            if not manifest["generation_complete"] or manifest["sha256"] != digest:
                raise ValueError("DNS generation checksum mismatch")
            meta = json.loads(h["metadata/json"][()])
            if manifest["metadata"] != meta or not h.attrs.get("complete", False):
                raise ValueError("DNS completion/metadata mismatch")
            if meta.get("Re") != reynolds or meta.get("reynolds") != reynolds:
                raise ValueError("Reynolds number does not match the declared audit")
            if meta.get("role") != "regime_confirmation_only":
                raise ValueError("explicit held-out shifted-regime data required")
            grid = int(meta["n"])
            count, frames = len(h["seed"]), len(h["time"])
            if (
                json.loads(h.attrs["grid_shape"]) != [grid, grid]
                or h["fields"].shape != (count, frames, grid * grid, 1, 1, 3)
                or h["velocity_time_derivative"].shape != (count, frames, grid * grid, 2)
            ):
                raise ValueError("DNS grid metadata and stored array shape disagree")
            if not np.array_equal(
                h["conditions"][:], np.tile([reynolds, 1.0, 4.0], (len(h["seed"]), 1))
            ):
                raise ValueError("shifted DNS conditions differ from declared Reynolds/forcing")
            if list(map(int, h["seed"][:])) != meta["seeds"]:
                raise ValueError("stored DNS seeds do not match generation metadata")
            if (
                h["splits/train"].size
                or h["splits/validation"].size
                or not np.array_equal(h["splits/test"][:], np.arange(len(h["seed"])))
            ):
                raise ValueError("shifted audit requires exhaustive test-only splits")
            snapshot = json.loads(path.with_suffix(".source.json").read_text())
            if {k: v["sha256"] for k, v in snapshot.items()} != meta["source_hashes"] or any(
                hashlib.sha256(v["text"].encode()).hexdigest() != v["sha256"]
                for v in snapshot.values()
            ):
                raise ValueError("DNS generator/solver source snapshot mismatch")
            normalization = hashlib.sha256(
                h["statistics/train_mean"][:].tobytes() + h["statistics/train_std"][:].tobytes()
            ).hexdigest()
            if normalization != meta["normalization_sha256"]:
                raise ValueError("DNS normalization fingerprint mismatch")
            with h5py.File(meta["statistics_source"], "r") as donor:
                for key in ("statistics/train_mean", "statistics/train_std"):
                    if not np.array_equal(h[key][:], donor[key][:]):
                        raise ValueError("DNS source training normalization changed")
            for index in range(h["fields"].shape[0]):
                for key in ("fields", "velocity_time_derivative"):
                    if not np.isfinite(h[key][index]).all():
                        raise ValueError("nonfinite stored DNS array")
            metadata.append(meta)
            records.append({"path": str(path), "sha256": digest, "metadata": meta})
        a, b, c = handles
        sizes = [json.loads(h.attrs["grid_shape"]) for h in handles]
        n = sizes[0][0]
        if sizes != [[n, n], [n, n], [2 * n, 2 * n]]:
            raise ValueError("audit requires matched primary/half grid and doubled refinement")
        if (
            not math.isclose(metadata[0]["dt"], 2 * metadata[1]["dt"], rel_tol=0, abs_tol=1e-12)
            or metadata[1]["dt"] != metadata[2]["dt"]
        ):
            raise ValueError("audit requires half-step temporal and same-step spatial refinement")
        times = a["time"][:]
        if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
            raise ValueError("finite increasing saved times required")
        for h in (b, c):
            if not np.array_equal(times, h["time"][:]):
                raise ValueError("refinement times are not paired")
            for key in ("statistics/train_mean", "statistics/train_std"):
                if not np.array_equal(a[key][:], h[key][:]):
                    raise ValueError("refinement normalization is not paired")
        count = len(b["seed"])
        if (
            not count
            or not np.array_equal(a["seed"][:count], b["seed"][:])
            or not np.array_equal(b["seed"][:], c["seed"][:])
        ):
            raise ValueError("refinement initial conditions are not paired")
        normalizer = FieldNormalizer(a["statistics/train_mean"][:], a["statistics/train_std"][:])
        for trajectory in range(count):
            for start in range(0, len(times), 4):
                frames = list(range(start, min(start + 4, len(times))))
                values = [fields(h, trajectory, frames, device) for h in handles]
                for comparison, prediction, reference in (
                    ("time_step", values[0], values[1]),
                    ("spatial_grid", values[1], periodic_resample(values[2], n)),
                ):
                    metrics = regime_measures(prediction, reference, normalizer, reynolds=reynolds)
                    if any(not torch.isfinite(v).all() for v in metrics.values()):
                        raise ValueError("nonfinite refinement metric")
                    for j, frame in enumerate(frames):
                        rows.append(
                            {
                                "comparison": comparison,
                                "trajectory": trajectory,
                                "initial_seed": int(a["seed"][trajectory]),
                                "frame": frame,
                                "time": float(times[frame]),
                                "reynolds": reynolds,
                                **{k: float(v[j]) for k, v in metrics.items()},
                            }
                        )
    thresholds = {"mean_relative_l2": 0.01, "maximum_relative_l2": 0.05}
    summaries, passed = {}, True
    for comparison in ("time_step", "spatial_grid"):
        block = [r for r in rows if r["comparison"] == comparison]
        summaries[comparison] = {}
        for metric in ("velocity_relative_l2", "vorticity_relative_l2"):
            values = [r[metric] for r in block]
            mean, maximum = float(np.mean(values)), float(np.max(values))
            summaries[comparison][metric] = {
                "mean": mean,
                "maximum": maximum,
                "q95": float(np.quantile(values, 0.95)),
            }
            passed &= (
                mean <= thresholds["mean_relative_l2"]
                and maximum <= thresholds["maximum_relative_l2"]
            )
    result = {
        "rows": rows,
        "summaries": summaries,
        "thresholds": thresholds,
        "passed_numerical_screen": bool(passed),
        "stored_arrays_finite": True,
        "reconstruction_evaluated": False,
        "files": records,
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "regime_audit.py",
                "regime_metrics.py",
                "scale_audit.py",
                "scale_metrics.py",
                "physical_metrics.py",
            )
        },
    }
    if output.exists() and json.loads(output.read_text()) != result:
        raise ValueError("frozen DNS audit differs; preserve previous results")
    write_json(output, result)
    return result
