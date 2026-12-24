"""Audited canonical datasets through existing readers and sensor contracts."""

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from cases.canonical_extension.data import file_sha256
from phycoflow_reconstruction.data.h5_dataset import H5FieldDataset
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch


def verify_numerical_audit(path, digest, metadata, nt, *, engineering_only):
    path = Path(path).resolve()
    if file_sha256(path) != digest:
        raise ValueError("numerical audit checksum mismatch")
    report = json.loads(path.read_text())
    if report.get("passed") is not True or (
        not engineering_only and report.get("engineering_only") is not False
    ):
        raise ValueError("numerical audit did not pass the required release gate")
    protocol_path, sources_path = (
        path.with_suffix(".protocol.json"),
        path.with_suffix(".sources.json"),
    )
    if (
        file_sha256(protocol_path) != report["protocol_sha256"]
        or file_sha256(sources_path) != report["source_archive_sha256"]
    ):
        raise ValueError("numerical audit provenance checksum mismatch")
    protocol = json.loads(protocol_path.read_text())
    cfg = report["config"]
    if protocol["config"] != cfg or any(
        cfg[k] != metadata[k] for k in ("case", "n", "dt", "burn_in", "duration", "save_dt")
    ):
        raise ValueError("numerical audit configuration does not match dataset")
    solver_key = f"{cfg['case']}/numerics.py"
    solver_hashes = [v for k, v in protocol["source_sha256"].items() if k.endswith(solver_key)]
    if solver_hashes != [metadata["source_sha256"][solver_key]]:
        raise ValueError("numerical audit solver does not match dataset")
    seeds = cfg["seeds"]
    if len(set(seeds)) != len(seeds) or (
        not engineering_only and (len(seeds) < 12 or cfg["n"] < 256)
    ):
        raise ValueError("numerical audit resolution or independent IC coverage insufficient")
    if (
        report["saved_frames"] != nt
        or report["finite"] is not True
        or (cfg["case"] == "brusselator" and report["minimum"] < 0)
    ):
        raise ValueError("numerical audit incomplete or physically invalid")
    if cfg["mean_tolerance"] > 0.01 or cfg["max_tolerance"] > 0.05:
        raise ValueError("numerical audit has relaxed release tolerances")
    for name in ("time_refinement", "space_refinement"):
        entry = report["comparisons"][name]
        values = np.asarray(entry["per_frame_trajectory_field"])
        expected = (nt, len(seeds), 1 if cfg["case"] == "ks" else 2)
        if (
            values.shape != expected
            or not np.isfinite(values).all()
            or values.mean() > cfg["mean_tolerance"]
            or values.max() > cfg["max_tolerance"]
        ):
            raise ValueError("numerical audit cells fail release tolerances")
        if not np.isclose(values.mean(), entry["mean"], rtol=1e-12, atol=1e-15) or not np.isclose(
            values.max(), entry["max"], rtol=1e-12, atol=1e-15
        ):
            raise ValueError("numerical audit aggregates disagree with cells")
    return report


class CanonicalData:
    def __init__(
        self,
        path,
        *,
        case,
        device="cpu",
        engineering_only=False,
        sensors=128,
        temporal_ratio=4,
        spatial_ratio=4,
        audit_path=None,
        audit_sha256=None,
        normalizer=None,
        normalization_source_sha256=None,
    ):
        if case not in {"ks", "brusselator"} or not isinstance(engineering_only, bool):
            raise ValueError("explicit canonical case and engineering flag required")
        self.path, self.case, self.device = Path(path).resolve(), case, torch.device(device)
        self.engineering_only = engineering_only
        if (normalizer is None) != (normalization_source_sha256 is None):
            raise ValueError("external normalization requires an explicit source dataset checksum")
        if normalization_source_sha256 is not None and (
            len(normalization_source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in normalization_source_sha256)
        ):
            raise ValueError("invalid normalization source checksum")
        receipt = json.loads(self.path.with_suffix(".manifest.json").read_text())
        self.dataset_sha256 = file_sha256(self.path)
        if not receipt.get("complete") or receipt["sha256"] != self.dataset_sha256:
            raise ValueError("dataset checksum/completion mismatch")
        if file_sha256(self.path.with_suffix(".sources.json")) != receipt["source_archive_sha256"]:
            raise ValueError("dataset source archive checksum mismatch")
        if not engineering_only and (audit_path is None or audit_sha256 is None):
            raise ValueError("production data requires an explicitly pinned numerical audit")
        with h5py.File(self.path) as h:
            if not h.attrs.get("complete", False) or h.attrs["case_name"] != case:
                raise ValueError("completed dataset case mismatch")
            self.splits = {
                s: list(map(int, h[f"splits/{s}"][:])) for s in ("train", "validation", "test")
            }
            self.nt = h["time"].size
            self.metadata = json.loads(h["metadata/json"][()])
        self.audit_sha256 = audit_sha256
        if audit_path is not None or audit_sha256 is not None:
            if audit_path is None or audit_sha256 is None:
                raise ValueError("audit path and pinned checksum must be supplied together")
            verify_numerical_audit(
                audit_path, audit_sha256, self.metadata, self.nt, engineering_only=engineering_only
            )
        self.readers = {
            s: H5FieldDataset(
                self.path,
                split=s,
                normalizer=normalizer,
                reconstruction_unit="space_time_trajectory" if case == "ks" else "snapshot",
                include_temporal_derivative=case == "brusselator",
            )
            for s in self.splits
        }
        self.spec = self.readers["train"].data_spec
        self.normalizer = self.readers["train"].normalizer
        self.normalization_source_sha256 = normalization_source_sha256 or self.dataset_sha256
        self.logical_shape = self.spec.logical_shape
        self.times = self.readers["train"].times
        self.lookups = {s: {row: i for i, row in enumerate(ids)} for s, ids in self.splits.items()}
        self.protocol = (
            SensorProtocol(
                name="uniform_spacetime_stride",
                field_counts={"u": 1},
                temporal_downsample_ratio=temporal_ratio,
                spatial_downsample_ratio=spatial_ratio,
            )
            if case == "ks"
            else SensorProtocol(field_counts={"u": sensors})
        )

    def batch(self, split, ids, *, frames=None, seed):
        if split not in self.splits or any(i not in self.lookups[split] for i in ids):
            raise ValueError("requested trajectory is outside the declared split")
        if len(set(ids)) != len(ids):
            raise ValueError("a training/evaluation batch needs distinct trajectories")
        if self.case == "ks":
            if frames is not None:
                raise ValueError("KS uses complete trajectories, not selected frames")
            indices = [self.lookups[split][i] for i in ids]
        else:
            if (
                frames is None
                or len(frames) != len(ids)
                or any(not 0 < f < self.nt - 1 for f in frames)
            ):
                raise ValueError("Brusselator needs aligned interior frame indices")
            indices = [self.lookups[split][i] * self.nt + f for i, f in zip(ids, frames)]
        samples = [self.readers[split][i] for i in indices]
        protocol = SensorProtocol(**{**self.protocol.to_dict(), "seed": seed})
        return build_observation_batch(samples, protocol).to(self.device)

    def training_batch(self, batch_size, *, seed):
        rng = np.random.default_rng(seed)
        ids = rng.choice(self.splits["train"], batch_size, replace=False).tolist()
        frames = None if self.case == "ks" else rng.integers(1, self.nt - 1, batch_size).tolist()
        return self.batch("train", ids, frames=frames, seed=seed)

    def evaluation_batches(self, split, *, batch_size=4, limit=None, seed=2027, frames=None):
        ids = self.splits[split] if limit is None else self.splits[split][:limit]
        selected = (
            [None]
            if self.case == "ks"
            else list(dict.fromkeys(frames or [1, self.nt // 2, self.nt - 2]))
        )
        for frame in selected:
            for start in range(0, len(ids), batch_size):
                cohort = ids[start : start + batch_size]
                yield self.batch(
                    split,
                    cohort,
                    frames=None if frame is None else [frame] * len(cohort),
                    seed=seed + start + 1009 * (frame or 0),
                )

    def close(self):
        for reader in self.readers.values():
            reader.close()
