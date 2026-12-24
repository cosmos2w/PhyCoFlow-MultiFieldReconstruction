"""Validation-only KS residual source report; never loads training models."""

import hashlib
import json
from pathlib import Path

import numpy as np

METRICS = (
    "normalized_mse",
    "temporal_derivative_error",
    "spatial_gradient_error",
    "curvature_error",
    "energy_relative_error",
    "production_relative_error",
    "dissipation_relative_error",
    "energy_balance_rms",
    "target_energy_balance_rms",
    "energy_balance_error",
    "mean_field_error",
    "pde_residual_mse",
    "target_pde_residual_mse",
    "spectrum_relative_error",
    "derivative_composite_error",
)
ENDPOINTS = ("normalized_mse", "derivative_composite_error")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_trial(lock):
    """Require both completed phases before reading any evaluation outcome."""
    root = Path(lock["source_root"])
    completed = {}
    for phase in ("Native", "Base"):
        path = root / phase / "complete.json"
        completed[phase] = json.loads(path.read_text())
        if completed[phase].get("complete") is not True:
            raise ValueError(f"{phase}: phase is incomplete")
    inputs = {}

    def read(path, digest=None):
        path = Path(path)
        actual = sha(path)
        if digest is not None and actual != digest:
            raise ValueError(f"artifact checksum mismatch: {path}")
        inputs[str(path)] = actual
        return json.loads(path.read_text())

    for path, digest in lock["files"].items():
        if sha(path) != digest:
            raise ValueError(f"locked input changed: {path}")
        inputs[path] = digest
    parent = None
    for phase, record in completed.items():
        read(root / phase / "complete.json")
        if (
            record["config_hash"] != lock["config_hash"]
            or record["source_code_hash"] != lock["source_code_hash"]
            or record["steps"] != lock["phase_steps"][phase]
            or record["parent_sha256"] != parent
            or record["noop"] != (record["selected_step"] == 0)
            or not 0 <= record["selected_step"] <= record["steps"]
            or not np.isfinite(record["seconds"])
            or record["seconds"] < 0
        ):
            raise ValueError(f"{phase}: changed completion contract")
        checkpoint = root / phase / "best.pt"
        if sha(checkpoint) != record["best_sha256"]:
            raise ValueError(f"{phase}: checkpoint checksum mismatch")
        inputs[str(checkpoint)] = record["best_sha256"]
        parent = record["best_sha256"]
    records = {}
    for arm in ("Interpolation", "Native", "Base"):
        name = arm if arm == "Interpolation" else f"{arm}_best.pt"
        output = root / "validation_v1" / f"{name}.json"
        digest = read(output.with_suffix(".sha256.json"))["sha256"]
        records[arm] = read(output, digest)
        ident = records[arm]["identity"]
        expected_checkpoint = arm if arm == "Interpolation" else f"{arm}/best.pt"
        expected_sha = None if arm == "Interpolation" else completed[arm]["best_sha256"]
        expected_step = 0 if arm == "Interpolation" else completed[arm]["selected_step"]
        if (
            ident["checkpoint"] != expected_checkpoint
            or ident["checkpoint_sha256"] != expected_sha
            or ident["selected_step"] != expected_step
        ):
            raise ValueError(f"{arm}: evaluation/checkpoint identity mismatch")
    analysis = analyze_records(
        records, lock["expected_evaluation"], ratio=lock["ratio"]
    )
    for phase, completion in completed.items():
        receipt = read(root / f"{phase}_validation_receipt.json")
        if (
            receipt.get("complete") is not True
            or receipt["phase"] != phase
            or receipt["source_result"] != completion
            or receipt["release_hashes"] != lock["release_hashes"]
            or receipt["confirmation_claim"] is not False
        ):
            raise ValueError(f"{phase}: validation receipt identity mismatch")
        for arm in ("Interpolation", phase):
            label = arm if arm == "Interpolation" else f"{arm}/best.pt"
            for metric, mean in analysis["means"][arm].items():
                if not np.isclose(
                    mean, receipt["means"][label][metric], rtol=1e-12, atol=1e-15
                ):
                    raise ValueError(f"{phase}: validation receipt mean mismatch")
    # Recheck small records to reject a concurrent replacement during collection.
    for path, digest in inputs.items():
        if Path(path).suffix == ".json" and sha(path) != digest:
            raise ValueError(f"input changed during collection: {path}")
    return {"analysis": analysis, "inputs": inputs, "completed": completed}


def analyze_records(records, expected, *, ratio):
    if (
        set(records) != {"Interpolation", "Native", "Base"}
        or expected["split"] != "validation"
        or expected["frames"] != [None]
        or not np.isfinite(ratio)
        or ratio <= 0
    ):
        raise ValueError("three validation arms and a positive recorded ratio required")
    coverage = {
        (i, None, d)
        for i in expected["trajectory_ids"]
        for d in range(expected["draws"])
    }
    arrays = {}
    for arm, record in records.items():
        if record.get("complete") is not True or any(
            record["identity"].get(k) != v for k, v in expected.items()
        ):
            raise ValueError(f"{arm}: incomplete or changed evaluation identity")
        actual = [(r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]]
        if set(actual) != coverage or len(actual) != len(coverage):
            raise ValueError(f"{arm}: incomplete or duplicate IC/draw coverage")
        grouped = {i: [] for i in expected["trajectory_ids"]}
        for row in record["rows"]:
            metrics = row["metrics"]
            if (
                row["source_seed"] != expected["source_seed"]
                or set(metrics) != set(METRICS)
                or not all(np.isfinite(v) and v >= 0 for v in metrics.values())
            ):
                raise ValueError(f"{arm}: invalid source or metric payload")
            if not np.isclose(
                metrics["derivative_composite_error"],
                0.5
                * (metrics["temporal_derivative_error"] + metrics["curvature_error"]),
                rtol=1e-12,
                atol=1e-15,
            ):
                raise ValueError(
                    f"{arm}: derivative composite differs from its definition"
                )
            grouped[row["trajectory_id"]].append([row["metrics"][m] for m in METRICS])
        arrays[arm] = np.array([np.mean(grouped[i], axis=0) for i in grouped])
    means = {
        arm: dict(zip(METRICS, a.mean(axis=0).tolist())) for arm, a in arrays.items()
    }
    indices = np.random.default_rng(20260907).integers(
        len(expected["trajectory_ids"]), size=(10000, len(expected["trajectory_ids"]))
    )
    comparisons = {}
    for arm in ("Native", "Base"):
        delta = arrays[arm] - arrays["Interpolation"]
        ci = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975], axis=0)
        comparisons[arm] = {
            m: {
                "ratio": (
                    means[arm][m] / means["Interpolation"][m]
                    if means["Interpolation"][m] > 0
                    else None
                ),
                "difference": float(delta[:, j].mean()),
                "difference_ci95": ci[:, j].tolist(),
            }
            for j, m in enumerate(METRICS)
        }
    checks = {
        m: means["Base"][m] <= ratio * means["Interpolation"][m] for m in ENDPOINTS
    }
    return {
        "means": means,
        "comparisons": comparisons,
        "development_screen": {
            "ratio_limit": ratio,
            "endpoints": checks,
            "passed": all(checks.values()),
        },
        "bootstrap": {
            "seed": 20260907,
            "resamples": 10000,
            "unit": "paired IC after averaging draws",
            "source_seeds": 1,
            "interpretation": "descriptive validation uncertainty; conditional on selected source",
        },
        "confirmation_claim": False,
    }
