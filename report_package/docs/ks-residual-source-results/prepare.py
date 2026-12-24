"""Freeze report inputs before completed pilot outcomes exist; read metadata only."""

import hashlib
import json
import math
import shutil
from pathlib import Path

import h5py
from analyze import sha


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    docs = here.parent
    project = docs.parent / "code/PhyCoFlow-MultiFieldReconstruction-main"
    protocol = docs / "ks-residual-source-v1"
    cfg = json.loads((protocol / "seed142.json").read_text())
    root = Path(cfg["output"])
    out = here / "protocol-v1"
    if out.exists():
        raise FileExistsError("preserve the existing report lock")
    release = json.loads((protocol / "release-receipt.json").read_text())[
        "release_hashes"
    ]
    files = dict(release)
    for path, value in files.items():
        if sha(path) != value:
            raise ValueError(f"release changed: {path}")
    resolved = json.loads((root / "resolved_config.json").read_text())
    calibration = json.loads((root / "residual_calibration.json").read_text())
    sources = json.loads((root / "sources.json").read_text())
    residual_sources = json.loads(
        (root / "residual_calibration.sources.json").read_text()
    )
    if (
        digest(sources) != resolved["source_code_hash"]
        or digest(residual_sources) != calibration["identity"]["source_code_hash"]
    ):
        raise ValueError("training source archives differ from recorded identities")
    if (
        sha(root / "residual_calibration.json")
        != resolved["config"]["residual_adapter"]["calibration_sha256"]
    ):
        raise ValueError("calibration checksum mismatch")
    if (
        calibration["identity"]["training_ids"] != resolved["splits"]["train"]
        or calibration["identity"]["split"] != "train"
    ):
        raise ValueError("calibration training split mismatch")
    if not math.isclose(
        calibration["scale"] ** 2,
        calibration["squared_sum"] / calibration["count"],
        rel_tol=1e-14,
    ):
        raise ValueError("calibration arithmetic mismatch")
    for key, value in cfg["training"].items():
        if resolved["config"][key] != value:
            raise ValueError(f"resolved setting differs: {key}")
    if (
        calibration["scale"] != resolved["config"]["residual_scale"]
        or resolved["config"]["native_retention"]
        != cfg["training"]["residual_native_retention"] * calibration["scale"] ** 2
    ):
        raise ValueError("residual units differ")
    files[cfg["data"]["path"]] = resolved["dataset_sha256"]
    files[cfg["data"]["audit_path"]] = resolved["audit_sha256"]
    for path in (
        "resolved_config.json",
        "sources.json",
        "residual_calibration.json",
        "residual_calibration.sha256.json",
        "residual_calibration.sources.json",
    ):
        files[str(root / path)] = sha(root / path)
    for path, value in files.items():
        if sha(path) != value:
            raise ValueError(f"input checksum mismatch: {path}")
    with h5py.File(cfg["data"]["path"], "r") as f:
        for split, indices in resolved["splits"].items():
            if f[f"splits/{split}"][:].tolist() != indices:
                raise ValueError("dataset split mismatch")
        ids = [
            str(int(f["trajectory_id"][i])) for i in resolved["splits"]["validation"]
        ]
        training_ids = [
            str(int(f["trajectory_id"][i])) + ":all"
            for i in resolved["splits"]["train"]
        ]
    if (
        len(ids) != 32
        or len(set(ids)) != 32
        or sorted(calibration["sample_ids"]) != sorted(training_ids)
    ):
        raise ValueError("validation or calibration IC coverage mismatch")
    paths = [
        project / "cases/canonical_extension/evaluation.py",
        project / "cases/canonical_extension/metrics.py",
        project / "cases/ks/physics.py",
    ]
    evaluation_hash = digest({str(p): p.read_text() for p in paths})
    for p in paths:
        files[str(p)] = sha(p)
    expected = {
        "case": "ks",
        "source_seed": 142,
        "config_hash": digest(resolved),
        "dataset_sha256": resolved["dataset_sha256"],
        "normalization_sha256": resolved["normalizer"],
        "normalization_source_sha256": resolved["normalization_source_sha256"],
        "split": "validation",
        "trajectory_ids": ids,
        "frames": [None],
        "draws": 2,
        "batch_size": 4,
        "sensor_protocol": resolved["sensor_protocol"],
        "source_code_hash": evaluation_hash,
        "sampling_steps": 8,
    }
    out.mkdir()
    copies = {}
    for path, value in files.items():
        if Path(path).suffix != ".h5":
            target = out / "inputs" / (value + Path(path).suffix)
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, target)
            copies[path] = str(target.relative_to(out))
    lock = {
        "source_root": str(root),
        "files": files,
        "copies": copies,
        "config_hash": digest(resolved),
        "source_code_hash": resolved["source_code_hash"],
        "expected_evaluation": expected,
        "phase_steps": {"Native": 8000, "Base": 1500},
        "release_hashes": release,
        "ratio": cfg["development_competitiveness_ratio"],
        "confirmation_claim": False,
        "dataset_copied": False,
        "scope": "report preparation; no validation outcomes loaded and no model execution",
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    (out / "lock.sha256").write_text(sha(out / "lock.json") + "\n")
    print(
        json.dumps(
            {
                "locked_inputs": len(files),
                "validation_ICs": len(ids),
                "training_calibration_ICs": len(training_ids),
                "lock_sha256": sha(out / "lock.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
