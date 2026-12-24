"""Record content-addressed DNS, source, environment and checkpoint provenance."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import torch
from canonical_benchmark import PROJECT, file_sha256, write_json


def capture(directory, output):
    directory, output = Path(directory), Path(output)
    files = {}
    for path in sorted(directory.glob("kolmogorov_*.h5")):
        if "partial" in path.name:
            continue
        sidecar = path.with_suffix(".sha256.json")
        stat = path.stat()
        identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        record = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        if record.get("identity") != identity:
            record = {"identity": identity, "sha256": file_sha256(path)}
            write_json(sidecar, record)
        files[str(path)] = record
    paths = list((PROJECT / "cases/kolmogorov").glob("*.py"))
    paths += list((PROJECT / "cases/kolmogorov").glob("*.cpp"))
    paths += list((PROJECT / "src").rglob("*.py"))
    paths += list((PROJECT / "tests").glob("test_kolmogorov_*.py"))
    paths += list((PROJECT / "cases/kolmogorov/configs/canonical").glob("scale*"))
    sources = {str(p.relative_to(PROJECT)): p.read_text() for p in paths if p.is_file()}
    encoded = json.dumps(sources, sort_keys=True).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    archive = directory / "source_archive" / f"{digest}.json"
    if not archive.exists():
        write_json(archive, sources)
    write_json(output / "source_snapshot.json", sources)
    records = {}
    for run in sorted(directory.glob("scale256*")):
        if not run.is_dir():
            continue
        for pattern in (
            "resolved_config.json",
            "Native/history.json",
            "Native/complete.json",
            "Base/history.json",
            "Base/complete.json",
            "post*/*.json",
            "post*/*/history.json",
            "post*/*/complete.json",
        ):
            for path in sorted(run.glob(pattern)):
                records[str(path.relative_to(directory))] = json.loads(path.read_text())
    write_json(output / "experiment_records.json", records)
    write_json(output / "dns_audit.json", json.loads((directory / "dns_audit.json").read_text()))
    packages = (
        "torch",
        "numpy",
        "scipy",
        "h5py",
        "PyYAML",
        "matplotlib",
        "reportlab",
        "pytest",
        "ruff",
    )
    result = {
        "datasets": files,
        "source_archive": str(archive),
        "source_archive_hash": digest,
        "local_evidence_copies": [
            "source_snapshot.json",
            "experiment_records.json",
            "dns_audit.json",
        ],
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_version": torch.version.cuda,
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "runs": {
            str(p.parent): json.loads(p.read_text())
            for p in directory.glob("scale256*/resolved_config.json")
        },
        "checkpoint_hashes": {
            str(p): file_sha256(p) for p in directory.glob("scale256*/**/best.pt")
        },
        "storage_warning": "Scratch artifacts require an explicit retention/backup arrangement for durable archival.",
        "original_dns_source": "The generation source hash is preserved in each HDF5 identity; initial run source archives retain that version.",
    }
    write_json(output / "provenance.json", result)
    print("provenance", output / "provenance.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture(args.directory, args.output)
