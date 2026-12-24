"""Authenticate independent archived sources and make zero-update CPU imports."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
CODE = ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"
SCRATCH = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e")
sys.path.insert(0, str(CODE))

import torch
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_extension.training_data import CanonicalData
from cases.canonical_sampler.experiment import import_base


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    target = FOLDER / "preparation-v1"
    if target.exists():
        raise FileExistsError("preserve the prior preparation observation")
    old = ROOT / "docs/brusselator-sampler-alignment-v1/release.json"
    assert (
        sha(old) == "53d2357be594740e86a89419a8607922d60905cd48172aa935dce3eed61e6245"
    )
    files = json.loads(old.read_text())["files"].copy()
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError("earlier dependency changed: " + path)
    for path in [
        Path(__file__),
        FOLDER / "protocol.md",
        CODE / "cases/canonical_filtered/replication.py",
        CODE / "cases/canonical_filtered/experiment.py",
        CODE / "cases/canonical_filtered/endpoint.py",
        CODE / "tests/test_canonical_filtered_replication.py",
    ]:
        files[str(path)] = sha(path)
    sources = []
    for seed in (143, 144, 145, 146):
        cfgpath = (
            ROOT / f"docs/canonical-extension-source-v1/brusselator_seed{seed}.json"
        )
        source = SCRATCH / f"canonical_extension_sources_v1/brusselator/seed{seed}"
        cfg = json.loads(cfgpath.read_text())
        assert (
            cfg["training"]["seed"] == seed and cfg["training"]["sampling_steps"] == 8
        )
        for phase, budget in (("Native", 8000), ("Base", 1500), ("post_v1/Data", 300)):
            record = json.loads((source / phase / "complete.json").read_text())
            assert record["complete"] and record["steps"] == budget
            assert record["best_sha256"] == sha(source / phase / "best.pt")
            history = json.loads((source / phase / "history.json").read_text())
            assert max(row["step"] for row in history) == budget
            for name in ("complete.json", "best.pt", "history.json"):
                path = source / phase / name
                files[str(path)] = sha(path)
        for path in (
            cfgpath,
            source / "resolved_config.json",
            source / "sources.json",
            source / "post_v1/protocol.json",
            source / "post_v1/sources.json",
        ):
            files[str(path)] = sha(path)
        sources.append({"seed": seed, "config": str(cfgpath), "source": str(source)})
    plan = {
        "study": "brusselator_filtered_replication_v1",
        "sources": sources,
        "output": str(SCRATCH / "brusselator_filtered_replication_v1"),
        "post": {
            "steps": 5500,
            "lr": 2e-5,
            "validate_every": 250,
            "checkpoint_every": 250,
        },
        "grid": 32,
        "sampling_steps": 8,
        "common_grids": [64, 128],
        "frames": [1, 120, 239],
        "draws": 2,
        "split": "validation",
        "source142_role": "design source; excluded from primary replication estimate",
        "training_updates": 22000,
        "training_batch_forward_calls": 198000,
        "bootstrap_draws": 10000,
        "bootstrap_seed": 20260908,
        "proposed_allocation": {
            "h100": 1,
            "hours": 4,
            "cpus": 12,
            "host_memory_gib": 125,
            "requeue": False,
        },
        "files": files,
        "confirmation_claim": False,
        "submitted": False,
        "execution_ready": False,
        "remaining": "Finish complete-cohort analysis/verification and authenticated allocation launcher before resource approval and production execution.",
    }
    target.mkdir()
    torch.set_num_threads(2)
    records = []
    for item in sources:
        cfg = json.loads(Path(item["config"]).read_text())
        data = CanonicalData(**{**cfg["data"], "device": "cpu"})
        try:
            original = CanonicalExperiment(cfg["training"], data, item["source"])
            imported = import_base(
                original,
                Path(plan["output"]) / f"seed{item['seed']}/raw",
                sampling_steps=8,
            )
            a = original.load_model(original.output / "Base/best.pt").state_dict()
            b = imported.load_model(imported.output / "Base/best.pt").state_dict()
            assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)
            record = {
                "seed": item["seed"],
                "config_hash": imported.config_hash,
                "source_checkpoint_sha256": sha(original.output / "Base/best.pt"),
                "imported_checkpoint_sha256": sha(imported.output / "Base/best.pt"),
                "imported_completion_sha256": sha(
                    imported.output / "Base/complete.json"
                ),
                "weights_exactly_equal": True,
                "new_updates": 0,
                "validation_trajectory_ids": [
                    data.readers["validation"].trajectory_ids[i]
                    for i in data.splits["validation"]
                ],
                "dataset_sha256": data.dataset_sha256,
                "normalizer_sha256": data.normalizer.digest(),
            }
            records.append(record)
            print(
                json.dumps(
                    {"prepared_seed": item["seed"], "weights_exactly_equal": True}
                ),
                flush=True,
            )
        finally:
            data.close()
    assert all(
        r["validation_trajectory_ids"] == records[0]["validation_trajectory_ids"]
        for r in records
    )
    assert len(records[0]["validation_trajectory_ids"]) == 32
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError("input changed during preparation: " + path)
    plan["validation_trajectory_ids"] = records[0]["validation_trajectory_ids"]
    write_json(target / "plan.json", plan)
    write_json(target / "imports.json", records)
    write_json(
        target / "receipt.json",
        {
            "plan_sha256": sha(target / "plan.json"),
            "imports_sha256": sha(target / "imports.json"),
            "authenticated_inputs": len(files),
            "sources": 4,
            "new_optimization_updates": 0,
            "gpu_jobs_submitted": 0,
            "complete": True,
            "execution_ready": False,
        },
    )
    print(
        json.dumps(
            {"prepared_sources": 4, "inputs": len(files), "execution_ready": False}
        )
    )


if __name__ == "__main__":
    main()
