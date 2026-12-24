"""Create the audited filtered initialization and verify one training-only forward."""

import json
import os
import shutil
import sys
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"))
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_extension.training_data import CanonicalData
from cases.canonical_filtered.endpoint import filtered_endpoint
from cases.canonical_filtered.experiment import import_filtered_alignment


def main():
    folder = Path(__file__).resolve().parent
    plan_path = folder / "audit-plan-v1.json"
    if (
        file_sha256(plan_path)
        != "eabc1b7a07482c8e90855767893eb1688309ed5f1af92678025ba363d46120ab"
    ):
        raise ValueError("audited source plan changed")
    plan = json.loads(plan_path.read_text())
    for path, digest in plan["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError("audited source input changed: " + path)
    audit_path = folder / "audit-results-v1/analysis.json"
    if (
        file_sha256(audit_path)
        != "e63e2898d09ad23fa2d3dc4593b19f71aaf9ff7da3ce09437eee96eebfa0c89f"
    ):
        raise ValueError("completed source audit changed")
    destination = folder / "source-import-v1"
    destination.mkdir(exist_ok=False)
    start = perf_counter()
    status = {
        "state": "running",
        "pid": os.getpid(),
        "gradient_updates": 0,
        "device": "cpu",
    }
    write_json(destination / "status.json", status)
    torch.set_num_threads(2)
    data = None
    try:
        cfg = json.loads(Path(plan["source_config"]).read_text())
        resolved = json.loads(Path(plan["resolved_config"]).read_text())
        if resolved["config"]["sampling_steps"] != 8:
            raise ValueError(
                "this proposed source requires the audited eight-step sampler"
            )
        data = CanonicalData(**{**cfg["data"], "device": "cpu"})
        source = CanonicalExperiment(
            resolved["config"], data, Path(plan["resolved_config"]).parent
        )
        output = Path(
            "/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_filtered_source_v1/seed142"
        )
        imported = import_filtered_alignment(source, output, grid=32)
        parent = source.load_model(Path(plan["checkpoint"])).eval()
        model = imported.load_model(output / "Base/best.pt").eval()
        for name, value in parent.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
        batch = data.training_batch(1, seed=900000)
        with torch.no_grad():
            expected = filtered_endpoint(
                parent, batch, source.reconstruct(parent, batch, seed=900001)
            )
            actual = imported.reconstruct(model, batch, seed=900001)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        observed = actual.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2))[
            :, :, :1
        ]
        torch.testing.assert_close(observed, batch.obs_values, atol=0, rtol=0)
        for path, digest in plan["files"].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError("audited source input changed during import")
        files = [
            output / name
            for name in (
                "resolved_config.json",
                "sources.json",
                "Base/best.pt",
                "Base/complete.json",
            )
        ]
        source_files = imported.cfg["filtered_source"]["endpoint"]["files"]
        for path, digest in source_files.items():
            if file_sha256(Path(path)) != digest:
                raise ValueError("filter implementation changed during import")
        for path in [Path(__file__), *map(Path, source_files)]:
            shutil.copyfile(path, destination / path.name)
        for path in files:
            if path.suffix == ".json":
                shutil.copyfile(
                    path,
                    destination
                    / (
                        "Base_" + path.name if path.parent.name == "Base" else path.name
                    ),
                )
        record = {
            "complete": True,
            "source_output": str(output),
            "config_hash": imported.config_hash,
            "source_alignment_sha256": plan["files"][plan["checkpoint"]],
            "imported_checkpoint_sha256": file_sha256(output / "Base/best.pt"),
            "origin": imported.cfg["filtered_source"],
            "weights_equal": True,
            "training_check_sample_ids": list(batch.sample_ids),
            "training_batch_seed": 900000,
            "reconstruction_noise_seed": 900001,
            "forward_max_absolute_difference": float((actual - expected).abs().max()),
            "max_sensor_error": float((observed - batch.obs_values).abs().max()),
            "new_source_updates": 0,
            "seconds": perf_counter() - start,
            "source_promoted": False,
            "confirmation_claim": False,
            "files": {str(path): file_sha256(path) for path in files},
        }
        write_json(destination / "receipt.json", record)
        status.update(state="complete", complete=True, seconds=record["seconds"])
        write_json(destination / "status.json", status)
        print(
            json.dumps(
                {
                    "output": str(output),
                    "config_hash": imported.config_hash,
                    "forward_equal": True,
                }
            ),
            flush=True,
        )
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        write_json(destination / "status.json", status)
        raise
    finally:
        if data is not None:
            data.close()


if __name__ == "__main__":
    main()
