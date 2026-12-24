"""Pinned CPU training-only diagnostic; no optimizer or evaluation calls."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2] / "code/PhyCoFlow-MultiFieldReconstruction-main"
sys.path.insert(0, str(PROJECT))
from cases.canonical_extension.auxiliary import CanonicalAuxiliary
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_extension.training_data import CanonicalData
from cases.canonical_filtered.diagnostic import gradient_row


def authenticate(plan_path, digest):
    if file_sha256(plan_path) != digest:
        raise ValueError("audit plan changed")
    plan = json.loads(plan_path.read_text())
    for path, expected in plan["files"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError("audit input changed: " + path)
    return plan


def model_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    plan = authenticate(args.plan, args.plan_sha256)
    if args.check_only:
        print(json.dumps({"authenticated_inputs": len(plan["files"]), "training_started": False}))
        return
    torch.set_num_threads(2)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    shutil.copyfile(args.plan, output / "plan.json")
    copies = {}
    for path, digest in plan["files"].items():
        source = Path(path)
        if source.suffix in {".json", ".py", ".md", ".sh", ".cpp"}:
            destination = inputs / (digest + source.suffix)
            shutil.copyfile(source, destination)
            copies[path] = str(destination.relative_to(output))
    status = {
        "state": "running",
        "complete": False,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "plan_sha256": args.plan_sha256,
        "completed_rows": 0,
        "gradient_updates": 0,
    }
    write_json(output / "status.json", status)
    data = None
    start = perf_counter()
    try:
        cfg = json.loads(Path(plan["source_config"]).read_text())
        resolved = json.loads(Path(plan["resolved_config"]).read_text())
        completion = json.loads(Path(plan["completion"]).read_text())
        trial = json.loads(Path(plan["trial_status"]).read_text())
        if (
            not completion["complete"]
            or completion["steps"] != 5500
            or completion["selected_step"] != 3250
            or completion["best_sha256"] != plan["files"][plan["checkpoint"]]
            or not trial["complete"]
            or trial["training"] != completion
            or resolved["config"]["sampling_steps"] != 8
        ):
            raise ValueError("completed source contract changed")
        data = CanonicalData(**{**cfg["data"], "device": "cpu"})
        exp = CanonicalExperiment(resolved["config"], data, Path(plan["resolved_config"]).parent)
        model = exp.load_model(Path(plan["checkpoint"])).train()
        initial_model = model_digest(model)
        auxiliary = CanonicalAuxiliary(
            data, json.loads(Path(plan["post_settings"]).read_text())["auxiliary"]
        )
        rows = []
        for batch_seed, noise_seed in zip(plan["batch_seeds"], plan["noise_seeds"], strict=True):
            # Reproduce and retain the exact training rows/frames chosen by CanonicalData.
            rng = np.random.default_rng(batch_seed)
            indices = rng.choice(data.splits["train"], 4, replace=False).tolist()
            frames = rng.integers(1, data.nt - 1, 4).tolist()
            batch = data.training_batch(4, seed=batch_seed)
            for filtered in (False, True):
                began = perf_counter()
                row = gradient_row(
                    model,
                    batch,
                    auxiliary,
                    sampling_steps=8,
                    filtered=filtered,
                    grid=32,
                    batch_seed=batch_seed,
                    noise_seed=noise_seed,
                )
                row.update(training_indices=indices, frames=frames, seconds=perf_counter() - began)
                rows.append(row)
                write_json(
                    output / f"row-{batch_seed}-{'filtered' if filtered else 'raw'}.json", row
                )
                status.update(
                    completed_rows=len(rows), last_batch_seed=batch_seed, last_filtered=filtered
                )
                write_json(output / "status.json", status)
                print(
                    json.dumps(
                        {
                            "completed_rows": len(rows),
                            "batch_seed": batch_seed,
                            "filtered": filtered,
                            "seconds": row["seconds"],
                        }
                    ),
                    flush=True,
                )
            if (
                rows[-1]["sample_ids"] != rows[-2]["sample_ids"]
                or rows[-1]["native_retention_loss"] != rows[-2]["native_retention_loss"]
            ):
                raise ValueError("paired training/noise contract changed")
        if model_digest(model) != initial_model:
            raise ValueError("diagnostic modified source model")
        authenticate(args.plan, args.plan_sha256)
        record = {
            "complete": True,
            "plan_sha256": args.plan_sha256,
            "rows": rows,
            "input_copies": copies,
            "model_digest_before_after": initial_model,
            "source_model_modified": False,
            "gradient_updates": 0,
            "seconds": perf_counter() - start,
            "device": "cpu",
            "threads": 2,
            "dataset_sha256": data.dataset_sha256,
            "normalizer_sha256": data.normalizer.digest(),
            "training_split_indices": data.splits["train"],
            "confirmation_claim": False,
        }
        write_json(output / "analysis.json", record)
        write_json(
            output / "analysis.sha256.json", {"sha256": file_sha256(output / "analysis.json")}
        )
        status.update(state="complete", complete=True, seconds=record["seconds"])
        write_json(output / "status.json", status)
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        write_json(output / "status.json", status)
        raise
    finally:
        if data is not None:
            data.close()


if __name__ == "__main__":
    main()
