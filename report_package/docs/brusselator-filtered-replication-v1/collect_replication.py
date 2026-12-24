"""Authenticate complete independent-source artifacts before fixed analysis."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import h5py
import torch
from frozen_analysis import ARMS, analyze


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def collect(plan, imports):
    root = Path(plan["output"])
    statuses = {}
    for item in plan["sources"]:
        seed = item["seed"]
        value = json.loads((root / f"seed{seed}/source_status.json").read_text())
        if value.get("complete") is not True or value["source_seed"] != seed:
            raise ValueError("every declared source must complete before collection")
        statuses[seed] = value
    if set(statuses) != {143, 144, 145, 146}:
        raise ValueError("complete independent four-source cohort required")
    inputs = {}

    def authenticate(path, expected=None):
        path = Path(path)
        actual = sha(path)
        if expected is not None and actual != expected:
            raise ValueError("artifact checksum mismatch: " + str(path))
        inputs[str(path)] = actual
        return actual

    def read(path, expected=None):
        authenticate(path, expected)
        return json.loads(Path(path).read_text())

    for path, expected in plan["files"].items():
        authenticate(path, expected)
    execution_path = root / "execution-release.json"
    execution_release = read(execution_path)
    if execution_release["plan_digest"] != digest(plan) or execution_release[
        "imports_digest"
    ] != digest(imports):
        raise ValueError("execution release does not match prepared plan/imports")
    for path, expected in execution_release["files"].items():
        authenticate(path, expected)
    execution_hash = inputs[str(execution_path)]
    execution_jobs = set()
    if (
        plan["post"]
        != {"steps": 5500, "lr": 2e-5, "validate_every": 250, "checkpoint_every": 250}
        or plan["grid"] != 32
        or plan["sampling_steps"] != 8
        or plan["common_grids"] != [64, 128]
    ):
        raise ValueError("fixed acquisition contract changed")
    by_seed = {item["seed"]: item for item in imports}
    if len(imports) != 4 or set(by_seed) != set(statuses):
        raise ValueError("all four authenticated imports required")
    endpoint_files = {}
    for suffix in (
        "cases/canonical_filtered/experiment.py",
        "cases/canonical_filtered/endpoint.py",
        "cases/kolmogorov/scale_metrics.py",
    ):
        matches = [p for p in plan["files"] if p.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError("unique pinned filter implementation required")
        endpoint_files[matches[0]] = plan["files"][matches[0]]
    endpoint = {
        "name": "periodic_grid_filter_then_exact_sensors",
        "grid": 32,
        "files": endpoint_files,
    }
    records, costs = {}, {}

    def training(parent, profile, cfg_hash, source_hash, budget, interval):
        protocol = read(parent / profile / "protocol.json")
        complete = read(parent / profile / "Data/complete.json")
        if (
            complete.get("complete") is not True
            or complete["steps"] != budget
            or complete["arm"] != "Data"
            or complete["terms"] != []
            or complete["weight"] != 0
            or complete["source_sha256"] != source_hash
            or complete["post_hash"] != digest(protocol)
            or protocol["config_hash"] != cfg_hash
            or protocol["source_sha256"] != source_hash
            or protocol["settings"]["steps"] != budget
        ):
            raise ValueError("training identity or full budget changed")
        if budget == 5500 and protocol["settings"] != plan["post"]:
            raise ValueError("alignment settings changed")
        history = read(parent / profile / "Data/history.json")
        if [r["step"] for r in history] != list(range(0, budget + 1, interval)) or any(
            not math.isfinite(r["validation_mse"]) or r["validation_mse"] < 0
            for r in history
        ):
            raise ValueError("full finite checkpoint-selection history required")
        selected = min(history, key=lambda r: r["validation_mse"])
        if (
            selected["step"] != complete["selected_step"]
            or selected["validation_mse"] != complete["best_validation_mse"]
            or complete["noop"] != (complete["selected_step"] == 0)
        ):
            raise ValueError("selected checkpoint differs from frozen MSE rule")
        checkpoint = parent / profile / "Data/best.pt"
        authenticate(checkpoint, complete["best_sha256"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (
            state["config_hash"] != cfg_hash
            or state["post_hash"] != digest(protocol)
            or state["source_sha256"] != source_hash
            or state["step"] != complete["selected_step"]
        ):
            raise ValueError("checkpoint contents disagree with training identity")
        if not math.isfinite(complete["seconds"]) or complete["seconds"] < 0:
            raise ValueError("invalid training timer")
        return complete, state

    for item in plan["sources"]:
        seed = item["seed"]
        folder = root / f"seed{seed}"
        original, raw, filtered = (
            Path(item["source"]),
            folder / "raw",
            folder / "filtered",
        )
        status = read(folder / "source_status.json")
        run_receipt = read(folder / "execution.json")
        if (
            run_receipt["source_seed"] != seed
            or run_receipt["release_sha256"] != execution_hash
            or run_receipt["source_status_sha256"]
            != inputs[str(folder / "source_status.json")]
            or not str(run_receipt["job"]).isdecimal()
        ):
            raise ValueError("source execution receipt changed")
        execution_jobs.add(str(run_receipt["job"]))
        if (
            status != statuses[seed]
            or status["confirmation_claim"] is not False
            or set(status["evaluations"]) != set(ARMS)
        ):
            raise ValueError("complete source status or six-arm roles changed")
        imported = by_seed[seed]
        config = read(item["config"])
        original_id = read(original / "resolved_config.json")
        raw_id = read(raw / "resolved_config.json")
        filter_id = read(filtered / "resolved_config.json")
        raw_hash, filter_hash = digest(raw_id), digest(filter_id)
        if (
            raw_hash != imported["config_hash"]
            or raw_id["config"]["seed"] != seed
            or raw_id["config"]["sampling_steps"] != 8
        ):
            raise ValueError("raw source identity changed")
        authenticate(raw / "Base/best.pt", imported["imported_checkpoint_sha256"])
        raw_import = read(
            raw / "Base/complete.json", imported["imported_completion_sha256"]
        )
        if (
            raw_import["complete"] is not True
            or raw_import["steps"] != 0
            or raw_import["selected_step"] != 0
            or raw_import["config_hash"] != raw_hash
            or raw_import["best_sha256"] != imported["imported_checkpoint_sha256"]
        ):
            raise ValueError("raw import no longer matches preparation")
        original_base = authenticate(
            original / "Base/best.pt", imported["source_checkpoint_sha256"]
        )
        alignment, state = training(
            raw,
            "alignment_v1",
            raw_hash,
            imported["imported_checkpoint_sha256"],
            5500,
            250,
        )
        training(original, "post_v1", digest(original_id), original_base, 300, 50)
        if status["training"] != alignment:
            raise ValueError("status and completion disagree")
        origin = {
            "source_checkpoint": str((raw / "alignment_v1/Data/best.pt").resolve()),
            "source_sha256": alignment["best_sha256"],
            "source_config_hash": raw_hash,
            "completion_sha256": inputs[str(raw / "alignment_v1/Data/complete.json")],
            "protocol_sha256": inputs[str(raw / "alignment_v1/protocol.json")],
            "spent_alignment_updates": 5500,
            "selected_alignment_step": alignment["selected_step"],
            "sampling_steps": 8,
            "endpoint": endpoint,
        }
        expected_filtered = {
            **raw_id,
            "config": {**raw_id["config"], "filtered_source": origin},
        }
        if (
            filter_id != expected_filtered
            or status["filtered_config_hash"] != filter_hash
        ):
            raise ValueError("filtered source definition changed")
        complete = read(
            filtered / "Base/complete.json", status["filtered_import_sha256"]
        )
        if (
            complete["complete"] is not True
            or complete["origin_kind"] != "authenticated_filtered_alignment_import"
            or complete["origin"] != origin
            or complete["config_hash"] != filter_hash
            or complete["steps"] != 0
            or complete["selected_step"] != 0
            or complete["seconds"] != 0
        ):
            raise ValueError("filtered import/acquisition provenance changed")
        authenticate(filtered / "Base/best.pt", complete["best_sha256"])
        filtered_state = torch.load(
            filtered / "Base/best.pt", map_location="cpu", weights_only=False
        )
        if (
            filtered_state["config_hash"] != filter_hash
            or filtered_state["step"] != 0
            or filtered_state["parent_sha256"] != alignment["best_sha256"]
            or filtered_state["origin"] != origin
            or filtered_state["model_state"].keys() != state["model_state"].keys()
            or any(
                not torch.equal(filtered_state["model_state"][k], v)
                for k, v in state["model_state"].items()
            )
        ):
            raise ValueError("filtered import weights or checkpoint identity changed")
        del state, filtered_state
        with h5py.File(config["data"]["path"], "r") as dataset:
            indices = dataset["splits/validation"][:].tolist()
            ids = [str(int(dataset["trajectory_id"][i])) for i in indices]
        if (
            indices != original_id["splits"]["validation"]
            or ids != plan["validation_trajectory_ids"]
            or ids != imported["validation_trajectory_ids"]
        ):
            raise ValueError("dataset validation cohort changed")
        records[seed] = {}
        for arm, value in status["evaluations"].items():
            path = folder / "validation" / f"{arm}.json"
            if Path(value["path"]).resolve() != path.resolve():
                raise ValueError("evaluation outside its fixed output role")
            sidecar = read(path.with_suffix(".sha256.json"))
            if sidecar["sha256"] != value["sha256"]:
                raise ValueError("status/evaluation checksum mismatch")
            record = read(path, value["sha256"])
            parent = (
                filtered
                if arm == "Filtered8"
                else original
                if arm.startswith("Archived")
                else raw
            )
            relative = (
                "post_v1/Data/best.pt"
                if arm.startswith("Archived")
                else "alignment_v1/Data/best.pt"
                if arm == "Aligned8"
                else "Base/best.pt"
            )
            checkpoint = parent / relative
            checkpoint_complete = read(checkpoint.with_name("complete.json"))
            expected = {
                "config_hash": filter_hash
                if arm == "Filtered8"
                else digest(original_id)
                if arm.startswith("Archived")
                else raw_hash,
                "checkpoint": relative,
                "checkpoint_sha256": authenticate(
                    checkpoint, checkpoint_complete["best_sha256"]
                ),
                "selected_step": checkpoint_complete["selected_step"],
                "dataset_sha256": imported["dataset_sha256"],
                "normalization_sha256": imported["normalizer_sha256"],
                "normalization_source_sha256": original_id[
                    "normalization_source_sha256"
                ],
                "sensor_protocol": original_id["sensor_protocol"],
                "sampling_steps": 8,
                "batch_size": 4,
                "mode": "smooth" if arm.endswith("+Filter") else "raw",
                "smoothing_grid": 32 if arm.endswith("+Filter") else None,
                "common_spatial_grids": [64, 128],
                "confirmation_claim": False,
            }
            if (
                any(record["identity"].get(k) != v for k, v in expected.items())
                or checkpoint_complete["complete"] is not True
            ):
                raise ValueError(
                    "evaluation source, conditioning, filter or checkpoint role changed"
                )
            authenticate(path.with_suffix(".examples.npz"), record["examples_sha256"])
            records[seed][arm] = record
        costs[str(seed)] = {
            "spent_updates": 5500,
            "selected_step": alignment["selected_step"],
            "noop": alignment["noop"],
            "recorded_training_seconds": alignment["seconds"],
            "training_batch_forward_calls": 49500,
            "total_invocation_seconds": status["total_invocation_seconds"],
            "peak_allocated_bytes": status["peak_allocated_bytes"],
            "evaluation_invocation_seconds": {
                k: v["evaluation_invocation_seconds"]
                for k, v in status["evaluations"].items()
            },
        }
    if len(execution_jobs) != 1:
        raise ValueError("sources must share the single declared allocation")
    result = analyze(
        records,
        {
            "seeds": [143, 144, 145, 146],
            "trajectory_ids": plan["validation_trajectory_ids"],
            "frames": plan["frames"],
            "draws": plan["draws"],
        },
    )
    for path, expected in inputs.items():
        if Path(path).suffix == ".json" and sha(path) != expected:
            raise ValueError("metadata changed during collection")
    return {
        "analysis": result,
        "execution_release_sha256": execution_hash,
        "allocation_job": next(iter(execution_jobs)),
        "records": records,
        "costs": costs,
        "input_sha256": inputs,
        "row_count": sum(
            len(r["rows"]) for arms in records.values() for r in arms.values()
        ),
        "confirmation_claim": False,
        "limits": "Four-source development; dataset split metadata checked, full dataset bytes not rehashed. Timer measures overlap; no complete campaign cost or pure inference latency.",
    }


def write_report(plan_path, imports_path, output, *, plan_sha256, imports_sha256):
    plan_path, imports_path, output = Path(plan_path), Path(imports_path), Path(output)
    if output.exists():
        raise FileExistsError("use a fresh report output")
    if sha(plan_path) != plan_sha256 or sha(imports_path) != imports_sha256:
        raise ValueError("prepared plan/import identity changed")
    plan = json.loads(plan_path.read_text())
    result = collect(plan, json.loads(imports_path.read_text()))
    result["input_sha256"].update(
        {str(plan_path): plan_sha256, str(imports_path): imports_sha256}
    )
    output.mkdir(parents=True)
    (output / "inputs").mkdir()
    result["input_copies"] = {}
    for path, digest_value in result["input_sha256"].items():
        if Path(path).suffix in {".py", ".json", ".md", ".sh", ".cpp"}:
            destination = Path("inputs") / (digest_value + Path(path).suffix)
            if sha(path) != digest_value:
                raise ValueError("input changed before archival")
            shutil.copyfile(path, output / destination)
            result["input_copies"][path] = str(destination)
    shutil.copyfile(plan_path, output / "plan.json")
    shutil.copyfile(imports_path, output / "imports.json")
    for name in (
        "collect_replication.py",
        "frozen_analysis.py",
        "verify_replication.py",
    ):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    (output / "analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    receipt = {
        "analysis_sha256": sha(output / "analysis.json"),
        "plan_sha256": plan_sha256,
        "imports_sha256": imports_sha256,
        "row_count": result["row_count"],
        "artifacts": {
            str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()
        },
        "confirmation_claim": False,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--imports", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--imports-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = write_report(
        args.plan,
        args.imports,
        args.output,
        plan_sha256=args.plan_sha256,
        imports_sha256=args.imports_sha256,
    )
    print(json.dumps({k: v for k, v in receipt.items() if k != "artifacts"}))


if __name__ == "__main__":
    main()
