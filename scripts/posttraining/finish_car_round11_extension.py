#!/usr/bin/env python3
"""Finish cached epoch-1500 companions, matched readout and closed R11 costs.

Run only after the extension coordinator's terminal event. This script has no
model generation, training, GPU lease, device probe or retry command.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "authorization", "pipeline", "output-dir", "analysis-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--validation-readout", type=Path,
        help="Reuse an already completed extension readout after a CPU interruption")
    parser.add_argument("--cpu-receipt", type=Path, action="append", default=[],
        help="Preserve terminal failed/reused CPU attempt timers without repeating their work")
    args = parser.parse_args()
    if any(os.environ.get(name) for name in ("CAR_ROUND11_LEASE_TOKEN", "CAR_ROUND10_LEASE_TOKEN")):
        raise ValueError("release all GPU leases before the cached terminal CPU package")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    checkout = Path(os.environ["CAR_REPO_ROOT"]).resolve(strict=True)
    campaign = args.campaign.resolve(strict=True)
    authorization = json.loads(args.authorization.read_text())
    common_ref = authorization["operational_code"]["car_round11_extension.py"]
    common_path = Path(common_ref["path"]).resolve(strict=True)
    import hashlib
    if hashlib.sha256(common_path.read_bytes()).hexdigest() != common_ref["sha256"]:
        raise ValueError("the frozen extension admission adapter changed")
    spec = importlib.util.spec_from_file_location("frozen_round11_extension_admission", common_path)
    admission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(admission)
    contract = admission.validate_extension(campaign, args.authorization)
    pipeline = args.pipeline.resolve(strict=True)
    parent = admission.load(pipeline / "receipt.json")
    refs = admission.load(admission.checked(parent["report_refs"]))
    if (not pipeline.is_relative_to(campaign / "operations/Extension1500_v1")
            or parent.get("schema") != "car_round11_extension1500_pipeline_v1"
            or parent.get("status") != "completed" or parent.get("target_epoch") != 1500
            or parent.get("hard_learning_stop_epoch") != 1500 or parent.get("learning_queued") is not False
            or parent.get("authorization") != contract["authorization"]
            or refs.get("status") != "completed" or refs.get("authorization") != contract["authorization"]):
        raise ValueError("completed hard-stopped epoch-1500 pipeline required; do not inspect an ongoing run")
    training = admission.load(admission.checked(refs["training_result"]))
    admission.validate_endpoint(contract, training, 1500)
    if admission.reference(Path(contract["run_dir"]) / "checkpoints/last.pt")["sha256"] != training["checkpoint"]["sha256"]:
        raise ValueError("last checkpoint differs from the completed epoch-1500 state")
    ledger = admission.load(campaign / "operations/gpu_ledger.json")
    if ledger.get("active"):
        raise ValueError("closed GPU ledger required for the final CPU queue-tail measurement")
    output, analysis = args.output_dir.resolve(), args.analysis_dir.resolve()
    if (not output.is_relative_to(campaign / "operations/Extension1500_v1")
            or analysis == campaign / "assessment/analysis"
            or not analysis.is_relative_to(campaign / "assessment/analysis")):
        raise ValueError("use new campaign-owned CPU and analysis attempts")
    output.mkdir(parents=True, exist_ok=False)
    analysis.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(checkout / "src"), str(checkout)]
    from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
    from scripts.analysis import car_round11_closeout_readout as closeout
    from scripts.analysis import car_round11_learning_readout as learning

    def load(path):
        return admission.load(path)
    def ref(path):
        return admission.reference(path)
    def checked(item):
        return admission.checked(item)
    began = time.time()
    receipt_path = output / "receipt.json"
    receipt = {"schema": "car_round11_extension1500_cpu_pipeline_v1", "status": "running",
        "authorization": contract["authorization"], "pipeline": ref(pipeline / "receipt.json"),
        "code": ref(__file__), "learning_queued": False, "hard_learning_stop_epoch": 1500,
        "gpu_work": False, "cpu_inside_gpu_lease": False, "cpu_scoring_workers": 1, "cpu_threads": 2,
        "start_unix": began, "stages": [], "test_locked": True}
    def timed(label, function):
        start, cpu, children = time.time(), time.process_time(), resource.getrusage(resource.RUSAGE_CHILDREN)
        timer = {"schema": "car_round11_extension1500_cpu_stage_v1", "status": "failed", "label": label,
            "start_unix": start, "cpu_inside_gpu_lease": False, "lease_token": None, "covers": [], "test_locked": True}
        try:
            value = function(timer)
            timer["status"] = "completed"
            return value
        except BaseException as exc:
            timer.update(error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            timer.update(end_unix=time.time(), wall_seconds=time.time() - start,
                cpu_seconds=time.process_time() - cpu + after.ru_utime + after.ru_stime - children.ru_utime - children.ru_stime)
            atomic_json(output / f"{label}.json", timer)
            receipt["stages"].append(ref(output / f"{label}.json"))
            atomic_json(receipt_path, receipt)
    try:
        atomic_json(receipt_path, receipt)
        old_cost_path = campaign / "assessment/analysis/Terminal1000_Closeout_v1/cost.json"
        old_cost = load(old_cost_path)
        if old_cost.get("schema") != "car_round11_closed_cost_v1" or old_cost.get("status") != "closed":
            raise ValueError("the preserved terminal1000 cost snapshot is required for prior CPU accounting")
        old_readout = campaign / "assessment/analysis/Review1000_LastBest_v1/readout.json"
        prior = load(old_readout)
        assessments = [checked(row["receipt"]) for row in prior["endpoints"] if row.get("kind") == "round11"]
        tasks = [checked(row["tasks"]["receipt"]) for row in prior["endpoints"]
                 if row.get("kind") == "round11" and row["tasks"].get("status") == "completed"]
        for item in refs["validations"]:
            event = load(checked(item))
            if event.get("status") != "completed" or event.get("epoch") not in (1250, 1500):
                raise ValueError("both required extension VALIDATION events must be complete")
            assessments.append(checked(event["assessment"])); tasks.append(checked(event["tasks"]))
        if args.validation_readout:
            validation_path = args.validation_readout.resolve(strict=True)
            validation = load(validation_path)
            if validation.get("inputs", {}).get("extension_authorization") != contract["authorization"]:
                raise ValueError("reused readout does not bind this extension")
            endpoints = [row for row in validation["endpoints"] if row.get("kind") == "round11"]
            actual = {(row["receipt"]["path"], row["receipt"]["sha256"]) for row in endpoints}
            expected = {(str(path), ref(path)["sha256"]) for path in assessments}
            actual_tasks = {(row["tasks"]["receipt"]["path"], row["tasks"]["receipt"]["sha256"])
                for row in endpoints if row["tasks"].get("status") == "completed"}
            expected_tasks = {(str(path), ref(path)["sha256"]) for path in tasks}
            if actual != expected or actual_tasks != expected_tasks:
                raise ValueError("reused readout must contain every intended old/new assessed checkpoint and task receipt")
            closeout.terminal_validation(validation, arm=admission.ARM, epoch=1500, checkpoint=training["checkpoint"])
        else:
            validation_path = analysis / "readout.json"
            def readout(_timer):
                value = learning.build(campaign, assessments, tasks,
                    extension_authorization=args.authorization)
                atomic_json(validation_path, value)
                return value
            validation = timed("validation_readout", readout)
        transfer_path = checked(refs["terminal_transfer"])
        wrapper = load(transfer_path)
        legacy = load(checked(wrapper["legacy_engine_result"]))
        transfer_attempt = checked(legacy["plan"]).parent
        completion_path = checked(refs["terminal_generation_completion"])
        completion = load(completion_path)
        command = completion.get("command", [])
        if (completion.get("status") != "completed" or completion.get("exit_code") != 0
                or completion.get("phase") != "assessment" or "generate" not in command
                or Path(command[command.index("--attempt") + 1]).resolve() != transfer_attempt
                or not 0 < completion.get("end_unix", 0) <= began):
            raise ValueError("terminal TRAIN generation completion must define the actual final-tail start")
        before = {path.resolve() for path in (transfer_attempt / "state_readout_timings").glob("*.json")}
        position_existed = (transfer_attempt / "position_readout.json").is_file()
        def companions(timer):
            try:
                value = closeout.transfer_readout(campaign, validation_path, transfer_path,
                    arm=admission.ARM, epoch=1500, cache_pins=closeout.inherited_transfer_cache(campaign),
                    extension_authorization=args.authorization)
                atomic_json(analysis / "transfer.json", value)
                return value
            finally:
                created = sorted({path.resolve() for path in (transfer_attempt / "state_readout_timings").glob("*.json")} - before)
                if not position_existed and (transfer_attempt / "position_readout.json").is_file():
                    created.append(transfer_attempt / "position_readout.json")
                timer["covers"] = [ref(path) for path in created]
        transfer = timed("companions", companions)
        ended = time.time()
        tail_timers = [output / "companions.json", *args.cpu_receipt]
        if not args.validation_readout:
            tail_timers.append(output / "validation_readout.json")
        for stage_ref in parent["stages"]:
            path = checked(stage_ref)
            if load(path)["label"] == "Terminal1500_Score":
                tail_timers.append(path)
        active = []
        for path in dict.fromkeys(Path(path).resolve(strict=True) for path in tail_timers):
            value = load(path)
            if (value.get("cpu_inside_gpu_lease") is False
                    and completion["end_unix"] <= value.get("start_unix", 0)
                    and value.get("end_unix", ended + 1) <= ended):
                active.append({"receipt": ref(path), "wall_seconds": value.get("wall_seconds"),
                    "cpu_seconds": value.get("cpu_seconds")})
        known_wall = sum(row["wall_seconds"] for row in active if isinstance(row["wall_seconds"], (int, float)))
        tail = {"schema": "car_round11_final_cpu_tail_v1", "status": "completed", "test_locked": True,
            "extension_authorization": contract["authorization"], "cpu_inside_gpu_lease": False,
            "terminal": transfer["terminal"], "generation_completion": ref(completion_path),
            "start_unix": completion["end_unix"], "end_unix": ended,
            "cpu_queue_tail_seconds": ended - completion["end_unix"],
            "scope": "Elapsed terminal TRAIN generation lease completion through required cached TRAIN/VALIDATION readout and State/position companions, including scoring and any interruption; excludes later cost/report bookkeeping.",
            "active_cpu_timers": active, "active_cpu_wall_seconds_known": known_wall,
            "unattributed_elapsed_seconds": max(0, ended - completion["end_unix"] - known_wall),
            "elapsed_scope_note": "Unattributed elapsed time can include queue/interruption, orchestration and missing CPU clocks; it is not all asserted idle time.",
            "active_companion_timing": ref(output / "companions.json"),
            "active_readout_timing": ref(output / "validation_readout.json") if not args.validation_readout else None}
        atomic_json(output / "final_cpu_tail.json", tail)
        snapshot = analysis / "gpu_ledger_snapshot.json"
        snapshot.write_bytes((campaign / "operations/gpu_ledger.json").read_bytes())
        extras = [checked(row["receipt"]) for row in old_cost["cpu_timings"]
                  if row["kind"] == "explicit_cpu_attempt"]
        extras += [output / "companions.json", *args.cpu_receipt]
        if not args.validation_readout:
            extras.append(output / "validation_readout.json")
        for stage_ref in parent["stages"]:
            path = checked(stage_ref)
            if load(path)["label"].endswith("Prepare"):
                extras.append(path)
        # Failed/cached historical500 remains represented by its preserved
        # explicit timers. Adding it again as an automatic transfer would count
        # the old outer score timer and nested score twice.
        prior_transfer = campaign / "assessment/Progressive100_MemberMSE03_BaseShape_Epoch1000_Terminal_TRAIN800_v1/round11_transfer.json"
        initial_sequences = [campaign / "operations/sequences" / name / "receipt.json" for name in (
            "Parallel_MemberMSE05_InitialComparison_v1", "Parallel_MemberMSE03_InitialComparison_v1")]
        def cost(_timer):
            value = closeout.closed_costs(campaign, snapshot, assessments=assessments, tasks=tasks,
                transfers=[prior_transfer, transfer_path], sequences=initial_sequences,
                cpu_receipts=extras, final_cpu_tail=output / "final_cpu_tail.json", terminal=transfer["terminal"],
                extension_authorization=args.authorization)
            value.update(previous_cost=ref(old_cost_path), ledger_source=ref(campaign / "operations/gpu_ledger.json"))
            atomic_json(analysis / "cost.json", value)
            return value
        timed("closed_cost", cost)
        report_refs = {"schema": "car_round11_extension1500_final_refs_v1", "status": "completed",
            "authorization": contract["authorization"], "validation": ref(validation_path), "transfer": ref(analysis / "transfer.json"),
            "cost": ref(analysis / "cost.json"), "final_cpu_tail": ref(output / "final_cpu_tail.json"),
            "training_result": refs["training_result"], "actual_last_checkpoint": training["checkpoint"],
            "preferred_assessed": None, "candidate_ages": [300, 500, 1000, 1250, 1500],
            "learning_queued": False, "hard_learning_stop_epoch": 1500, "test_locked": True}
        atomic_json(output / "report_refs.json", report_refs)
        receipt.update(status="completed", report_refs=ref(output / "report_refs.json"))
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc),
            disposition="Preserve this CPU attempt and cached outputs. Diagnose without GPU inference or learning.")
        raise
    finally:
        receipt.update(end_unix=time.time(), wall_seconds=time.time() - began)
        atomic_json(receipt_path, receipt)
    print(output / "report_refs.json", flush=True)


if __name__ == "__main__":
    main()
