#!/usr/bin/env python3
"""Admit the single user-authorized R11 last@1000 to epoch-1500 extension.

This is an operational envelope. It never edits the original matrix, saved
scientific configuration, selected-arm decision or qualified scientific code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

ARM = "Progressive100_MemberMSE03_BaseShape"
AGES = (1250, 1500)
FILES = ("car_round11_extension.py", "run_car_round11_extension.py",
         "assess_car_round11_extension.py", "sequence_car_round11_extension.py")
RESERVATIONS = {"learning_each": 27000, "validation_each": 300, "terminal_train": 900}


def reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked(item):
    path = Path(item["path"]).resolve(strict=True)
    if reference(path) != item:
        raise ValueError("immutable extension input changed: " + str(path))
    return path


def load(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def extension_matrix(original):
    """Only the separately authorized epoch envelope changes."""
    matrix = deepcopy(original)
    matrix["arms"] = {ARM: deepcopy(original["arms"][ARM])}
    matrix["arms"][ARM]["maximum_selected_age"] = 1500
    matrix["checkpoint_ages"] = sorted(set(original["checkpoint_ages"]) | set(AGES))
    matrix["maximum_selected_endpoint_epoch"] = 1500
    return matrix


def validate_extension(campaign, authorization, *, verify_capsule=True):
    """Validate files and exact lineage without importing or probing a GPU."""
    campaign = Path(campaign).resolve(strict=True)
    authorization = Path(authorization).resolve(strict=True)
    contract = load(authorization)
    if (not authorization.is_relative_to(campaign / "operations/Extension1500_v1")
            or contract.get("schema") != "car_round11_extension1500_authorization_v1"
            or contract.get("status") != "authorized" or contract.get("selected_arm") != ARM
            or contract.get("start_epoch") != 1000 or contract.get("review_epoch") != 1250
            or contract.get("through_epoch") != 1500 or contract.get("test_locked") is not True
            or contract.get("reservations_seconds") != RESERVATIONS
            or not contract.get("reason", "").strip() or not contract.get("evidence")):
        raise ValueError("the explicit selected03 last@1000 to 1500 authorization is required")
    for item in contract["evidence"]:
        checked(item)
    original_path = checked(contract["original_matrix"])
    matrix_path = checked(contract["extension_matrix"])
    original, matrix = load(original_path), load(matrix_path)
    if (original_path != campaign / "configs/run_matrix.json"
            or matrix_path.parent != campaign / "configs"
            or original.get("schema") != "car_round11_run_matrix_v1"
            or original.get("steps_per_epoch") != 12 or original.get("test_locked") is not True
            or original.get("validation_count") != 100 or original.get("validation_members") != 4
            or original["arms"][ARM].get("relative_member_mse_allowance") != .03
            or matrix != extension_matrix(original)):
        raise ValueError("extension matrix must preserve the exact original science and matched panels")
    selected_path = checked(contract["selected_continuation"])
    selected = load(selected_path)
    result_path = checked(contract["training_result"])
    source = load(result_path)
    run = Path(contract["run_dir"]).resolve(strict=True)
    checkpoint, saved = checked(contract["start_checkpoint"]), checked(contract["saved_config"])
    if (selected_path != campaign / "operations/selected_continuation.json"
            or not run.is_relative_to(campaign / "runs/formal" / ARM)
            or selected.get("selected_arm") != ARM or selected.get("run_dir") != str(run)
            or selected.get("matrix") != contract["original_matrix"]
            or selected.get("test_locked") is not True
            or source.get("schema") != "car_round11_training_result_v1"
            or source.get("target_reached") is not True or source.get("target_epoch") != 1000
            or source.get("global_step") != 12000 or source.get("reporting_epoch") != 1000
            or source.get("arm") != ARM or source.get("run_dir") != str(run)
            or source.get("test_locked") is not True
            or source.get("matrix") != contract["original_matrix"]
            or source.get("checkpoint") != contract["start_checkpoint"]
            or source.get("saved_config") != contract["saved_config"]
            or source.get("prepared_config") != original["arms"][ARM]["config"]
            or saved != run / "resolved_config.yaml"
            or not checkpoint.is_relative_to(run / "checkpoints")):
        raise ValueError("authorization must retain the literal completed selected03 epoch-1000 run and state")
    checked(original["arms"][ARM]["config"])
    receipt_path = checked(contract["code_receipt"])
    capsule = load(receipt_path)
    code = Path(capsule["code_root"]).resolve(strict=True)
    if (capsule.get("status") != "frozen" or receipt_path != code / "execution_receipt.json"
            or code != campaign / "sources/code/Qualified_InitialComparison_v1"):
        raise ValueError("the unchanged qualified capsule is required")
    if verify_capsule:
        for row in capsule["files"]:
            if reference(code / row["path"])["sha256"] != row["sha256"]:
                raise ValueError("qualified capsule changed: " + row["path"])
    operation_root = Path(contract["operational_root"]).resolve(strict=True)
    if set(contract["operational_code"]) != set(FILES):
        raise ValueError("all bounded extension adapters must be frozen in the authorization")
    for name, item in contract["operational_code"].items():
        if checked(item) != operation_root / name:
            raise ValueError("extension adapter escaped its frozen operational folder")
    contract = dict(contract, authorization=reference(authorization), code_root=str(code))
    return contract


def validate_segment(contract, result, target_epoch, *, checkpoint_ref=None):
    """Admit only 1000→1250 or 1250→1500 in this retained run."""
    if type(target_epoch) is not int or target_epoch not in AGES:
        raise ValueError("extension admits only epoch 1250 and the hard stop at 1500")
    start = 1000 if target_epoch == 1250 else 1250
    if (result.get("schema") != "car_round11_training_result_v1"
            or result.get("target_reached") is not True or result.get("target_epoch") != start
            or result.get("reporting_epoch") != start or result.get("global_step") != start * 12
            or result.get("arm") != ARM or result.get("run_dir") != contract["run_dir"]
            or result.get("saved_config") != contract["saved_config"]
            or result.get("test_locked") is not True):
        raise ValueError("extension segment requires the exact completed preceding milestone in the same run")
    expected_matrix = contract["original_matrix"] if start == 1000 else contract["extension_matrix"]
    matrix = load(checked(contract["extension_matrix"]))
    if result.get("matrix") != expected_matrix or result.get("prepared_config") != matrix["arms"][ARM]["config"]:
        raise ValueError("extension segment matrix differs")
    if start == 1000:
        if (result.get("checkpoint") != contract["start_checkpoint"]
                or result != load(checked(contract["training_result"]))):
            raise ValueError("extension must start from last@1000, not an earlier preferred checkpoint")
    elif result.get("extension_authorization") != contract["authorization"]:
        raise ValueError("1250 result does not bind this single extension authorization")
    checkpoint = checked(result["checkpoint"])
    if not checkpoint.is_relative_to(Path(contract["run_dir"]) / "checkpoints"):
        raise ValueError("segment checkpoint must remain inside the retained run")
    checked(result["saved_config"])
    # A preserved copy and last.pt may use different names, but both hashes
    # must be checked; content identity owns continuation, not path strings.
    if (checkpoint_ref is not None and checked(checkpoint_ref) != checkpoint
            and checkpoint_ref["sha256"] != result["checkpoint"]["sha256"]):
        raise ValueError("current checkpoint differs from the admitted retained state")
    return start


def validate_endpoint(contract, result, epoch):
    """Admit matched cached assessment only at the two authorized new ages."""
    if type(epoch) is not int or epoch not in AGES:
        raise ValueError("extension assessment admits only epochs 1250 and 1500")
    matrix = load(checked(contract["extension_matrix"]))
    if (result.get("schema") != "car_round11_training_result_v1"
            or result.get("target_reached") is not True or result.get("target_epoch") != epoch
            or result.get("global_step") != epoch * 12 or result.get("reporting_epoch") != epoch
            or result.get("arm") != ARM or result.get("run_dir") != contract["run_dir"]
            or result.get("saved_config") != contract["saved_config"]
            or result.get("prepared_config") != matrix["arms"][ARM]["config"]
            or result.get("matrix") != contract["extension_matrix"]
            or result.get("extension_authorization") != contract["authorization"]
            or result.get("test_locked") is not True):
        raise ValueError("extension assessment requires its exact completed same-run milestone")
    if not checked(result["checkpoint"]).is_relative_to(Path(contract["run_dir"]) / "checkpoints"):
        raise ValueError("assessed extension checkpoint escaped the retained run")
    checked(result["saved_config"])


def validate_recovery(contract, decision_path, previous_result_ref, target_epoch):
    """Require an explicit diagnosis binding the exact current partial state."""
    previous = load(checked(previous_result_ref))
    start = validate_segment(contract, previous, target_epoch)
    path = Path(decision_path).resolve(strict=True)
    decision = load(path)
    if (not path.is_relative_to(Path(contract["authorization"]["path"]).parent)
            or decision.get("schema") != "car_round11_extension1500_recovery_decision_v1"
            or decision.get("authorization") != contract["authorization"]
            or decision.get("previous_training_result") != previous_result_ref
            or decision.get("target_epoch") != target_epoch
            or decision.get("run_dir") != contract["run_dir"]
            or decision.get("test_locked") is not True
            or not decision.get("reason", "").strip() or not decision.get("evidence")):
        raise ValueError("partial extension recovery requires a separate exact-state diagnosis receipt")
    for item in decision["evidence"]:
        checked(item)
    retained = load(checked(decision["retained_state"]))
    step = retained.get("global_step")
    matrix = load(checked(contract["extension_matrix"]))
    if (retained.get("schema") != "car_round11_training_result_v1"
            or retained.get("arm") != ARM or retained.get("run_dir") != contract["run_dir"]
            or retained.get("target_epoch") != target_epoch
            or type(step) is not int or not start * 12 <= step <= target_epoch * 12
            or retained.get("reporting_epoch") != step / 12
            or retained.get("saved_config") != contract["saved_config"]
            or retained.get("matrix") != contract["extension_matrix"]
            or retained.get("prepared_config") != matrix["arms"][ARM]["config"]
            or retained.get("test_locked") is not True
            or decision.get("checkpoint") != retained.get("checkpoint")):
        raise ValueError("retained partial state differs from the authorized segment/run/configuration")
    checkpoint = checked(decision["checkpoint"])
    if (not checkpoint.is_relative_to(Path(contract["run_dir"]) / "checkpoints")
            or reference(Path(contract["run_dir"]) / "checkpoints/last.pt")["sha256"] != decision["checkpoint"]["sha256"]):
        raise ValueError("recovery requires the current exact checkpoint; never rewind to an earlier milestone")
    checked(contract["saved_config"])
    return step


def bootstrap(contract):
    """Import scientific modules only from the qualified, unchanged capsule."""
    code = Path(contract["code_root"])
    sys.path[:0] = [str(code / "src"), str(code)]
    return code


def budget_seconds(ledger):
    return sum(float(row.get("seconds", row.get("max_seconds", 0)))
               for row in [*ledger["closed"], *ledger["active"].values()])


def prepare(args):
    campaign = args.campaign.resolve(strict=True)
    # Policy admission remains separate from this scientific lineage envelope.
    result = load(args.training_result)
    original = checked(result["matrix"])
    target = campaign / "configs/Extension1500_v1_run_matrix.json"
    if args.output.exists() or target.exists():
        raise FileExistsError("preserve the previous extension authorization/matrix")
    operational_root = Path(__file__).resolve().parent
    record = {"schema": "car_round11_extension1500_authorization_v1", "status": "authorized",
        "selected_arm": ARM, "start_epoch": 1000, "review_epoch": 1250, "through_epoch": 1500,
        "run_dir": result["run_dir"], "training_result": reference(args.training_result),
        "start_checkpoint": result["checkpoint"], "saved_config": result["saved_config"],
        "original_matrix": reference(original), "selected_continuation": reference(campaign / "operations/selected_continuation.json"),
        "code_receipt": reference(args.code_receipt), "reason": args.reason.strip(),
        "evidence": [reference(path) for path in args.evidence], "reservations_seconds": RESERVATIONS,
        "operational_root": str(operational_root), "operational_code": {name: reference(operational_root / name) for name in FILES},
        "test_locked": True}
    write_new(target, extension_matrix(load(original)))
    record["extension_matrix"] = reference(target)
    write_new(args.output, record)
    contract = validate_extension(campaign, args.output)
    validate_segment(contract, result, 1250, checkpoint_ref=reference(Path(record["run_dir"]) / "checkpoints/last.pt"))
    print(args.output, flush=True)


def record_recovery(args):
    contract = validate_extension(args.campaign, args.authorization)
    retained = load(args.retained_state)
    decision = {"schema": "car_round11_extension1500_recovery_decision_v1",
        "authorization": contract["authorization"], "previous_training_result": reference(args.previous_training_result),
        "retained_state": reference(args.retained_state), "checkpoint": retained["checkpoint"],
        "run_dir": contract["run_dir"], "target_epoch": args.through_epoch,
        "reason": args.reason.strip(), "evidence": [reference(path) for path in args.evidence], "test_locked": True}
    write_new(args.output, decision)
    validate_recovery(contract, args.output, decision["previous_training_result"], args.through_epoch)
    print(args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("training-result", "code-receipt", "authorization", "retained-state", "previous-training-result"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--evidence", type=Path, nargs="+", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--record-recovery", action="store_true")
    parser.add_argument("--through-epoch", type=int, choices=AGES)
    args = parser.parse_args()
    required = (("authorization", "retained_state", "previous_training_result", "through_epoch")
                if args.record_recovery else ("training_result", "code_receipt"))
    if any(getattr(args, name) is None for name in required):
        parser.error("missing required arguments for this preparation/recovery command: " + ", ".join(required))
    (record_recovery if args.record_recovery else prepare)(args)


if __name__ == "__main__":
    main()
