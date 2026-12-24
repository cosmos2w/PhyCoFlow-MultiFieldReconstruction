"""Bind a completed Round 10 endpoint to exact, closed journal prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from scripts.analysis.car_round8_cached_summary import checked_ref, ref

STATIC_FILES = ("resolved_config.yaml", "logs/recording_definitions.json",
                "logs/score_component_recording_definitions.json")
JOURNALS = ("logs/history.jsonl", "logs/epoch_timing.jsonl",
            "logs/epoch_calibrated_pi_updates.jsonl", "logs/score_components.jsonl",
            "logs/scalable_updates.jsonl", "metrics/training_coupling.jsonl")


def _identity(endpoint):
    training, plan = endpoint["training"], endpoint["plan"]
    age, arm = endpoint["epoch"], endpoint["arm"]
    if (training.get("schema") != "car_round10_training_result_v1"
            or training.get("target_reached") is not True or training.get("test_locked") is not True
            or not isinstance(age, int) or isinstance(age, bool) or age <= 0
            or training.get("reporting_epoch") != age or training.get("target_epoch") != age
            or training.get("arm") != arm or not isinstance(arm, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", arm)):
        raise ValueError("a completed literal-age Round 10 endpoint is required")
    training_ref, assessment_ref = plan["round10_training_result"], endpoint.get("wrapper")
    if json.loads(checked_ref(training_ref).read_text()) != training:
        raise ValueError("training result differs from its completed receipt")
    if assessment_ref is not None:
        assessment = json.loads(checked_ref(assessment_ref).read_text())
        if assessment.get("status") != "completed" or assessment.get("epoch") != age or assessment.get("arm") != arm:
            raise ValueError("completed assessment and endpoint identity differ")
    checkpoint = plan["checkpoint"]
    if (not training.get("checkpoint", {}).get("sha256")
            or training["checkpoint"]["sha256"] != checkpoint.get("sha256")
            or not training.get("saved_config", {}).get("sha256")):
        raise ValueError("endpoint checkpoint or saved configuration identity is missing")
    return {"arm": arm, "epoch": age, "global_step": training["global_step"],
            "original_run": str(Path(training["run_dir"]).resolve()),
            "training_result": training_ref, "checkpoint": training["checkpoint"],
            "saved_config_sha256": training["saved_config"]["sha256"]}


def _column_names(definition, type_key):
    columns = definition.get("columns")
    if not isinstance(columns, list) or not all(
            isinstance(column, dict)
            and all(isinstance(column.get(key), str) and column[key]
                    for key in ("name", type_key, "units", "meaning"))
            for column in columns):
        raise ValueError("saved typed recording columns are required")
    names = [column["name"] for column in columns]
    if len(names) != len(set(names)) or not isinstance(definition.get("accumulation_order"), list):
        raise ValueError("saved recording columns or accumulation order are invalid")
    return set(names)


def _copy_static(source, destination, relative):
    raw = (source / relative).read_bytes()
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
    return {"source_path": str((source / relative).resolve()), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _copy_journal(source, destination, relative, *, first, last, index, check):
    source_path, target = source / relative, destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with source_path.open("rb") as incoming, target.open("xb") as outgoing:
        for expected in range(first, last + 1):
            raw = incoming.readline()
            if not raw or not raw.endswith(b"\n"):
                raise ValueError(f"incomplete {relative} at {index} {expected}")
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as error:
                raise ValueError(f"invalid {relative} at {index} {expected}") from error
            if not isinstance(row, dict) or row.get(index) != expected:
                raise ValueError(f"noncontiguous {relative} at {index} {expected}")
            check(row, expected)
            outgoing.write(raw)
            digest.update(raw)
            size += len(raw)
    return {"source_path": str(source_path.resolve()), "bytes": size, "lines": max(0, last - first + 1),
            "first_" + index: first if last >= first else None, "last_" + index: last if last >= first else None,
            "sha256": digest.hexdigest()}


def _completed_lease(original, token):
    if not token:
        return None
    for parent in (original, *original.parents):
        directory = parent / "operations/completions"
        if directory.is_dir():
            path = directory / f"{token}.json"
            if path.is_file():
                receipt = json.loads(path.read_text())
                if receipt.get("status") == "completed":
                    return {"receipt": ref(path), "device": receipt.get("device")}
            break
    return None


def capture_history_prefix(endpoint, prefix_root):
    """Create or verify one no-overwrite prefix after a completed endpoint signal.

    Every source JSONL read stops immediately after the target line. Reusing an
    accepted prefix verifies the closed files and never reopens source journals.
    """
    identity = _identity(endpoint)
    source = Path(identity["original_run"])
    root = Path(prefix_root).resolve()
    if root == source or source in root.parents:
        raise ValueError("prefix directory must be outside the original run")
    destination = root / f"{identity['arm']}_Epoch{identity['epoch']:03d}"
    manifest_path = destination / "capture_receipt.json"
    if destination.exists():
        if not manifest_path.is_file():
            raise ValueError(f"existing prefix is incomplete; preserved at {destination}")
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("schema") != "car_round10_history_prefix_v1" or manifest.get("status") != "completed"
                or manifest.get("identity") != identity
                or set(manifest.get("files", {})) != set(STATIC_FILES + JOURNALS)):
            raise ValueError(f"existing prefix has a different identity; preserved at {destination}")
        for relative, saved in manifest["files"].items():
            target = destination / relative
            if not target.is_file() or ref(target)["sha256"] != saved["sha256"] or target.stat().st_size != saved["bytes"]:
                raise ValueError(f"existing prefix file changed: {target}")
        lease = manifest.get("completed_lease")
        if lease is not None:
            checked_ref(lease["receipt"])
        return destination, manifest

    root.mkdir(parents=True, exist_ok=True)
    destination.mkdir()  # Exclusive: even failed partial captures are never overwritten.
    files = {relative: _copy_static(source, destination, relative) for relative in STATIC_FILES}
    if files["resolved_config.yaml"]["sha256"] != identity["saved_config_sha256"]:
        raise ValueError("saved configuration differs from the completed endpoint")
    config = yaml.safe_load((destination / "resolved_config.yaml").read_text())
    steps = config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"]
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0 or identity["global_step"] != identity["epoch"] * steps:
        raise ValueError("completed endpoint and saved reporting clock disagree")
    history_defs = json.loads((destination / "logs/recording_definitions.json").read_text())
    component_defs = json.loads((destination / "logs/score_component_recording_definitions.json").read_text())
    history_columns = _column_names(history_defs, "type")
    component_columns = _column_names(component_defs, "dtype")
    if not isinstance(history_defs.get("loss_component_accumulation_order"), list):
        raise ValueError("saved loss-component accumulation order is required")  # noqa: TRY004  # Invalid protocol/schema types retain the public ValueError contract.
    start = component_defs.get("start_step")
    if (not isinstance(start, int) or isinstance(start, bool) or start < 0
            or start > identity["global_step"] or start % steps or component_defs.get("steps_per_epoch") != steps):
        raise ValueError("saved component recording clock is incompatible")

    def history_check(row, epoch):
        if (set(row) != history_columns or row.get("step") != epoch * steps
                or row.get("epoch_complete") is not True or row.get("batches") != steps):
            raise ValueError(f"incomplete history epoch {epoch}")

    def timing_check(row, epoch):
        if (row.get("step") != epoch * steps or row.get("complete_epoch_duration") is not True
                or row.get("accepted_updates") != steps):
            raise ValueError(f"incomplete timing epoch {epoch}")

    def component_check(row, step):
        if not isinstance(row.get("values"), dict) or set(row["values"]) != component_columns:
            raise ValueError(f"component definitions differ at step {step}")

    def scalable_check(row, step):
        if row.get("update_accepted") is not True:
            raise ValueError(f"scalable action {step} was not accepted")

    def coupling_check(row, step):
        if row.get("accepted") is not True or not isinstance(row.get("sample_ids"), list):
            raise ValueError(f"missing accepted coupling evidence at step {step}")

    def no_extra_check(row, step):
        return None

    specifications = (
        (JOURNALS[0], 1, identity["epoch"], "epoch", history_check),
        (JOURNALS[1], 1, identity["epoch"], "epoch", timing_check),
        (JOURNALS[2], 1, identity["global_step"], "step", no_extra_check),
        (JOURNALS[3], start + 1, identity["global_step"], "step", component_check),
        (JOURNALS[4], 1, identity["global_step"], "step", scalable_check),
        (JOURNALS[5], 1, identity["global_step"], "step", coupling_check),
    )
    for relative, first, last, index, check in specifications:
        files[relative] = _copy_journal(source, destination, relative, first=first, last=last, index=index, check=check)
    training = endpoint["training"]
    manifest = {"schema": "car_round10_history_prefix_v1", "status": "completed", "identity": identity,
                "steps_per_epoch": steps, "files": files,
                "capture_assessment": endpoint.get("wrapper"),
                "runtime_device": training.get("execution_environment", {}).get("runtime_device"),
                "completed_lease": _completed_lease(source, training.get("lease_token")),
                "scope": "Exact source bytes through the completed endpoint; no later journal rows read."}
    with manifest_path.open("xb") as stream:
        stream.write((json.dumps(manifest, indent=2) + "\n").encode())
    return destination, manifest


def round10_training_history(endpoint, prefix_root, original_history=None):
    """Bind the existing history reader to an accepted, closed prefix."""
    if original_history is None:
        from scripts.analysis import car_round9_learning_readout as engine
        original_history = engine.training_history
    prefix, manifest = capture_history_prefix(endpoint, prefix_root)
    bound = dict(endpoint, training=dict(endpoint["training"], run_dir=str(prefix)))
    history = original_history(bound)
    history["original_run"] = manifest["identity"]["original_run"]
    history["history_prefix"] = ref(prefix / "capture_receipt.json")
    history["endpoint_assessment"] = endpoint.get("wrapper")
    history["recorded_runtime_device"] = manifest["runtime_device"]
    lease = manifest["completed_lease"]
    history["latest_lease"] = lease["receipt"] if lease is not None else None
    history["latest_lease_device"] = lease["device"] if lease is not None else None
    return history


def _with_prefix_histories(prefix_root, callback):
    """Use prefixes only for R10 endpoints during this readout process."""
    from scripts.analysis import car_round9_learning_readout as engine
    original = engine.training_history

    def bound_history(endpoint):
        if endpoint["training"].get("schema") == "car_round10_training_result_v1":
            return round10_training_history(endpoint, prefix_root, original)
        return original(endpoint)

    engine.training_history = bound_history
    try:
        return callback()
    finally:
        engine.training_history = original


def build_readout_with_prefixes(args, prefix_root):
    from scripts.analysis import car_round10_learning_readout as readout
    return _with_prefix_histories(prefix_root, lambda: readout.build(args))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Capture before assessment: --history-prefix-dir DIR --capture-history TRAINING_RESULT. "
        "Run the existing readout against closed prefixes: --history-prefix-dir DIR --readout -- "
        "--campaign CAMPAIGN --assessment RECEIPT --output OUTPUT [other readout arguments]."))
    parser.add_argument("--history-prefix-dir", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--capture-history", type=Path, metavar="TRAINING_RESULT")
    operation.add_argument("--readout", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.capture_history:
        if remaining:
            parser.error("history capture accepts only --capture-history and --history-prefix-dir")
        training_path = args.capture_history.resolve(strict=True)
        training = json.loads(training_path.read_text())
        endpoint = {"arm": training["arm"], "epoch": training["target_epoch"], "training": training,
                    "plan": {"round10_training_result": ref(training_path), "checkpoint": training["checkpoint"]}}
        prefix, _ = capture_history_prefix(endpoint, args.history_prefix_dir)
        print(json.dumps({"status": "completed", "history_prefix": ref(prefix / "capture_receipt.json")}, indent=2))
        return
    if remaining and remaining[0] == "--":
        remaining = remaining[1:]
    if not remaining:
        parser.error("--readout requires the existing readout arguments after --")
    from scripts.analysis import car_round10_learning_readout as readout
    old_argv = sys.argv
    try:
        sys.argv = [str(Path(readout.__file__)), *remaining]
        _with_prefix_histories(args.history_prefix_dir, readout.main)
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
