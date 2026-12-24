"""Authenticate completed trial files before analysis; no model or GPU execution."""

import hashlib
import json
from pathlib import Path

from analysis import analyze

TRAINED_ARMS = ("Align32", "Align8_updates", "Align8_calls")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def completed_statuses(root):
    statuses = {}
    for arm in TRAINED_ARMS:
        path = Path(root) / arm / "trial_status.json"
        status = json.loads(path.read_text())
        if status.get("complete") is not True or status.get("state") != "complete":
            raise ValueError(f"{arm} is not complete")
        statuses[arm] = status
    return statuses


def collect(plan):
    root = Path(plan["root"])
    statuses = completed_statuses(root)
    inputs = {}

    def read(path, expected_sha=None):
        path = Path(path)
        actual = sha(path)
        if expected_sha is not None and expected_sha != actual:
            raise ValueError(f"artifact checksum mismatch: {path}")
        inputs[str(path)] = actual
        return json.loads(path.read_text())

    for path, expected_sha in plan["files"].items():
        if sha(path) != expected_sha:
            raise ValueError(f"locked input changed: {path}")
        inputs[path] = expected_sha
    release = read(plan["release"], plan["release_sha256"])
    for path, expected_sha in release["files"].items():
        if sha(path) != expected_sha:
            raise ValueError(f"trial release changed: {path}")
        inputs[path] = expected_sha
    settings = read(release["settings"])
    imports = read(plan["imports_receipt"])["imports"]
    records, costs = {}, {}

    def evaluation(path, *, checksum=None, checkpoint_root, mode, steps, config_hash):
        sidecar = read(Path(path).with_suffix(".sha256.json"))["sha256"]
        if checksum is not None and sidecar != checksum:
            raise ValueError("status/evaluation checksum mismatch")
        record = read(path, sidecar)
        ident = record["identity"]
        if (
            ident["mode"] != mode
            or ident["smoothing_grid"] != (32 if mode == "smooth" else None)
            or ident["sampling_steps"] != steps
            or ident["config_hash"] != config_hash
        ):
            raise ValueError("sampler, smoothing or source identity mismatch")
        checkpoint = Path(checkpoint_root) / ident["checkpoint"]
        if sha(checkpoint) != ident["checkpoint_sha256"]:
            raise ValueError("evaluation checkpoint changed")
        inputs[str(checkpoint)] = ident["checkpoint_sha256"]
        complete = read(checkpoint.parent / "complete.json")
        if (
            complete.get("complete") is not True
            or complete["best_sha256"] != ident["checkpoint_sha256"]
            or complete["selected_step"] != ident["selected_step"]
        ):
            raise ValueError("evaluation/completion identity mismatch")
        example = Path(path).with_suffix(".examples.npz")
        if sha(example) != record["examples_sha256"]:
            raise ValueError("example archive checksum mismatch")
        inputs[str(example)] = record["examples_sha256"]
        return record

    for arm, status in statuses.items():
        read(root / arm / "trial_status.json")
        if (
            status["release_sha256"] != plan["release_sha256"]
            or status["confirmation_claim"] is not False
        ):
            raise ValueError("training status release mismatch")
        profile = root / arm / "alignment_v1"
        complete = read(profile / "Data/complete.json")
        protocol = read(profile / "protocol.json")
        imported = imports[arm]
        if (
            status["training"] != complete
            or complete["steps"] != settings["arms"][arm]["post"]["steps"]
            or complete["post_hash"] != digest(protocol)
            or complete["arm"] != "Data"
            or complete["terms"] != []
            or complete["weight"] != 0
            or complete["source_sha256"] != imported["checkpoint_sha256"]
            or complete["noop"] != (complete["selected_step"] == 0)
            or protocol["config_hash"] != imported["config_hash"]
            or protocol["settings"] != settings["arms"][arm]["post"]
        ):
            raise ValueError(f"{arm}: changed training or selection contract")
        history = read(profile / "Data/history.json")
        if [row["step"] for row in history] != list(
            range(
                0,
                complete["steps"] + 1,
                settings["arms"][arm]["post"]["validate_every"],
            )
        ):
            raise ValueError(f"{arm}: incomplete checkpoint-selection history coverage")
        best = min(history, key=lambda h: h["validation_mse"])
        if (
            best["step"] != complete["selected_step"]
            or best["validation_mse"] != complete["best_validation_mse"]
        ):
            raise ValueError(f"{arm}: selected checkpoint differs from MSE rule")
        costs[arm] = {
            "spent_updates": complete["steps"],
            "selected_step": complete["selected_step"],
            "noop": complete["noop"],
            "recorded_training_seconds": complete["seconds"],
            "training_batch_forward_calls": settings["arms"][arm][
                "training_batch_forward_calls"
            ],
            "denoiser_calls_per_IC_two_draws_three_frames": settings["arms"][arm][
                "sampling_steps"
            ]
            * 6,
            "peak_allocated_bytes": status["peak_allocated_bytes"],
            "final_invocation_seconds": status["invocation_seconds"],
        }
        if set(status["evaluations"]) != {"Frozen", "Aligned", "Aligned+Smoothing32"}:
            raise ValueError("all frozen/raw/smoothing evaluations required")
        for label, item in status["evaluations"].items():
            mode = "smooth" if label.endswith("Smoothing32") else "raw"
            record = evaluation(
                item["path"],
                checksum=item["sha256"],
                checkpoint_root=root / arm,
                mode=mode,
                steps=settings["arms"][arm]["sampling_steps"],
                config_hash=imported["config_hash"],
            )
            expected_checkpoint = (
                "Base/best.pt" if label == "Frozen" else "alignment_v1/Data/best.pt"
            )
            if record["identity"]["checkpoint"] != expected_checkpoint:
                raise ValueError("wrong frozen or trained checkpoint role")
            if label == "Frozen":
                if (
                    record["identity"]["checkpoint_sha256"]
                    != imported["checkpoint_sha256"]
                ):
                    raise ValueError("frozen import checkpoint changed")
                name = {
                    "Align32": "Frozen32",
                    "Align8_updates": "Frozen8",
                    "Align8_calls": "Frozen8_replay",
                }[arm]
            else:
                name = arm + ("+Smoothing32" if mode == "smooth" else "")
            records[name] = record
    control_root = Path(settings["source_output"])
    original = read(control_root / "resolved_config.json")
    records["ArchivedData+Smoothing32"] = evaluation(
        settings["archived_smoothing_validation"],
        checkpoint_root=control_root,
        mode="smooth",
        steps=8,
        config_hash=digest(original),
    )
    import h5py

    config = read(settings["source_config"])
    with h5py.File(config["data"]["path"], "r") as dataset:
        indices = dataset["splits/validation"][:].tolist()
        ids = [str(int(dataset["trajectory_id"][i])) for i in indices]
    if (
        indices != original["splits"]["validation"]
        or ids != plan["expected"]["trajectory_ids"]
    ):
        raise ValueError("source dataset validation split differs from locked cohort")
    result = analyze(records, plan["expected"])
    # The final invocation excludes the pilot's duration. Preserve event paths and
    # hashes rather than presenting the last invocation as total campaign time.
    events = {}
    for arm in TRAINED_ARMS:
        events[arm] = []
        for path in sorted((root / arm / "trial_events").glob("*.json")):
            event = read(path)
            events[arm].append({"path": str(path), "record": event})
    for path, value in inputs.items():
        if Path(path).suffix == ".json" and sha(path) != value:
            raise ValueError("record changed during collection")
    return {
        "analysis": result,
        "costs": costs,
        "events": events,
        "input_sha256": inputs,
        "limitations": [
            "one selected source and validation cohort; no confirmation",
            "datasets/checkpoints authenticated by recorded identities, not copied here",
            "dataset split metadata read; dataset bytes not rehashed",
            "no inference latency or full campaign cost measurement",
        ],
    }
