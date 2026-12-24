"""Read-only complete-budget artifact collection before validation selection."""

import hashlib
import json
import math
from pathlib import Path

from cases.canonical_extension.data import file_sha256
from cases.filtered_matched.plan import build_search

METRICS = (
    "normalized_mse",
    "u_normalized_mse",
    "u_gradient_error",
    "u_laplacian_error",
    "v_normalized_mse",
    "v_gradient_error",
    "v_laplacian_error",
    "reaction_rate_error",
    "mean_concentration_error",
    "positivity_violation_fraction",
    "positivity_violation_mse",
    "paired_pde_residual_mse",
    "integral_balance_squared",
    "target_paired_pde_residual_mse",
    "target_integral_balance_squared",
    "integral_balance_error",
    "spectrum_relative_error",
)


def collect_validation(lock):
    plan = lock["plan"]
    if plan != build_search(inactive_families=plan["inactive_families"]):
        raise ValueError("Changed prospective search plan")
    root = Path(lock["source_root"])
    output = root / lock["profile"]
    inputs = {}

    def read(path):
        inputs[str(path)] = file_sha256(path)
        return json.loads(path.read_text())

    def checkpoint(path, expected):
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError("Checkpoint checksum changed")
        inputs[str(path)] = actual

    checkpoint(root / "Base/best.pt", lock["source_sha256"])
    source = read(root / "Base/complete.json")
    if source.get("complete") is not True or source["best_sha256"] != lock["source_sha256"]:
        raise ValueError("Require the completed frozen source")
    records = []
    # Completion checks precede all evaluation outcome reads.
    for candidate in plan["candidates"]:
        arm, weight = candidate["arm"], candidate["weight"]
        post = output / f"lr{candidate['lr']:g}"
        label = "Data" if arm == "Data" else f"{arm}_w{weight:g}"
        child = post / label
        completion = read(child / "complete.json")
        if completion.get("complete") is not True or completion["steps"] != candidate["steps"]:
            raise ValueError("Require every completed candidate budget before outcomes")
        records.append((candidate, post, child, completion))
    expected = lock["expected_evaluation"]
    if (
        expected["case"] != "brusselator"
        or expected["split"] != "validation"
        or len(expected["frames"]) != 3
        or len(set(expected["frames"])) != 3
        or expected["draws"] != 2
        or not expected["trajectory_ids"]
        or len(set(expected["trajectory_ids"])) != len(expected["trajectory_ids"])
    ):
        raise ValueError("Require a distinct complete Brusselator validation cohort with two draws")
    coverage = {
        (i, frame, draw)
        for i in expected["trajectory_ids"]
        for frame in expected["frames"]
        for draw in range(2)
    }
    means, completions, row_count = {}, {}, 0
    for candidate, post, child, completion in records:
        identity = read(post / "protocol.json")
        expected_post = {
            "settings": lock["post_settings"][str(candidate["lr"])],
            "config_hash": expected["config_hash"],
            "source_sha256": lock["source_sha256"],
            "source_code_hash": lock["post_source_code_hash"],
        }
        if identity != expected_post:
            raise ValueError("Post-training protocol identity changed")
        archive = read(post / "sources.json")
        if (
            hashlib.sha256(json.dumps(archive, sort_keys=True).encode()).hexdigest()
            != lock["post_source_code_hash"]
        ):
            raise ValueError("Post-training source archive changed")
        post_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if (
            completion["post_hash"] != post_hash
            or completion["source_sha256"] != lock["source_sha256"]
            or completion["arm"] != candidate["arm"]
            or completion["weight"] != candidate["weight"]
        ):
            raise ValueError("Candidate completion identity changed")
        terms = [] if candidate["arm"] == "Data" else candidate["arm"].split("+")
        if (
            completion["terms"] != terms
            or completion["noop"] != (completion["selected_step"] == 0)
            or not math.isfinite(completion["seconds"])
            or completion["seconds"] < 0
        ):
            raise ValueError("Candidate terms, no-op flag or timing changed")
        history = read(child / "history.json")
        if [row["step"] for row in history] != candidate["validation_steps"] or any(
            not math.isfinite(row["validation_mse"]) or row["validation_mse"] < 0 for row in history
        ):
            raise ValueError("Candidate validation history does not cover the fixed budget")
        best = min(history, key=lambda row: row["validation_mse"])
        running_best = math.inf
        for row in history:
            running_best = min(running_best, row["validation_mse"])
            if row["best_validation_mse"] != running_best:
                raise ValueError("Candidate running validation minimum changed")
        if (
            completion["selected_step"] != best["step"]
            or completion["best_validation_mse"] != best["validation_mse"]
        ):
            raise ValueError("Selected checkpoint does not match the first validation-MSE minimum")
        checkpoint(child / "best.pt", completion["best_sha256"])
        authenticate_optimizer(child, completion, expected["config_hash"], inputs, root)
        path = output / "validation" / (candidate["id"] + ".json")
        checksum = read(path.with_suffix(".sha256.json"))
        evaluation = read(path)
        if inputs[str(path)] != checksum["sha256"]:
            raise ValueError("Evaluation checksum changed")
        evaluation_identity = {
            **expected,
            "checkpoint": str((child / "best.pt").relative_to(root)),
            "checkpoint_sha256": completion["best_sha256"],
            "selected_step": completion["selected_step"],
        }
        if evaluation.get("complete") is not True or evaluation["identity"] != evaluation_identity:
            raise ValueError("Validation evaluation identity changed")
        rows = evaluation["rows"]
        actual = [(r["trajectory_id"], r["frame"], r["draw"]) for r in rows]
        if len(actual) != len(coverage) or set(actual) != coverage:
            raise ValueError("Incomplete or duplicated validation IC/draw coverage")
        for row in rows:
            values = row["metrics"]
            if (
                row["source_seed"] != expected["source_seed"]
                or set(values) != set(METRICS)
                or any(
                    not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                    for v in values.values()
                )
            ):
                raise ValueError("Invalid source seed or native metric payload")
        row_count += len(rows)
        grouped = {
            i: [r for r in rows if r["trajectory_id"] == i] for i in expected["trajectory_ids"]
        }
        means[candidate["id"]] = {
            metric: math.fsum(
                math.fsum(r["metrics"][metric] for r in grouped[i]) / len(grouped[i])
                for i in grouped
            )
            / len(grouped)
            for metric in METRICS
        }
        completions[candidate["id"]] = completion
    for path, digest in inputs.items():
        if file_sha256(path) != digest:
            raise ValueError("Input changed during collection")
    return {
        "means": means,
        "completions": completions,
        "inputs": inputs,
        "source_sha256": lock["source_sha256"],
        "candidate_count": len(records),
        "row_count": row_count,
        "confirmation_claim": False,
    }


def authenticate_optimizer(child, complete, config_hash, inputs, root):
    """Reconcile actual optimizer budget and selected no-op weights."""
    import torch

    resume_path = child / "resume.pt"
    inputs[str(resume_path)] = file_sha256(resume_path)
    resume = torch.load(resume_path, map_location="cpu", weights_only=False)
    optimizer = resume.get("optimizer_state", {}).get("state", {})
    if (
        resume["step"] != 300
        or not optimizer
        or any(float(v["step"]) != 300 for v in optimizer.values())
        or resume["post_hash"] != complete["post_hash"]
        or resume["selected_step"] != complete["selected_step"]
        or resume["history"] != json.loads((child / "history.json").read_text())
    ):
        raise ValueError("Actual optimizer differs from the completed budget")
    selected = torch.load(child / "best.pt", map_location="cpu", weights_only=False)
    if (
        selected["step"] != complete["selected_step"]
        or selected["config_hash"] != config_hash
        or selected["post_hash"] != complete["post_hash"]
        or selected["source_sha256"] != complete["source_sha256"]
    ):
        raise ValueError("Selected checkpoint metadata differs")
    if complete["noop"]:
        base = torch.load(root / "Base/best.pt", map_location="cpu", weights_only=False)[
            "model_state"
        ]
        if set(base) != set(selected["model_state"]) or any(
            not torch.equal(v, selected["model_state"][k]) for k, v in base.items()
        ):
            raise ValueError("Selected no-op weights differ from frozen Base")
