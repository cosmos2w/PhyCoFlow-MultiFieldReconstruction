"""Prospective development sweep, source replication and locked test release."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from cases.canonical_extension.analysis import evaluation_means, select_weights
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.evaluation import evaluate_checkpoint
from cases.canonical_extension.post import CanonicalPost, arm_terms
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_extension.training_data import CanonicalData


def run_source(experiment, settings, selection_path, *, screen):
    data = experiment.data
    directory = experiment.output / "development_v1"
    source_cfg = {k: v for k, v in experiment.cfg.items() if k != "seed"}
    sources = {
        str(Path(__file__).with_name(name)): Path(__file__).with_name(name).read_text()
        for name in ("study.py", "analysis.py", "evaluation.py", "metrics.py")
    }
    code_hash = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    design = {
        "source_training": source_cfg,
        "post_settings": settings,
        "case": data.case,
        "dataset_sha256": data.dataset_sha256,
        "normalizer": data.normalizer.digest(),
        "training_source_code_hash": experiment.source_code_hash,
        "study_source_code_hash": code_hash,
        "engineering_only": data.engineering_only,
    }
    design_hash = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    protocol = directory / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != design:
        raise ValueError("development protocol identity changed")
    if not protocol.exists():
        write_json(protocol, design)
        write_json(directory / "sources.json", sources)
    selection_path = Path(selection_path)
    selection_checksum = selection_path.with_suffix(".sha256.json")

    def evaluate(checkpoint, label, split):
        path = directory / f"{label}_{split}.json"
        return evaluate_checkpoint(
            experiment,
            checkpoint,
            path,
            split=split,
            draws=settings["evaluation_draws"],
            batch_size=experiment.cfg["batch_size"],
        )

    base, interpolation = [
        evaluate(checkpoint, label, "validation")
        for checkpoint, label in (("Base/best.pt", "Base"), ("Interpolation", "Interpolation"))
    ]
    base_mse, interpolation_mse = [
        evaluation_means(r)["normalized_mse"] for r in (base, interpolation)
    ]
    baseline_pass = base_mse <= settings["baseline_max_interpolation_ratio"] * interpolation_mse
    gate = {
        "passed": baseline_pass,
        "engineering_only": data.engineering_only,
        "base_validation_mse": base_mse,
        "interpolation_validation_mse": interpolation_mse,
        "maximum_ratio": settings["baseline_max_interpolation_ratio"],
        "criterion": "Base MSE must improve observed-only interpolation by the predeclared factor; not a convergence proof",
    }
    write_json(directory / "baseline_gate.json", gate)
    if not baseline_pass and not data.engineering_only:
        result = {
            "complete": False,
            "reason": "baseline_quality_gate_failed",
            "case": data.case,
            "source_seed": experiment.cfg["seed"],
            "gate": gate,
            "confirmation_claim": False,
        }
        write_json(directory / "status.json", result)
        return result
    post = CanonicalPost(experiment, settings)
    post.train_child("Data", 0)
    control = evaluate("post_v1/Data/best.pt", "Data", "validation")
    calibration = post.calibration()
    inactive = set(calibration["inactive_families"])
    unavailable = {
        arm: {
            "reason": "inactive_calibration_family",
            "families": sorted(set(arm_terms(data.case, arm)) & inactive),
        }
        for arm in settings["arms"][data.case]
        if set(arm_terms(data.case, arm)) & inactive
    }
    if screen:
        candidates = {}
        for arm in settings["arms"][data.case]:
            if arm in unavailable:
                continue
            candidates[arm] = []
            for weight in settings["weights"]:
                post.train_child(arm, weight)
                label = f"{arm}_w{weight:g}"
                candidates[arm].append(
                    (weight, evaluate(f"post_v1/{label}/best.pt", label, "validation"))
                )
        selection = select_weights(
            data.case, control, candidates, mse_tolerance=settings["development_mse_tolerance"]
        )
        record = {
            "design_hash": design_hash,
            "source_seed": experiment.cfg["seed"],
            "source_sha256": post.source_hash,
            "selection": selection,
            "unavailable_arms": unavailable,
            "validation_evaluation_sha256": {
                p.name: file_sha256(p) for p in sorted(directory.glob("*_validation.json"))
            },
            "test_evaluated_before_lock": False,
        }
        if selection_path.exists():
            if (
                not selection_checksum.exists()
                or json.loads(selection_checksum.read_text())["sha256"]
                != file_sha256(selection_path)
                or json.loads(selection_path.read_text()) != record
            ):
                raise ValueError("frozen validation selection changed")
        else:
            write_json(selection_path, record)
            write_json(selection_checksum, {"sha256": file_sha256(selection_path)})
    else:
        if (
            not selection_path.exists()
            or not selection_checksum.exists()
            or json.loads(selection_checksum.read_text())["sha256"] != file_sha256(selection_path)
        ):
            raise ValueError("source replication needs an authenticated prior selection")
        record = json.loads(selection_path.read_text())
        if record["design_hash"] != design_hash:
            raise ValueError("replication source design differs from selected development design")
        selection = record["selection"]
        for arm, choice in selection["arms"].items():
            if arm not in unavailable:
                post.train_child(arm, choice["weight"])
    # Test access occurs only after the weight-selection artifact is authenticated.
    checkpoints = {
        "Interpolation": "Interpolation",
        "Native": "Native/best.pt",
        "Base": "Base/best.pt",
        "Data": "post_v1/Data/best.pt",
    }
    for arm, choice in selection["arms"].items():
        if arm not in unavailable:
            checkpoints[arm] = f"post_v1/{arm}_w{choice['weight']:g}/best.pt"
    evaluations = {}
    for label, checkpoint in checkpoints.items():
        evaluate(checkpoint, label, "test")
        path = directory / f"{label}_test.json"
        evaluations[label] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
    result = {
        "complete": not unavailable,
        "case": data.case,
        "source_seed": experiment.cfg["seed"],
        "design_hash": design_hash,
        "selection_path": str(selection_path.resolve()),
        "selection_sha256": file_sha256(selection_path),
        "evaluations": evaluations,
        "unavailable_arms": unavailable,
        "confirmation_claim": False,
        "scope": "development ICs only; weight selection on source 142 validation; source 143-146 fixed-weight replication",
    }
    write_json(directory / "status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed in range(142, 147):
        for case in ("ks", "brusselator"):
            output = args.sources / case / f"seed{seed}"
            while not (output / "Base/complete.json").exists():
                print(f"Waiting for completed {case} source {seed}", flush=True)
                time.sleep(30)
            cfg = json.loads((args.configs / f"{case}_seed{seed}.json").read_text())
            data = CanonicalData(**cfg["data"])
            try:
                experiment = CanonicalExperiment(cfg["training"], data, output)
                result = run_source(
                    experiment, settings, args.selections / f"{case}.json", screen=seed == 142
                )
                print("SOURCE_DEVELOPMENT_STATUS", json.dumps(result), flush=True)
            finally:
                data.close()


if __name__ == "__main__":
    main()
