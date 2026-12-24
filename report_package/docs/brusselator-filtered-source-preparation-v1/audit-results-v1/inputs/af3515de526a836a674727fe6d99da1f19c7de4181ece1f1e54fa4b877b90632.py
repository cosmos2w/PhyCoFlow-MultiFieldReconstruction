"""Run the fixed Stage-I matrix without touching historical post-training profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from canonical_benchmark import file_sha256, write_json
from scale_evaluate import evaluate
from scale_experiment import ScaleExperiment
from scale_mechanism import MechanismExperiment, mechanism_matrix
from scale_streaming import data_from_config


def run_suite(run, *, arms=None, max_updates=None, cpu_storage=False, evaluate_validation=False):
    run = Path(run)
    cfg = json.loads((run / "resolved_config.json").read_text())["config"]
    old_profile = run / "post_fourier_v1"
    calibration = json.loads((old_profile / "calibration.json").read_text())
    protocol = json.loads((old_profile / "protocol.json").read_text())
    if protocol["source_hash"] != file_sha256(run / "Base/best.pt"):
        raise ValueError("historical calibration is not associated with this frozen source")
    family_scale = calibration["scales"]["B_fourier"]
    matrix = mechanism_matrix()
    anchor = "full_complex_p1_b0"
    arms = arms or ["Data", anchor] + [name for name in matrix if name != anchor]
    if len(set(arms)) != len(arms) or set(arms) - (set(matrix) | {"Data"}):
        raise ValueError("request unique, declared mechanism arms only")
    destination = run / "post_mechanism_v1"
    identity = {
        "source_hash": protocol["source_hash"],
        "calibration_sha256": file_sha256(old_profile / "calibration.json"),
        "historical_protocol_sha256": file_sha256(old_profile / "protocol.json"),
        "family_scale": family_scale,
        "matrix": matrix,
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "scale_mechanism_run.py",
                "scale_mechanism.py",
                "spectral_mechanism.py",
                "scale_posttrain.py",
                "scale_experiment.py",
                "scale_model.py",
                "scale_data.py",
                "scale_streaming.py",
                "fourier_coherence.py",
            )
        },
        "selection": "validation MSE at 0/50/100/150/200; no test selection",
        "lambda": 0.1,
    }
    manifest = destination / "matrix.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("fixed matrix/provenance changed; preserve the previous experiment")
    write_json(manifest, identity)
    data = data_from_config({**cfg, "cpu_storage": True} if cpu_storage else cfg)
    experiment = ScaleExperiment(cfg, data, run)
    settings = {
        "steps": cfg["post_steps"],
        "validate_every": cfg["post_validate_every"],
        "lr": cfg["post_lr"],
    }
    records = {}
    for arm in arms:
        post = MechanismExperiment(
            experiment,
            settings,
            matrix.get(arm, matrix[anchor]),
            family_scale,
            profile=f"post_mechanism_v1/{arm}",
        )
        result = post.train_child(
            "Data" if arm == "Data" else "B_fourier",
            0 if arm == "Data" else 0.1,
            max_updates=max_updates,
        )
        records[arm] = result
        print(json.dumps({"mechanism": arm, **result}), flush=True)
        if result.get("complete") is False:
            return records
    if evaluate_validation:
        checkpoints = [
            f"post_mechanism_v1/{arm}/"
            + ("Data" if arm == "Data" else "B_fourier_w0.1")
            + "/best.pt"
            for arm in arms
        ]
        del post, experiment, data
        rows = evaluate(run, checkpoints, split="validation", cpu_storage=cpu_storage)
        write_json(
            destination / "validation_requested.json", {"checkpoints": checkpoints, "rows": rows}
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--cpu-storage", action="store_true")
    parser.add_argument("--evaluate-validation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run_suite(**vars(args))
