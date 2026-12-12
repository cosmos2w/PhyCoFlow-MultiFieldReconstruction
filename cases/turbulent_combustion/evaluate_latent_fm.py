#!/usr/bin/env python
"""Evaluate one combustion LatentFM checkpoint on its fixed validation panel."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE.parents[1] / "src"))

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.evaluation.checkpoint import load_evaluation_runtime
from phycoflow_reconstruction.training.reconstruction_panel import TrainingReconstructionPanel
from phycoflow_reconstruction.training.run_store import RunStore, file_sha256, load_project_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, help="An immutable epoch_NNN checkpoint name")
    parser.add_argument("--device")
    args = parser.parse_args()

    run = args.run.resolve()
    checkpoint = run / "checkpoints" / (Path(args.checkpoint).stem + ".pt")
    checkpoint_hash = file_sha256(checkpoint)
    report_path = run / "evaluation" / "reconstruction_panel" / f"{checkpoint.stem}.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if report["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"checkpoint changed since assessment: {checkpoint}")
        print(report_path)
        return 0 if report["valid"] else 1

    started = perf_counter()
    manifest = json.loads((run / "run_manifest.json").read_text())
    config = load_config(run / "resolved_config.yaml")
    if config["case"] != "turbulent_combustion" or config["model"]["name"] != "latent_fm":
        raise ValueError("expected a native combustion LatentFM run")
    global_step = int(load_project_checkpoint(checkpoint)["global_step"])
    if global_step % manifest["steps_per_epoch"]:
        raise ValueError("validation requires a complete reporting epoch")
    native_stage = int(config["model"]["stage"])
    codec = native_stage == 1
    runtime = load_evaluation_runtime(
        run, split="validation", checkpoint=checkpoint.name,
        sensor_config=CASE / "configs" / "sensors" / "T_only_random.yaml",
        generation_steps=None, device_name=args.device, include_temporal_derivative=False,
    )
    sample_count = int(config["evaluation"]["max_samples"])
    try:
        if sample_count < 1 or sample_count > len(runtime.dataset):
            raise ValueError("configured validation panel is outside the validation split")
        validation_frames = list(runtime.dataset.selection.frame_indices[:sample_count])
    finally:
        runtime.dataset.close()
    runtime.config["evaluation"]["reconstruction_panel"] = {
        "sample_indices": list(range(sample_count)),
        "seeds": [runtime.seed],
        "generation_steps": runtime.generation_steps,
    }
    store = RunStore(run, runtime.config)
    panel = TrainingReconstructionPanel(
        runtime.config, model=runtime.model, store=store,
        steps_per_epoch=manifest["steps_per_epoch"], device=runtime.device,
        codec_reconstruction=codec,
    )
    report = panel(global_step)
    assert report is not None
    panel.close()

    per_field_rmse = {
        name: math.sqrt(mse) for name, mse in report["metrics"]["per_field_mse_physical"].items()
    }
    observed = None if codec else {
        "field": "T",
        "count_per_snapshot": 256,
        "expected_output": "native sparse-observation overwrite",
        "max_snapshot_normalized_mse": max(
            example["metrics"]["observed_entry_mse_normalized"] for example in report["examples"]
        ),
    }
    if observed is not None:
        observed["passed"] = observed["max_snapshot_normalized_mse"] == 0.0 and all(
            len(example["observed_point_field_indices"]) == 256 for example in report["examples"]
        )
    report.update(
        valid=all(math.isfinite(value) for value in per_field_rmse.values())
        and (observed is None or observed["passed"]),
        measurement="dense_codec_distortion" if codec else "native_sparse_flow_reconstruction",
        checkpoint=str(checkpoint.relative_to(run)),
        checkpoint_sha256=checkpoint_hash,
        resolved_config_sha256=file_sha256(run / "resolved_config.yaml"),
        validation_frame_indices=validation_frames,
        per_field_rmse_physical=per_field_rmse,
        observation_contract=observed,
        seconds=perf_counter() - started,
        device=str(runtime.device),
    )
    store.write_json(report_path.relative_to(run), report)
    print(report_path)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
