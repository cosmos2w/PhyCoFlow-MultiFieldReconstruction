"""Same-seed engineering repetitions; these are not independent training seeds."""

import argparse
import json
from pathlib import Path

import torch
from canonical_benchmark import file_sha256, write_json
from scale_evaluate import evaluate
from scale_experiment import ScaleExperiment
from scale_mechanism import MechanismExperiment, mechanism_matrix
from scale_streaming import data_from_config


def run_repeats(run):
    run = Path(run)
    cfg = json.loads((run / "resolved_config.json").read_text())["config"]
    matrix_record = json.loads((run / "post_mechanism_v1/matrix.json").read_text())
    if matrix_record["source_hash"] != file_sha256(run / "Base/best.pt"):
        raise ValueError("source mismatch for engineering repetition")
    data = data_from_config({**cfg, "cpu_storage": True})
    exp = ScaleExperiment(cfg, data, run)
    settings = {
        "steps": cfg["post_steps"],
        "validate_every": cfg["post_validate_every"],
        "lr": cfg["post_lr"],
    }
    checkpoints = []
    for repeat in (1, 2):
        for name, arm, weight in (("Data", "Data", 0), ("anchor", "B_fourier", 0.1)):
            profile = f"post_mechanism_repeat_v1/repeat{repeat}_{name}"
            post = MechanismExperiment(
                exp,
                settings,
                mechanism_matrix()["full_complex_p1_b0"],
                matrix_record["family_scale"],
                profile=profile,
            )
            result = post.train_child(arm, weight)
            print(json.dumps({"repeat": repeat, "control": name, **result}), flush=True)
            checkpoints.append(
                f"{profile}/{'Data' if name == 'Data' else 'B_fourier_w0.1'}/best.pt"
            )
    del post, exp, data
    rows = evaluate(run, checkpoints, split="validation", cpu_storage=True)
    write_json(
        run / "post_mechanism_repeat_v1/validation_rows.json",
        {
            "interpretation": "same-source same-seed numerical engineering repetitions, not seed replication",
            "checkpoints": {p: file_sha256(run / p) for p in checkpoints},
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    torch.set_num_threads(4)
    run_repeats(parser.parse_args().run)
