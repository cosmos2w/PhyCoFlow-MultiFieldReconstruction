"""Serial, resumable execution of the approved spectral mechanism replication stage."""

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from canonical_benchmark import write_json
from scale_evaluate import evaluate
from scale_mechanism import mechanism_matrix
from scale_mechanism_repeats import run_repeats
from scale_mechanism_report import build_report
from scale_mechanism_run import run_suite
from scale_structure_evaluate import evaluate_controls


def execute(directory, output):
    directory, output = Path(directory), Path(output)
    runs = {s: directory / f"scale256_seed{s}" for s in (142, 143, 144)}
    progress = directory / "stage1_queue_v1/progress.json"
    finished = []

    def stage(name, action):
        write_json(progress, {"state": "running", "stage": name, "finished_this_attempt": finished})
        print(f"STAGE {name}", flush=True)
        action()
        finished.append(name)
        write_json(progress, {"state": "between_stages", "finished_this_attempt": finished})

    def gradient_train(seed):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("scale_mechanism_calibrate.py")),
                "--run",
                str(runs[seed]),
                "--cpu-storage",
                "--train",
            ],
            check=True,
        )

    def gradient_evaluate(seed):
        names = [f"post_mechanism_gn_v1/{arm}/B_fourier_w0.1/best.pt" for arm in mechanism_matrix()]
        evaluate(runs[seed], names, split="validation", cpu_storage=True)

    stage("gradient_train_142", lambda: gradient_train(142))
    stage("gradient_evaluate_142", lambda: gradient_evaluate(142))
    stage(
        "gradient_report_142",
        lambda: build_report(
            [runs[142]], output / "gradient-primary", profile="post_mechanism_gn_v1"
        ),
    )
    stage("engineering_repeats_142", lambda: run_repeats(runs[142]))
    for seed in (143, 144):
        stage(
            f"fixed_{seed}",
            lambda s=seed: run_suite(runs[s], cpu_storage=True, evaluate_validation=True),
        )
        stage(f"gradient_train_{seed}", lambda s=seed: gradient_train(s))
        stage(f"gradient_evaluate_{seed}", lambda s=seed: gradient_evaluate(s))
    for seed in (142, 143, 144):
        stage(
            f"smoothing_{seed}",
            lambda s=seed: evaluate_controls(
                runs[s], ["Base/best.pt", "post_mechanism_v1/Data/Data/best.pt"]
            ),
        )
        stage(
            f"structures_{seed}",
            lambda s=seed: evaluate_controls(
                runs[s],
                [
                    "post_mechanism_v1/full_complex_p1_b0/B_fourier_w0.1/best.pt",
                    "post_mechanism_v1/power_only/B_fourier_w0.1/best.pt",
                    "post_v1/PDE_w1/best.pt",
                    "post_fourier_v1/ABC_fourier_w0.1/best.pt",
                ],
                smoothing=False,
            ),
        )
    stage(
        "fixed_report_3seeds",
        lambda: build_report(list(runs.values()), output / "fixed-three-seed"),
    )
    stage(
        "gradient_report_3seeds",
        lambda: build_report(
            list(runs.values()), output / "gradient-three-seed", profile="post_mechanism_gn_v1"
        ),
    )
    write_json(
        progress,
        {
            "state": "complete_stage1_queue",
            "finished_this_attempt": finished,
            "scientific_goal_complete": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    execute(args.directory, args.output)
