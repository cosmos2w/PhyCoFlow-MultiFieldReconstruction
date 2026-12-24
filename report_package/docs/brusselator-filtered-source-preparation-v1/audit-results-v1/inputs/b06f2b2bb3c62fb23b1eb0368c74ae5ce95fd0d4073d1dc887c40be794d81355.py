"""Execute held-out comparisons only after the primary validation choice is frozen."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from canonical_benchmark import file_sha256, write_json


def call(script, *args):
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).with_name(script)), *map(str, args)], check=True
    )


def followup(run, primary, *, finish_sweep=False, include_fourier=False):
    run, primary = Path(run), Path(primary)
    if not (run / "Base/complete.json").exists():
        raise ValueError("complete source alignment before held-out follow-up")
    if finish_sweep:
        if run != primary:
            raise ValueError("full sweep selection belongs to the primary run")
        call("scale_posttrain.py", "--run", run, "--cpu-storage")
        if include_fourier:
            call(
                "scale_posttrain.py",
                "--run",
                run,
                "--profile",
                "post_fourier_v1",
                "--cpu-storage",
                "--arms",
                "B_fourier",
                "ABC_fourier",
            )
        call(
            "scale_selection.py", "--run", run, *(["--include-fourier"] if include_fourier else [])
        )
    path = primary / "post_v1/selection.json"
    selection = json.loads(path.read_text())
    if selection["status"] != "selected on validation only":
        raise ValueError("no eligible validation comparison; do not invent a test winner")
    chosen = list(
        dict.fromkeys(
            [
                selection["data"],
                selection["reference"],
                selection["candidate"],
                selection["predeclared_candidate"],
                selection["original_family_candidate"],
            ]
        )
    )
    chosen = [name for name in chosen if name is not None]
    record = {
        "primary_selection_hash": file_sha256(path),
        "selection": selection,
        "checkpoints": chosen,
        "scope": "fixed validation choices; no test-based tuning",
    }
    destination = run / "post_v1/replication_selection.json"
    if destination.exists() and json.loads(destination.read_text()) != record:
        raise ValueError("replication's frozen primary choices changed")
    write_json(destination, record)
    for name in chosen:
        directory = run / Path(name).parent
        if (directory / "complete.json").exists():
            continue
        stem = Path(name).parent.name
        arm, weight = ("Data", "0") if stem == "Data" else stem.rsplit("_w", 1)
        call(
            "scale_posttrain.py",
            "--run",
            run,
            "--profile",
            Path(name).parts[0],
            "--arms",
            arm,
            "--weights",
            weight,
            "--cpu-storage",
        )
    names = ["Base/best.pt", *chosen]
    args = ["--run", run, "--checkpoints", *names, "--split", "test", "--cpu-storage"]
    if run == primary:
        args.append("--legacy")
    call("scale_evaluate.py", *args)
    # Main-seed field examples and curves; all seeds retain full static metrics.
    if run == primary:
        call(
            "scale_characterize.py",
            "--run",
            run,
            "--checkpoints",
            *names,
            "--split",
            "test",
            "--cpu-storage",
        )
    write_json(
        run / "post_v1/followup_complete.json",
        {
            "primary_selection_hash": file_sha256(path),
            "checkpoint_hashes": {name: file_sha256(run / name) for name in names},
            "test_protocol": "32 trajectories, three frames, two draws; no forecasting",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--finish-sweep", action="store_true")
    parser.add_argument("--include-fourier", action="store_true")
    args = parser.parse_args()
    followup(
        args.run, args.primary, finish_sweep=args.finish_sweep, include_fourier=args.include_fourier
    )
