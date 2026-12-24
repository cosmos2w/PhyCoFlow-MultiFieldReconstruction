"""Evaluate the fixed OPD matrix, freeze choices, then replicate without test tuning."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from canonical_benchmark import file_sha256, write_json
from scale_evaluate import evaluate
from scale_opd import ROUTES, TEACHERS
from scale_opd_report import ORDER, PROFILE, direct_path, freeze_selection, opd_path

CASE = Path(__file__).parent


def call(script, *args):
    command = [sys.executable, str(CASE / script), *map(str, args)]
    print("Running", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def ensure_direct(run, paths):
    missing = sorted(
        {name for name in paths if not (run / Path(name).parent / "complete.json").exists()}
    )
    for name in missing:
        profile, stem, _ = name.split("/")
        if stem == "Data":
            arm, weight = "Data", "0"
        else:
            arm, weight = stem.rsplit("_w", 1)
        call(
            "scale_posttrain.py",
            "--run",
            run,
            "--profile",
            profile,
            "--arms",
            arm,
            "--weights",
            weight,
            "--cpu-storage",
        )


def validation(directory):
    primary = directory / "scale256_seed142"
    names = list(dict.fromkeys([*map(direct_path, ORDER), *map(opd_path, ORDER)]))
    for name in names:
        if not (primary / Path(name).parent / "complete.json").exists():
            raise ValueError(f"finish primary matrix first: {name}")
    evaluate(primary, names, split="validation", snapshots=3, draws=2, cpu_storage=True)
    result = freeze_selection(primary)
    print("Frozen OPD selection", json.dumps(result), flush=True)


def followup(directory, seeds):
    primary = directory / "scale256_seed142"
    source = primary / PROFILE / "selection.json"
    selection = json.loads(source.read_text())
    chosen = list(
        dict.fromkeys(
            ["Data", "PDE", *[selection[k] for k in ("single", "combination") if selection[k]]]
        )
    )
    for seed in seeds:
        run = directory / f"scale256_seed{seed}"
        frozen = {
            "primary_selection_hash": file_sha256(source),
            "arms": chosen,
            "scope": "fixed validation choices; no test-based tuning",
        }
        dest = run / PROFILE / "replication_selection.json"
        if dest.exists() and json.loads(dest.read_text()) != frozen:
            raise ValueError("replication choices changed")
        write_json(dest, frozen)
        paths = [direct_path(a) for a in chosen]
        paths += [TEACHERS[t] for a in chosen for t in ROUTES[a]]
        ensure_direct(run, paths)
        call("scale_opd.py", "--run", run, "--arms", *chosen)
        names = list(
            dict.fromkeys(["Base/best.pt", *map(direct_path, chosen), *map(opd_path, chosen)])
        )
        evaluate(run, names, split="test", snapshots=3, draws=2, cpu_storage=True)
        write_json(
            run / PROFILE / "followup_complete.json",
            {
                **frozen,
                "checkpoint_hashes": {name: file_sha256(run / name) for name in names},
                "test_protocol": "32 trajectories x three frames x two draws; eight deterministic DDIM steps",
            },
        )
        print(f"Completed fixed OPD follow-up seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "followup", "both"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[142, 143, 144])
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage in ("validation", "both"):
        validation(args.directory)
    if args.stage in ("followup", "both"):
        followup(args.directory, args.seeds)
