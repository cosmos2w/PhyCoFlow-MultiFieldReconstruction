"""Freeze static validation choices before opening the high-resolution test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_canonical import aggregate
from canonical_benchmark import file_sha256, write_json
from scale_evaluate import evaluate


def select(rows):
    mse = aggregate(rows, "normalized_mse")
    vorticity = aggregate(rows, "vorticity_relative_l2")
    data = "post_v1/Data/best.pt"
    eligible = sorted(arm for arm in mse if mse[arm] <= 1.05 * mse[data])
    pde = [a for a in eligible if a.startswith("post_v1/PDE_")]
    coherence = [
        a
        for a in eligible
        if a.startswith(("post_v1/", "post_fourier_v1/")) and a.split("/")[1][0] in "ABC"
    ]
    if not pde or not coherence:
        return {
            "status": "no eligible comparison",
            "eligible": eligible,
            "mse": mse,
            "vorticity": vorticity,
        }
    original = [
        a
        for a in coherence
        if a.split("/")[1].split("_w")[0] in ("A", "B", "C", "AB", "AC", "BC", "ABC")
    ]
    return {
        "status": "selected on validation only",
        "candidate": min(coherence, key=vorticity.get),
        "predeclared_candidate": min(
            [a for a in coherence if a.startswith("post_v1/")], key=vorticity.get
        ),
        "original_family_candidate": min(original, key=vorticity.get) if original else None,
        "reference": min(pde, key=vorticity.get),
        "data": data,
        "eligible": eligible,
        "mse": mse,
        "vorticity": vorticity,
        "rule": "lowest validation vorticity relative L2 among arms within 5% of Data MSE",
        "mse_noninferiority_margin": 0.05,
        "vorticity_noninferiority_margin": 0.10,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--include-fourier", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    cfg = json.loads((args.run / "resolved_config.json").read_text())["config"]
    arms = cfg["arms"] + cfg["component_variants"] + ["A_omega", "ABC_omega"]
    names = [
        "Data" if arm == "Data" else f"{arm}_w{weight:g}"
        for arm in arms
        for weight in ([0] if arm == "Data" else cfg["auxiliary_weights"])
    ]
    missing = [
        name for name in names if not (args.run / "post_v1" / name / "complete.json").exists()
    ]
    if missing:
        raise RuntimeError(f"finish the declared sweep before selection: {missing}")
    checkpoints = [f"post_v1/{name}/best.pt" for name in names]
    if args.include_fourier:
        extra = [
            f"post_fourier_v1/{arm}_w{weight:g}/best.pt"
            for arm in ("B_fourier", "ABC_fourier")
            for weight in cfg["auxiliary_weights"]
        ]
        if any(not (args.run / Path(name).parent / "complete.json").exists() for name in extra):
            raise RuntimeError("finish the four exploratory Fourier arms before final selection")
        checkpoints += extra
    rows = evaluate(
        args.run, checkpoints, split="validation", snapshots=3, draws=2, cpu_storage=True
    )
    result = select(rows)
    result["exploratory_fourier_extension"] = args.include_fourier
    result["checkpoint_hashes"] = {name: file_sha256(args.run / name) for name in checkpoints}
    result["source_hash"] = file_sha256(args.run / "Base/best.pt")
    path = args.run / "post_v1/selection.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("frozen selection changed; preserve the original decision")
    write_json(path, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
