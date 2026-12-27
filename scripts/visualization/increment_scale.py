#!/usr/bin/env python3
"""Compare cached per-state Scale increments without running reconstruction."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch
from phycoflow_reconstruction.evaluation.increment_comparison import render_increment_comparison
from phycoflow_reconstruction.evaluation.increment_panel import (
    IncrementPanel,
    Lag,
    PanelSpec,
    Prediction,
)


def _checked(path, receipt):
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError(f"assessment hash mismatch for {path.name}")
    return path


def combustion_panel(path: Path):
    """Adapter for completed assess_latentfm_increment_scale.py receipts only."""
    receipt = json.loads(path.read_text())
    if (
        receipt["status"] != "completed"
        or receipt["split"] != "VALIDATION"
        or receipt["test_accessed"]
        or receipt["members"] != 4
        or receipt["frames"] != 100
        or receipt["population"] != 1000
    ):
        raise ValueError("expected the completed LatentFM VALIDATION assessment")
    baseline = receipt["shared_baseline"]
    inputs = json.loads(_checked(Path(baseline["path"]), baseline).read_text())["inputs"]
    calibration = inputs["archive"]["increment_calibration"]["sha256"]
    key = "native_member_features.npz"
    artifact = receipt["artifacts"][key]
    lags = ("x04", "x08", "x16", "y04", "y08", "y16")
    support = receipt["geometry"]["six_displacement_origins"]
    fields = ("CH₄", "CO", "T", "U₁", "p")
    spec = PanelSpec(
        "Turbulent combustion",
        receipt["split"],
        tuple(receipt["sample_ids"]),
        fields,
        tuple(receipt["physical_units"][k] for k in ("CH4", "CO", "T", "U_1", "p")),
        f"Native area weights, cropped endpoints, feature SHA256 {artifact['sha256']}",
        f"TRAIN RMS SHA256 {calibration}",
        "% transverse span",
        tuple(Lag(k[0], int(k[1:]), 1 / len(lags), support[k]) for k in lags),
        full_target_query_batch(len(fields)),
    )
    with np.load(_checked(path.with_name(key), artifact), allow_pickle=False) as data:
        if (
            tuple(data["queries"]) != spec.labels
            or tuple(data["lags"]) != lags
            or data["frames"].tolist() != inputs["frames"]
            or tuple(f"trajectory_000000:{i}" for i in data["frames"]) != spec.sample_ids
            or data["increments_reference"].shape[1] != 1
        ):
            raise ValueError("assessment condition, query or lag identity mismatch")
        models = {
            label: Prediction(
                data[f"increments_{name}"], "conditional", receipt["seeds"], spec.sample_ids
            )
            for label, name in (
                ("SOURCE", "source"),
                ("Spectral epoch 2000", "spectral_train10pct_epoch_2000"),
                (f"Increment epoch {receipt['epoch']}", "increment_scale_candidate"),
            )
        }
        if any(model.values.shape[1] != receipt["members"] for model in models.values()):
            raise ValueError("member count mismatch")
        return IncrementPanel(spec, data["increments_reference"][:, 0], models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--panel", type=Path, help="increment_panel_v1 NPZ")
    inputs.add_argument("--combustion-assessment", type=Path, help="completed assessment.json")
    parser.add_argument("--before", help="baseline model name")
    parser.add_argument("--after", help="candidate model name")
    parser.add_argument("--focus", nargs="+", help="measured query labels for curve panels")
    parser.add_argument("--block-size", type=int, help="conditions per paired bootstrap block")
    parser.add_argument("--sign-floor", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.panel:
        panel = IncrementPanel.load(args.panel)
        if not args.before or not args.after:
            parser.error("--panel requires --before and --after")
    else:
        panel = combustion_panel(args.combustion_assessment)
        args.before = args.before or "SOURCE"
        args.after = args.after or next(reversed(panel.models))
        args.block_size = 10 if args.block_size is None else args.block_size
    result = render_increment_comparison(
        panel,
        args.output_dir,
        before=args.before,
        after=args.after,
        focus=args.focus,
        block_size=args.block_size,
        sign_floor=args.sign_floor,
    )
    if args.combustion_assessment:
        panel.save(args.output_dir / "panel.npz")
    print(json.dumps({"output": str(args.output_dir), "figures": len(result["figures"])}))


if __name__ == "__main__":
    main()
