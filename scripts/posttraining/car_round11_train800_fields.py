#!/usr/bin/env python3
"""R11 lease binding for unchanged original TRAIN800/J2 startup field banks."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.posttraining import car_round10_train800_fields as engine
from scripts.posttraining.prepare_car_round10 import ref
from scripts.posttraining.prepare_car_round11 import campaign_path


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--condition-batch-size", type=int, default=4)
    args = parser.parse_args()
    campaign = campaign_path(args.campaign)
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token or os.environ.get("CAR_ROUND10_LEASE_TOKEN"):
        raise ValueError("one inclusive R11 assessment lease required")
    if (not args.run.resolve(strict=True).is_relative_to(campaign / "runs/formal")
            or not args.output.resolve().is_relative_to(campaign / "assessment")
            or not args.checkpoint.resolve(strict=True).is_relative_to(args.run.resolve() / "checkpoints")):
        raise ValueError("startup endpoint and new bank must belong to the R11 campaign")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    epoch = state["global_step"]/12
    if epoch not in (50, 100):
        raise ValueError("only predeclared age50/100 field-only startup banks are authorized")
    del state
    inputs = json.loads((campaign / "sources/inherited_inputs.json").read_text())
    args.config = None
    args.source_baseline = Path(inputs["startup_source"]["path"])
    os.environ["CAR_ROUND10_LEASE_TOKEN"] = token
    try:
        engine.run(args)
    finally:
        os.environ.pop("CAR_ROUND10_LEASE_TOKEN", None)
    atomic_json(args.output / "round11_startup.json", {"schema": "car_round11_startup_fields_v1",
        "status": "completed", "epoch": epoch, "legacy_engine_result": ref(args.output / "result.json"),
        "original_manifest": inputs["startup_draw_manifest"], "source_baseline": inputs["startup_source"],
        "members": 2, "observation_law": "Original padded T192–384 observations, S4096 support and independent RFF members; native field errors.",
        "purpose": "Fixed TRAIN800 startup field drift; no PH scoring or held-out assessment.",
        "lease_token": token, "test_locked": True})


if __name__ == "__main__":
    main()
