#!/usr/bin/env python3
"""Record the coordinator's single-arm continuation choice; never launch work."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.posttraining.prepare_car_round10 import check, ref
from scripts.posttraining.prepare_car_round11 import campaign_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--training-result", type=Path, required=True)
    parser.add_argument("--through-epoch", type=int, choices=(500, 1000), required=True)
    parser.add_argument("--evidence", type=Path, nargs="+", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign = campaign_path(args.campaign)
    result = json.loads(args.training_result.read_text())
    run = Path(result["run_dir"]).resolve(strict=True)
    preserved = check(result["checkpoint"])
    if (result.get("schema") != "car_round11_training_result_v1" or result.get("test_locked") is not True
            or result.get("disposition") not in ("target_reached", "budget_paused")
            or not 300 <= result["reporting_epoch"] < args.through_epoch
            or not run.is_relative_to(campaign / "runs/formal" / result["arm"])
            or not preserved.is_relative_to(run / "checkpoints")
            or ref(run / "checkpoints/last.pt")["sha256"] != result["checkpoint"]["sha256"]
            or not args.reason.strip() or args.output.exists()
            or not args.output.resolve().is_relative_to(campaign / "operations")):
        raise ValueError("record a useful question for the literal eligible R11 recovery state")
    check(result["matrix"])
    selection_path = campaign / "operations/selected_continuation.json"
    decision = {"schema": "car_round11_continuation_decision_v1", "selected_arm": result["arm"],
        "matrix": result["matrix"], "run_dir": str(run), "start_checkpoint": result["checkpoint"],
        "training_result": ref(args.training_result), "through_epoch": args.through_epoch,
        "evidence": [ref(path) for path in args.evidence], "reason": args.reason.strip(), "test_locked": True}
    if selection_path.exists():
        selected = json.loads(selection_path.read_text())
        if any(selected.get(key) != decision[key] for key in ("selected_arm", "matrix", "run_dir")):
            raise ValueError("another R11 arm is already selected; two long continuations are outside the plan")
    elif args.through_epoch != 500 or result["reporting_epoch"] != 300:
        raise ValueError("initial selection must bind an achieved age300 state for its age500 review")
    else:
        atomic_json(selection_path, decision)
    atomic_json(args.output, decision)
    print(args.output)


if __name__ == "__main__":
    main()
