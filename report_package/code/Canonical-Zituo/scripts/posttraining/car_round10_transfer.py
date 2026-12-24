#!/usr/bin/env python3
"""Fixed TRAIN800/J4/T256 counterpart to the VALIDATION common observers."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from scripts.posttraining import assess_car_round7 as engine
from scripts.posttraining import assess_car_round9 as historical

checked, load, ref, write = engine.checked, engine.load, engine.ref, engine.write


def context(attempt):
    plan = load(attempt / "plan.json")
    if plan.get("schema") != "car_round10_transfer_plan_v1" or plan.get("test_locked") is not True:
        raise ValueError("Round 10 TRAIN transfer plan required")
    spec = load(checked(plan["spec"]))
    panel, source = engine.validate_spec(spec)
    if spec["split"] != "train" or len(panel["sample_ids"]) != 800 or source["members"] != 4:
        raise ValueError("fixed approximately-ten-percent TRAIN800/J4 counterpart required")
    return plan, spec, panel, source


def prepare(args):
    import yaml

    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    campaign = args.campaign.resolve(strict=True)
    template = historical._historical_attempt(campaign, "BaseShape")
    old_plan, old_spec, _, _ = historical.previous.context(template)
    config = yaml.safe_load(args.config.read_text())
    historical._validate_observer_binding(config, old_spec)
    checkpoint = args.checkpoint.resolve(strict=True)
    state = load_project_checkpoint(checkpoint)
    if state["global_step"] != args.epoch*12 or state["source_hashes"]["checkpoint"] != old_spec["source_checkpoint"]["sha256"]:
        raise ValueError("checkpoint age or literal original SOURCE differs")
    del state
    attempt = args.attempt.resolve()
    if not attempt.is_relative_to(campaign / "assessment"):
        raise ValueError("transfer payload must belong to Round 10 assessment")
    attempt.mkdir(parents=True, exist_ok=False)
    preserved = attempt / "endpoint_checkpoint.pt"
    shutil.copyfile(checkpoint, preserved)
    if ref(checkpoint)["sha256"] != ref(preserved)["sha256"]:
        raise ValueError("checkpoint changed while preserving the transfer endpoint")
    prior = historical._round8(campaign).parent / "round_7"
    baseline_path = prior / "assessment/SOURCE_Baseline_TRAIN800_v1/baseline.json"
    baseline = load(baseline_path)
    panel_path = prior.parent / "round_2/configs/panels/train.json"
    spec = deepcopy(old_spec)
    spec.update(split="train", campaign_root=str(campaign), panel=ref(panel_path),
                source_native_receipt=baseline["source_native"], run_config=ref(args.config),
                checkpoint=ref(preserved), reporting_epoch=args.epoch)
    panel, source = engine.validate_spec(spec)
    if baseline["binding"] != engine.baseline_binding(spec) or baseline["sample_ids"] != panel["sample_ids"]:
        raise ValueError("cached SOURCE TRAIN transforms are incompatible")
    engine.verify_bank(checked(baseline["source_selected"]), spec, panel, source, "selected")
    spec_path = attempt / "train_spec.json"
    write(spec_path, spec)
    write(attempt / "plan.json", {"schema": "car_round10_transfer_plan_v1", "label": args.label,
        "epoch": args.epoch, "spec": ref(spec_path), "checkpoint": ref(preserved),
        "source_baseline": ref(baseline_path), "source_selected": baseline["source_selected"],
        "position_fit": old_plan["position_fit"], "members": 4, "split": "train", "sample_ids": panel["sample_ids"],
        "interpretation": "Fixed TRAIN diagnostic under the same observers and J4/T256 law as VALIDATION; no new independent regime.",
        "test_locked": True})


def generate(args):
    token = os.environ.get("CAR_ROUND10_LEASE_TOKEN")
    if not token or os.environ.get("CAR_ROUND7_LEASE_TOKEN"):
        raise ValueError("one enclosing Round 10 generation lease required")
    plan, spec, panel, source = context(args.attempt)
    path = args.attempt / "generation_result.json"
    if path.exists():
        raise FileExistsError(path)
    began = time.time()
    receipt = {"schema": "car_round10_transfer_generation_v1", "status": "failed", "plan": ref(args.attempt/"plan.json"),
                   "lease_token": token, "banks": {}, "start_unix": began, "test_locked": True}
    os.environ["CAR_ROUND7_LEASE_TOKEN"] = token
    try:
        for support in ("native", "selected"):
            output = args.attempt / f"{support}_bank"
            engine.generate(argparse.Namespace(spec=checked(plan["spec"]), output=output,
                support=support, device=args.device), spec, panel, source)
            path = output / "receipt.json"
            engine.verify_bank(path, spec, panel, source, support)
            receipt["banks"][support] = ref(path)
        receipt["status"] = "completed"
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        os.environ.pop("CAR_ROUND7_LEASE_TOKEN", None)
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-began)
        write(args.attempt/"generation_result.json", receipt)


def score(args):
    if os.environ.get("CAR_ROUND10_LEASE_TOKEN"):
        raise ValueError("transfer CPU scoring must release the GPU lease first")
    from scripts.analysis.car_round8_cached_summary import summarize

    plan, spec, panel, source = context(args.attempt)
    generation = load(args.attempt/"generation_result.json")
    if generation["status"] != "completed" or generation["plan"] != ref(args.attempt/"plan.json"):
        raise ValueError("complete once-generated TRAIN800 banks required")
    for support in ("native", "selected"):
        engine.verify_bank(checked(generation["banks"][support]), spec, panel, source, support)
    output = args.attempt/"result"
    began, cpu = time.time(), time.process_time()
    core_reused = (output/"assessment.json").exists()
    if not core_reused:
        engine.score(argparse.Namespace(spec=checked(plan["spec"]), output=output,
            child_native=checked(generation["banks"]["native"]), child_selected=checked(generation["banks"]["selected"]),
            source_selected=checked(plan["source_selected"]), baseline=checked(plan["source_baseline"]),
            threads=args.threads), spec, panel, source)
    assessment = load(output/"assessment.json")
    if assessment["child_native"] != generation["banks"]["native"] or assessment["spec"] != plan["spec"]:
        raise ValueError("cached transfer scores differ from their bank or observer contract")
    summary = summarize(assessment, load(output/"decomposition.json"))
    historical._write_or_verify(args.attempt/"member_mse_summary.json", summary)
    write(args.attempt/"transfer_result.json", {"schema": "car_round10_transfer_result_v1", "status": "completed",
        "label": plan["label"], "epoch": plan["epoch"], "plan": ref(args.attempt/"plan.json"),
        "assessment": ref(output/"assessment.json"), "scale": ref(output/"scale_summary.json"),
        "member": ref(args.attempt/"member_mse_summary.json"), "split": "train", "members": 4,
        "sample_ids": panel["sample_ids"], "source_baseline": plan["source_baseline"],
        "core_reused": core_reused, "core_receipt": ref(output/"receipt.json") if (output/"receipt.json").exists() else None,
        "cpu_inside_gpu_lease": False, "lease_token": None,
        "cpu_seconds": time.process_time()-cpu, "wall_seconds": time.time()-began, "test_locked": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--campaign", type=Path, required=True)
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--checkpoint", type=Path, required=True)
    prep.add_argument("--epoch", type=int, required=True)
    prep.add_argument("--label", required=True)
    prep.add_argument("--attempt", type=Path, required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--attempt", type=Path, required=True)
    gen.add_argument("--device", required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--attempt", type=Path, required=True)
    scoring.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    {"prepare": prepare, "generate": generate, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
