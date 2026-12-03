#!/usr/bin/env python3
"""Resume the exact selected R11 state to authorized epoch 1250 or 1500."""
from __future__ import annotations

import argparse
import hashlib
import os
import signal
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_round11_extension import (
    ARM,
    bootstrap,
    checked,
    load,
    reference,
    validate_extension,
    validate_recovery,
    validate_segment,
)


def run(args):
    # Refuse every other age before loading scientific modules or CUDA.
    if type(args.stop_epoch) is not int or args.stop_epoch not in (1250, 1500):
        raise ValueError("extension admits only epoch 1250 and the hard stop at 1500")
    contract = validate_extension(args.campaign, args.authorization)
    if reference(__file__) != contract["operational_code"][Path(__file__).name]:
        raise ValueError("use the exact authorized extension worker")
    source = load(args.training_result)
    run_dir = Path(contract["run_dir"])
    recovery = getattr(args, "recovery_decision", None)
    start_epoch = validate_segment(contract, source, args.stop_epoch,
        checkpoint_ref=None if recovery else reference(run_dir / "checkpoints/last.pt"))
    expected_step = (validate_recovery(contract, recovery, reference(args.training_result), args.stop_epoch)
                     if recovery else start_epoch * 12)
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token or "CAR_ROUND11_LEASE_STOP_AT" not in os.environ:
        raise ValueError("extension training requires an inclusive Round 11 lease")
    bootstrap(contract)
    import torch
    import yaml

    from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    from scripts.posttraining.prepare_car_round11 import campaign_path, validate_recipe
    from scripts.posttraining.run_car_round9 import (
        arm_writer,
        execution_environment,
        preserve_checkpoint,
    )

    campaign = campaign_path(args.campaign)
    output = args.result.resolve()
    if output.exists() or not output.is_relative_to(campaign / "operations/Extension1500_v1"):
        raise ValueError("use a fresh extension-owned training receipt")
    cfg = yaml.safe_load(checked(contract["saved_config"]).read_text())
    declaration = load(checked(contract["extension_matrix"]))["arms"][ARM]
    expected = yaml.safe_load(checked(declaration["config"]).read_text())
    actual = deepcopy(cfg)
    for value in (expected, actual):
        value["runtime"].pop("device", None)
    if expected != actual:
        raise ValueError("extension cannot migrate or rewrite the saved scientific configuration")
    validate_recipe(cfg)
    with arm_writer(campaign, ARM):
        validate_segment(contract, source, args.stop_epoch,
            checkpoint_ref=None if recovery else reference(run_dir / "checkpoints/last.pt"))
        if recovery:
            validate_recovery(contract, recovery, reference(args.training_result), args.stop_epoch)
        state = load_project_checkpoint(run_dir / "checkpoints/last.pt")
        start_step = state["global_step"]
        if start_step != expected_step:
            raise ValueError("retained checkpoint global step differs from the completed segment")
        del state
        cfg["runtime"]["device"] = args.device
        requested = False
        def stop(_sig, _frame):
            nonlocal requested
            requested = True
        old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        stop_at = float(os.environ["CAR_ROUND11_LEASE_STOP_AT"])
        torch.set_num_threads(4)
        started = time.time()
        try:
            resumed = run_post_training(cfg, case_dir=Path(os.environ["CAR_REPO_ROOT"]) / "cases/turbulent_combustion",
                resume=run_dir, execution_end_epoch=args.stop_epoch, capture_score_components=True,
                budget_stop_requested=lambda step, _: requested or step >= args.stop_epoch * 12 or time.time() >= stop_at)
        finally:
            for sig, previous in old.items():
                signal.signal(sig, previous)
        if resumed != run_dir or reference(run_dir / "resolved_config.yaml") != contract["saved_config"]:
            raise ValueError("extension changed the retained run or saved configuration bytes")
        checked(contract["start_checkpoint"])
        checked(source["checkpoint"])
        rolling = run_dir / "checkpoints/last.pt"
        final_step = int(load_project_checkpoint(rolling)["global_step"])
        if not start_step <= final_step <= args.stop_epoch * 12:
            raise ValueError("worker exceeded its authorized epoch boundary")
        reached = final_step == args.stop_epoch * 12
        suffix = f"epoch_{args.stop_epoch:03d}" if reached else (
            f"extension_paused_{hashlib.sha256(token.encode()).hexdigest()[:16]}_step_{final_step:08d}")
        preserved = preserve_checkpoint(rolling, run_dir / f"checkpoints/round11_{suffix}_rolling.pt")
        atomic_json(output, {"schema": "car_round11_training_result_v1", "arm": ARM, "run_dir": str(run_dir),
            "target_epoch": args.stop_epoch, "start_step": start_step, "global_step": final_step,
            "reporting_epoch": final_step / 12, "new_epoch_exposures": (final_step - start_step) / 12,
            "condition_visits": (final_step - start_step) * 64,
            "dataset_pass_equivalents": (final_step - start_step) * 64 / 8000,
            "target_reached": reached, "disposition": "target_reached" if reached else "budget_paused",
            "checkpoint": reference(preserved), "saved_config": reference(run_dir / "resolved_config.yaml"),
            "prepared_config": declaration["config"], "matrix": contract["extension_matrix"],
            "extension_authorization": contract["authorization"], "previous_training_result": reference(args.training_result),
            "continuation_decision": contract["authorization"], "execution_end_epoch": args.stop_epoch,
            "recovery_decision": reference(recovery) if recovery else None,
            "lease_token": token, "start_unix": started, "end_unix": time.time(), "test_locked": True,
            "execution_environment": execution_environment(torch, args.device),
            "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved()}})
        print(output, flush=True)
        if not reached:
            raise RuntimeError("paused before milestone; retain the state and failed lease cost for diagnosis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "authorization", "training-result", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--recovery-decision", type=Path)
    parser.add_argument("--device", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
