"""Short-lived CPU process tree for lease and trajectory signal tests."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def training_child(args):
    from scripts.posttraining.run_car_round9 import preserve_checkpoint, ref

    run = args.campaign / f"runs/formal/{args.arm}/signal_fixture"
    run.mkdir(parents=True, exist_ok=True)

    def save_and_exit(_number, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(0.25)
        checkpoint = run / "checkpoints/last.pt"
        write(checkpoint, {"global_step": 12})
        snapshot = preserve_checkpoint(checkpoint, run / "checkpoints/round9_paused_fixture_rolling.pt")
        write(args.result, {"schema": "car_round9_training_result_v1", "arm": args.arm,
                            "run_dir": str(run), "target_reached": False, "start_step": 0,
                            "global_step": 12, "checkpoint": ref(snapshot), "test_locked": True,
                            "lease_token": os.environ["CAR_ROUND9_LEASE_TOKEN"]})
        (args.campaign / "saved.marker").write_text("saved")
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, save_and_exit)
    (args.campaign / "ready.pid").write_text(str(os.getpid()))
    while True:
        signal.pause()


def trajectory(args):
    from phycoflow_reconstruction.training import run_store
    from scripts.posttraining import run_car_round9 as driver

    run_store.load_project_checkpoint = lambda path: json.loads(Path(path).read_text())
    launch = subprocess.Popen

    def fixture_worker(command, **kwargs):
        def option(name):
            return command[command.index(name) + 1]
        return launch([sys.executable, __file__, "child", "--campaign", option("--campaign"),
                       "--arm", option("--arm"), "--result", option("--result")], **kwargs)

    driver.subprocess.Popen = fixture_worker
    driver.trajectory(argparse.Namespace(campaign=args.campaign, source_baseline=args.baseline,
        arm=args.arm, stop_epoch=25, name="SignalFixture", resume=None, continue_from=None,
        review_decision=None, device="cuda:0"))


def orphan(args):
    child = os.fork()
    if child:
        # Ensure the child installed its handler before the direct parent exits.
        while not (args.campaign / "orphan_ready.pid").is_file():
            time.sleep(0.01)
        return

    def stopped(_number, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(0.2)
        (args.campaign / "orphan_saved.marker").write_text("stopped")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stopped)
    (args.campaign / "orphan_ready.pid").write_text(str(os.getpid()))
    while True:
        signal.pause()


def lease(args):
    from scripts.posttraining import lease_car_round9 as launcher
    from scripts.posttraining import prepare_car_round4
    from phycoflow_reconstruction.training import run_store

    real_path = Path
    launcher.Path = lambda value: (args.campaign.parent if str(value) == "/data2/wanglz/PhyCoFlow-MultiFieldReconstruction"
                                   else real_path(value))
    prepare_car_round4.device_identity = lambda: {"uuid": "fixture-device"}
    run_store.load_project_checkpoint = lambda path: json.loads(Path(path).read_text())
    runtime = args.campaign / "runtime.json"
    write(runtime, {"cuda_visible_devices": "0"})
    child_command = [sys.executable, __file__, args.child_mode, "--campaign", str(args.campaign),
                     "--arm", args.arm, "--baseline", str(args.baseline)]
    launcher.run(argparse.Namespace(campaign=args.campaign, runtime=runtime, phase="learning", label="fixture",
        max_seconds=60., epoch_exposures=25., child_command=child_command,
        exposure_receipt=(args.campaign / f"operations/trajectories/{args.arm}/SignalFixture/receipt.json"
                          if args.capture_actual else None)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("child", "trajectory", "orphan", "lease"))
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--arm", default="ProgressiveBudget_BaseShape")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--child-mode", default="trajectory")
    parser.add_argument("--capture-actual", action="store_true")
    args = parser.parse_args()
    {"child": training_child, "trajectory": trajectory, "orphan": orphan, "lease": lease}[args.mode](args)


if __name__ == "__main__":
    main()
