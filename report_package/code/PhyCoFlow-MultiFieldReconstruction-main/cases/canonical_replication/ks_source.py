"""Replicate the existing residual source without changing its implementation hash."""

import math
from time import perf_counter

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.evaluation import evaluate_checkpoint
from cases.canonical_extension.training import write_json


def acquire_source(experiment):
    """Complete fresh Native/Base budgets, preserving the first optimizer update."""
    source = experiment.output
    if experiment.data.case != "ks" or "residual_adapter" not in experiment.cfg:
        raise ValueError("a KS residual source is required")
    if not experiment.data.engineering_only and any(
        experiment.cfg[k] != v
        for k, v in {
            "native_steps": 8000,
            "alignment_steps": 1500,
            "sampling_steps": 8,
            "batch_size": 4,
            "residual_native_retention": 0.1,
        }.items()
    ):
        raise ValueError("production source differs from frozen acquisition recipe")
    if any(
        (source / phase / name).exists()
        for phase in ("Native", "Base")
        for name in ("resume.pt", "complete.json")
    ):
        raise ValueError("existing source optimization requires separate resume review")
    cuda = experiment.data.device.type == "cuda"
    phases, evaluations, timers, pilots = {}, {}, {}, {}
    started = perf_counter()
    status_path = source / "acquisition_status.json"
    try:
        for phase, budget in (
            ("Native", experiment.cfg["native_steps"]),
            ("Base", experiment.cfg["alignment_steps"]),
        ):
            write_json(
                status_path,
                {"state": phase, "complete": False, "source_seed": experiment.cfg["seed"]},
            )
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            first = experiment.train_phase(phase, max_updates=1)
            if cuda:
                torch.cuda.synchronize()
            state = torch.load(source / phase / "resume.pt", map_location="cpu", weights_only=False)
            parent = None if phase == "Native" else phases["Native"]["best_sha256"]
            optimizer = state["optimizer_state"]["state"]
            if (
                state["step"] != 1
                or state["config_hash"] != experiment.config_hash
                or state["parent_sha256"] != parent
                or not optimizer
                or not state["ema_state"]
                or any(float(value["step"]) != 1 for value in optimizer.values())
            ):
                raise ValueError("first update must preserve optimizer, EMA and source identity")
            peak = torch.cuda.max_memory_allocated() if cuda else None
            total = torch.cuda.get_device_properties(0).total_memory if cuda else None
            pilot = {
                "phase": phase,
                "optimizer_step": 1,
                "resume_sha256": file_sha256(source / phase / "resume.pt"),
                "peak_allocated_bytes": peak,
                "total_device_bytes": total,
                "seconds": perf_counter() - tick,
                "engineering_only": experiment.data.engineering_only,
            }
            write_json(source / f"{phase}_pilot.json", pilot)
            if cuda and (not math.isfinite(peak) or not 0 < peak <= total - 14 * 1024**3):
                raise ValueError("first update lacks 14 GiB allocated-memory headroom")
            del state
            phases[phase] = first if first["complete"] else experiment.train_phase(phase)
            if phases[phase]["complete"] is not True or phases[phase]["steps"] != budget:
                raise ValueError("full declared source budget must complete")
            if cuda:
                torch.cuda.synchronize()
            timers[phase] = {
                "training_invocation_seconds": perf_counter() - tick,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            }
            pilots[phase] = pilot
            tick = perf_counter()
            for role, checkpoint in (
                ("Interpolation", "Interpolation"),
                (phase, f"{phase}/best.pt"),
            ):
                evaluations[role] = evaluate_checkpoint(
                    experiment,
                    checkpoint,
                    source / "validation_v1" / f"{role}.json",
                    split="validation",
                    draws=2,
                    batch_size=4,
                )
            if cuda:
                torch.cuda.synchronize()
            timers[phase]["evaluation_invocation_seconds"] = perf_counter() - tick
        result = {
            "complete": True,
            "source_seed": experiment.cfg["seed"],
            "config_hash": experiment.config_hash,
            "engineering_only": experiment.data.engineering_only,
            "phases": phases,
            "evaluations": evaluations,
            "timers": timers,
            "pilots": pilots,
            "residual_calibration_sha256": file_sha256(source / "residual_calibration.json"),
            "total_invocation_seconds": perf_counter() - started,
            "confirmation_claim": False,
        }
        write_json(source / "source_status.json", result)
        write_json(
            status_path,
            {
                "state": "complete",
                "complete": True,
                "source_seed": experiment.cfg["seed"],
                "source_status_sha256": file_sha256(source / "source_status.json"),
            },
        )
        return result
    except BaseException as error:
        write_json(
            status_path,
            {
                "state": "failed",
                "complete": False,
                "source_seed": experiment.cfg["seed"],
                "error": repr(error),
            },
        )
        raise
