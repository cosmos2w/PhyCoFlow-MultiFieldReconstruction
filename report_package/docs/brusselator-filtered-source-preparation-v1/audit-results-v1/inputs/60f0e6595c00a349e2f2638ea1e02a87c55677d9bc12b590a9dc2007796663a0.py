"""Prospective matched-IC time/space refinement audit; failures remain artifacts."""

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cases.canonical_extension.data import CASES, file_sha256, solver_class


@torch.no_grad()
def audit_case(
    output,
    *,
    case,
    n,
    dt,
    burn_in,
    duration,
    save_dt,
    seeds,
    device="cpu",
    mean_tolerance=0.01,
    max_tolerance=0.05,
):
    output = Path(output).resolve()
    paths = [output, output.with_suffix(".protocol.json"), output.with_suffix(".sources.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("audit artifacts already exist; use a separately labeled attempt")
    if (
        any(not math.isfinite(v) or v < 0 for v in (mean_tolerance, max_tolerance, burn_in))
        or dt <= 0
        or save_dt <= 0
        or duration < 2 * save_dt
    ):
        raise ValueError("invalid numerical audit time settings or tolerances")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("distinct audit initial-condition seeds required")
    if any(
        not math.isclose(v / dt, round(v / dt), abs_tol=1e-8, rel_tol=0)
        for v in (burn_in, duration, save_dt)
    ) or not math.isclose(duration / save_dt, round(duration / save_dt), abs_tol=1e-8, rel_tol=0):
        raise ValueError("audit times must align with solver steps")
    Solver = solver_class(case)
    solvers = [
        Solver(n, dt=dt, device=device),
        Solver(n, dt=dt / 2, device=device),
        Solver(2 * n, dt=dt / 2, device=device),
    ]
    states = [solver.initial(seeds) for solver in solvers]

    def restrict(fields):
        return fields[..., ::2] if case == "ks" else fields[..., ::2, ::2]

    torch.testing.assert_close(
        solvers[0].fields(states[0]), restrict(solvers[2].fields(states[2])), atol=1e-12, rtol=1e-12
    )
    source_paths = [
        Path(__file__),
        Path(__file__).with_name("data.py"),
        CASES / case / "numerics.py",
    ]
    config = {
        "case": case,
        "n": n,
        "dt": dt,
        "burn_in": burn_in,
        "duration": duration,
        "save_dt": save_dt,
        "seeds": list(seeds),
        "mean_tolerance": mean_tolerance,
        "max_tolerance": max_tolerance,
    }
    protocol = {
        "config": config,
        "source_sha256": {str(p): file_sha256(p) for p in source_paths},
        "normalization": "per-frame per-field reference spatial RMS fluctuation, floored at 1e-4 reference RMS and 1e-12 absolute",
        "comparison": "primary vs half-dt; half-dt vs twice-grid half-dt at shared nodes",
        "criterion": "both comparison means <= mean_tolerance and maxima <= max_tolerance over all recorded trajectory/frame/field cells",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    paths[1].write_text(json.dumps(protocol, indent=2) + "\n")
    paths[2].write_text(json.dumps({str(p): p.read_text() for p in source_paths}, indent=2) + "\n")
    errors = {"time_refinement": [], "space_refinement": []}
    finite, minimum, maximum = True, float("inf"), -float("inf")
    started = perf_counter()
    for step in range(round((burn_in + duration) / dt) + 1):
        if step >= round(burn_in / dt) and (step - round(burn_in / dt)) % round(save_dt / dt) == 0:
            fields = [solver.fields(state) for solver, state in zip(solvers, states)]
            finite = finite and all(bool(torch.isfinite(f).all()) for f in fields)
            if not finite:
                break
            minimum = min(minimum, *(float(f.min()) for f in fields))
            maximum = max(maximum, *(float(f.max()) for f in fields))
            for name, a, b in (
                ("time_refinement", fields[0], fields[1]),
                ("space_refinement", fields[1], restrict(fields[2])),
            ):
                a, b = a.flatten(2), b.flatten(2)
                fluctuation = (b - b.mean(-1, keepdim=True)).square().mean(-1).sqrt()
                floor = (b.square().mean(-1).sqrt() * 1e-4).clamp_min(1e-12)
                scale = torch.maximum(fluctuation, floor)
                errors[name].append(((a - b).square().mean(-1).sqrt() / scale).cpu().numpy())
        if step == round((burn_in + duration) / dt):
            break
        states[0] = solvers[0].step(states[0])
        for i in (1, 2):
            states[i] = solvers[i].step(solvers[i].step(states[i]))
        if (step + 1) % 1000 == 0:
            print(
                f"{case} refinement audit step {step + 1}; {perf_counter() - started:.1f}s",
                flush=True,
            )
    comparisons = {}
    for name, values in errors.items():
        array = np.asarray(values)
        comparisons[name] = {
            "mean": float(array.mean()) if len(array) else None,
            "max": float(array.max()) if len(array) else None,
            "per_frame_trajectory_field": array.tolist(),
        }
    complete_frames = round(duration / save_dt) + 1
    passed = (
        finite
        and len(errors["time_refinement"]) == complete_frames
        and (case != "brusselator" or minimum >= 0)
        and all(
            v["mean"] <= mean_tolerance and v["max"] <= max_tolerance for v in comparisons.values()
        )
    )
    result = {
        "passed": bool(passed),
        "engineering_only": n < 256 or len(seeds) < 12,
        "config": config,
        "protocol_sha256": file_sha256(paths[1]),
        "source_archive_sha256": file_sha256(paths[2]),
        "comparisons": comparisons,
        "saved_frames": len(errors["time_refinement"]),
        "finite": finite,
        "minimum": minimum if math.isfinite(minimum) else None,
        "maximum": maximum if math.isfinite(maximum) else None,
        "seconds": perf_counter() - started,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
