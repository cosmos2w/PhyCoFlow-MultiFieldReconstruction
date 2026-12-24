"""Explicit synthetic file cohort for collector/report qualification, no training."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from cases.canonical_extension.training import write_json
from cases.filtered_matched.collection import METRICS
from cases.filtered_matched.plan import build_search
from cases.filtered_matched.report import finish_report, sha


def fixture(root):
    root = Path(root)
    root.mkdir(parents=True)
    output = root / "filtered_matched_v1"
    (root / "Base").mkdir()
    torch.save({"model_state": {"p": torch.tensor([1.0])}}, root / "Base/best.pt")
    source_hash = sha(root / "Base/best.pt")
    write_json(
        root / "Base/complete.json",
        {"complete": True, "best_sha256": source_hash, "selected_step": 0},
    )
    plan = build_search(inactive_families=[])
    archive = {"fixture.py": "# Synthetic engineering artifact; no model training."}
    code_hash = hashlib.sha256(json.dumps(archive, sort_keys=True).encode()).hexdigest()
    expected = {
        "case": "brusselator",
        "source_seed": 142,
        "config_hash": "engineering-config",
        "split": "validation",
        "trajectory_ids": [str(i) for i in range(70192, 70224)],
        "frames": [1, 120, 239],
        "draws": 2,
        "sampling_steps": 8,
    }
    settings, completed, timings, calibrations = {}, {}, {}, {}
    for lr in sorted({c["lr"] for c in plan["candidates"]}):
        settings[str(lr)] = {"lr": lr, "steps": 300, "validate_every": 50}
        post = output / f"lr{lr:g}"
        protocol = {
            "settings": settings[str(lr)],
            "config_hash": "engineering-config",
            "source_sha256": source_hash,
            "source_code_hash": code_hash,
        }
        write_json(post / "protocol.json", protocol)
        write_json(post / "sources.json", archive)
        write_json(post / "calibration.json", {"inactive_families": [], "engineering_only": True})
        calibrations[str(lr)] = sha(post / "calibration.json")
    for ri, c in enumerate(plan["candidates"]):
        post = output / f"lr{c['lr']:g}"
        protocol = json.loads((post / "protocol.json").read_text())
        post_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        label = "Data" if c["arm"] == "Data" else f"{c['arm']}_w{c['weight']:g}"
        child = post / label
        child.mkdir()
        history = [
            {
                "step": step,
                "validation_mse": 1.0 if step == 0 else 0.8,
                "best_validation_mse": 1.0 if step == 0 else 0.8,
            }
            for step in range(0, 301, 50)
        ]
        model = {"p": torch.tensor([1.0 + 0.001 * ri])}
        state = {
            "model_state": model,
            "config_hash": "engineering-config",
            "post_hash": post_hash,
            "source_sha256": source_hash,
            "step": 50,
        }
        torch.save(state, child / "best.pt")
        torch.save(
            {
                **state,
                "step": 300,
                "selected_step": 50,
                "history": history,
                "optimizer_state": {"state": {0: {"step": torch.tensor(300.0)}}},
            },
            child / "resume.pt",
        )
        complete = {
            "complete": True,
            "post_hash": post_hash,
            "source_sha256": source_hash,
            "arm": c["arm"],
            "weight": c["weight"],
            "terms": [] if c["arm"] == "Data" else c["arm"].split("+"),
            "steps": 300,
            "selected_step": 50,
            "noop": False,
            "best_validation_mse": 0.8,
            "best_sha256": sha(child / "best.pt"),
            "seconds": 1.0,
        }
        write_json(child / "complete.json", complete)
        write_json(child / "history.json", history)
        identity = {
            **expected,
            "checkpoint": str((child / "best.pt").relative_to(root)),
            "checkpoint_sha256": complete["best_sha256"],
            "selected_step": 50,
        }
        evaluation = make_rows(identity, ri)
        path = output / "validation" / f"{c['id']}.json"
        write_json(path, evaluation)
        write_json(path.with_suffix(".sha256.json"), {"sha256": sha(path)})
        gate = {
            "passed": True,
            "optimizer_step": 1,
            "candidate": c["id"],
            "job": "engineering",
            "source_sha256": source_hash,
            "post_hash": post_hash,
            "peak_allocated_bytes": 1024,
            "total_device_bytes": 80 * 1024**3,
            "engineering_only": True,
        }
        write_json(child / "memory_gate.json", gate)
        completed[c["id"]] = {
            "complete_sha256": sha(child / "complete.json"),
            "evaluation_sha256": sha(path),
            "memory_gate_sha256": sha(child / "memory_gate.json"),
        }
        timings[c["id"]] = {
            "training_invocation_seconds": 1.0,
            "evaluation_invocation_seconds": 0.1,
        }
    base = make_rows(
        {
            **expected,
            "checkpoint": "Base/best.pt",
            "checkpoint_sha256": source_hash,
            "selected_step": 0,
        },
        50,
    )
    write_json(output / "validation/Base.json", base)
    write_json(
        output / "validation/Base.sha256.json", {"sha256": sha(output / "validation/Base.json")}
    )
    lock = {
        "source_root": str(root),
        "source_sha256": source_hash,
        "profile": "filtered_matched_v1",
        "plan": plan,
        "expected_evaluation": expected,
        "post_settings": settings,
        "post_source_code_hash": code_hash,
    }
    write_json(output / "collection-lock.json", lock)
    release = {
        "files": {str(root / "Base/best.pt"): source_hash},
        "source_config": {"data": {"engineering_only": True}},
    }
    write_json(output / "execution-release.json", release)
    write_json(
        output / "execution-completion.json",
        {
            "phase": "all_candidates_complete",
            "completed_candidates": completed,
            "release_sha256": sha(output / "execution-release.json"),
            "job": "engineering",
        },
    )
    write_json(
        output / "activity_gate.json",
        {
            "complete": True,
            "source_sha256": source_hash,
            "inactive_families": [],
            "calibrations": calibrations,
        },
    )
    write_json(output / "activity_gate.sha256.json", {"sha256": sha(output / "activity_gate.json")})
    write_json(output / "calibration_timing.json", {"seconds": 1.0, "engineering_only": True})
    write_json(output / "candidate_timings.json", timings)
    for name in ("runtime", "allocation"):
        write_json(output / f"{name}.json", {"engineering_only": True})
    return output, lock


def make_rows(identity, ri):
    return {
        "complete": True,
        "identity": identity,
        "rows": [
            {
                "source_seed": 142,
                "trajectory_id": ic,
                "frame": f,
                "draw": d,
                "metrics": {
                    m: (mi + 1)
                    * (
                        1
                        + 0.001 * ri
                        + 0.002 * ii
                        + 0.0001 * f
                        + 0.003 * d
                        + 0.0002 * ((ri * ii) % 7)
                    )
                    for mi, m in enumerate(METRICS)
                },
            }
            for ii, ic in enumerate(identity["trajectory_ids"])
            for f in identity["frames"]
            for d in (0, 1)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output, lock = fixture(args.output)
    print(json.dumps(finish_report(output, lock)))
