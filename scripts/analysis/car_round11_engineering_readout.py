#!/usr/bin/env python3
"""Summarize completed R11 engineering evidence without inference or auto-adoption."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]

import numpy as np

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest


def reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": digest(path)}


def completed(path):
    value = json.loads(Path(path).read_text())
    if value.get("status") != "completed":
        raise ValueError(f"terminal completed evidence required: {path}")
    return value


def action_summary(receipt):
    result = {}
    for state, attempts in receipt["states"].items():
        result[state] = {}
        for attempt in attempts:
            if "comparisons" not in attempt:
                continue
            groups = {}
            for name, comparisons in attempt["comparisons"].items():
                rows = list(comparisons.values())
                relative = [row["relative_l2"] for row in rows if row.get("relative_l2") is not None]
                groups[name] = {
                    "compared_leaves": len(rows), "passed": all(row["passed"] for row in rows),
                    "failed_elements": sum(row.get("failed_elements", 0) for row in rows),
                    "max_abs": max((row.get("max_abs", 0) for row in rows), default=0),
                    "max_near_zero_abs": max((row.get("near_zero_max_abs", 0) for row in rows), default=0),
                    "maximum_leaf_relative_l2": max(relative) if relative else None,
                }
            result[state][attempt["setting"]] = {
                "qualified": attempt["qualified"], "groups": groups,
                "per_family_rows": attempt["per_family_rows"],
            }
    return {"qualified": receipt["qualified"], "states": result,
                "tolerance": receipt["tolerances_declared_before_candidate"],
                "interpretation": "Pass uses the predeclared componentwise absolute-plus-relative contract. Relative-L2 values are separate diagnostics, not a retrospectively imposed threshold. Instrumented action seconds are not the speed comparison."}


def timing_summary(receipt):
    methods = {}
    for method in ("factored", "joint_selected_family_field"):
        attempts = [row for row in receipt["attempts"] if row["method"] == method]
        if len(attempts) != 2 or any(row["actions_with_active_field_gradient"] != 12 for row in attempts):
            raise ValueError("two complete active-feedback epochs per method required")
        clocks = {}
        for key in ("wall_seconds", "train_seconds", "callback_and_reporting_seconds"):
            values = [row["epoch_timing"][key] for row in attempts]
            clocks[key] = {"values": values, "mean": float(np.mean(values)), "minimum": min(values), "maximum": max(values)}
        histories = []
        for attempt in attempts:
            path = Path(attempt["run"]) / "logs/history.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if len(rows) != 1 or not rows[0]["epoch_complete"] or rows[0]["batches"] != 12:
                raise ValueError("one complete twelve-action timing history required")
            histories.append(rows[0])
        recorded_action_means = {
            key: [row[key] for row in histories] for key in ("data_wait_seconds", "update_seconds")
        }
        methods[method] = {
            "epochs": 2, "accepted_actions": 24, "clocks": clocks,
            "recorded_per_action_mean_seconds": recorded_action_means,
            "allocated_peak_bytes": [row["peak_allocated_bytes"] for row in attempts],
            "reserved_peak_bytes": [row["peak_reserved_bytes"] for row in attempts],
            "peak_scope": "Allocator peak reset after isolated preparation and before the restored full-epoch worker; current allocation/reservation at reset remains included.",
            "epochs_evidence": [reference(Path(row["run"]) / "logs/epoch_timing.jsonl") for row in attempts],
            "history_evidence": [reference(Path(row["run"]) / "logs/history.jsonl") for row in attempts],
            "runs": [row["run"] for row in attempts],
            "execution_environments": [row["execution_environment"] for row in attempts],
        }
    return {"methods": methods, "matched_coupling": receipt["matched_coupling"],
                "measured_epoch_reduction_fraction": receipt["measured_epoch_reduction_fraction"],
                "interpretation": "Balanced incumbent/candidate/candidate/incumbent order; each epoch independently restored from the literal historical Base300 10% objective and Adam/PI state. Two replicates describe this device and workload; they do not establish a broad hardware speed claim."}


def mechanism_summary(path, receipt):
    root = Path(path).parent
    batches = [json.loads(line) for line in (root / "batches.jsonl").read_text().splitlines() if line.strip()]
    conditions = [json.loads(line) for line in (root / "per_condition.jsonl").read_text().splitlines() if line.strip()]
    fields = receipt["field_order"]
    output = {}
    for state, state_evidence in receipt["states"].items():
        rows = [row for row in conditions if row["state"] == state]
        actions = [row for row in batches if row["state"] == state]
        if len(rows) != 800 or len({row["sample_id"] for row in rows}) != 800 or len(actions) != 13:
            raise ValueError("complete independent TRAIN800 clones required at each literal state")
        draws = {}
        for draw in ("action", "independent"):
            values = {}
            for metric in ("member_mse", "ensemble_mean_mse", "population_spread"):
                before = np.asarray([row["draws"][draw]["before"][metric] for row in rows], dtype=float)
                ordinary = np.asarray([row["draws"][draw]["ordinary_after"][metric] for row in rows], dtype=float)
                disabled = np.asarray([row["draws"][draw]["feedback_disabled_after"][metric] for row in rows], dtype=float)
                if before.shape != (800, len(fields)) or not np.isfinite(np.stack((before, ordinary, disabled))).all():
                    raise ValueError("finite field-ordered mechanism values required")
                values[metric] = {"before": before.mean(0).tolist(), "ordinary_after": ordinary.mean(0).tolist(),
                    "feedback_disabled_after": disabled.mean(0).tolist(), "ordinary_delta": (ordinary-before).mean(0).tolist(),
                    "feedback_disabled_delta": (disabled-before).mean(0).tolist(),
                    "ordinary_minus_disabled": (ordinary-disabled).mean(0).tolist(),
                    "conditions_with_lower_ordinary_than_disabled": (ordinary < disabled).sum(0).tolist()}
                saved = np.asarray(state_evidence["summary"]["draws"][draw]["ordinary_minus_disabled"][metric])
                if not np.allclose(saved, values[metric]["ordinary_minus_disabled"], rtol=1e-7, atol=1e-12):
                    raise ValueError("per-condition aggregation differs from the saved mechanism summary")
            draws[draw] = values
        products = {}
        for policy in ("ordinary", "feedback_disabled"):
            value = np.asarray([row["first_order"][policy]["gradient_dot_actual_displacement"] for row in actions])
            products[policy] = {"batch_gradient_dot_actual_displacement": value.tolist(),
                "batches_with_negative_product": (value < 0).sum(0).tolist(), "batch_count": 13,
                "interpretation": "Each product uses the batch-mean physical-risk gradient and actual Adam displacement; negative is predicted descent. These are independently restored actions, not thirteen training updates."}
        output[state] = {"conditions": 800, "independent_restored_batches": 13, "draws": draws,
                             "first_order": products}
    return {"executor": receipt["executor"], "field_order": fields, "states": output,
        "units": "model-field units squared on selected-plus-rotating-complement physical quadrature",
        "source_first_action_rationale": receipt["source_first_action_rationale"],
        "interpretation": "Fixed-state action mechanism only. Same observations; same-draw and independent-latent/complement finite risk checks. This is neither a learning trajectory nor a VALIDATION retention test.",
        "batches": reference(root / "batches.jsonl"), "per_condition": reference(root / "per_condition.jsonl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("action", "recovery", "timing", "mechanism", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("use a new immutable readout path")
    action, recovery, timing, mechanism = [completed(getattr(args, key)) for key in ("action", "recovery", "timing", "mechanism")]
    result = {"schema": "car_round11_engineering_readout_v1", "status": "completed", "test_locked": True,
        "evidence": {key: reference(getattr(args, key)) for key in ("action", "recovery", "timing", "mechanism")},
        "action": action_summary(action), "recovery": recovery, "timing": timing_summary(timing),
        "mechanism": mechanism_summary(args.mechanism, mechanism),
        "adoption": "Coordinator decision required; this readout does not choose an executor or launch work."}
    atomic_json(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
