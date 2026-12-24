"""Cohort execution with explicit analysis-code binding, using the frozen held-out evaluator."""

import json
import math
from pathlib import Path

from analyze_canonical import aggregate
from canonical_benchmark import file_sha256, write_json
from confirmation_decisions import assess_confirmation
from confirmation_statistics import paired_effect, paired_sensitivity
from heldout_evaluate import evaluate_locked, validate_lock

APPROVED_DECISION_PARAMETERS = {
    "integral_margin": 0.1,
    "mse_margin": 0.05,
    "vorticity_superiority_margin": 0.0,
    "pde_vorticity_margin": 0.1,
    "bootstrap_draws": 20000,
    "bootstrap_seed": 202709,
    "interval": "two-sided 95% percentile",
    "comparison": "upper endpoint strictly below margin",
    "claim_order": ["usefulness", "pde_comparability", "abc_increment"],
}


def implementation_sources():
    return {
        name: file_sha256(Path(__file__).with_name(name))
        for name in (
            "confirmation_run.py",
            "confirmation_decisions.py",
            "confirmation_statistics.py",
            "analyze_canonical.py",
        )
    }


def verify_analysis_binding(lock_path, lock_sha256):
    """Verify the externally pinned lock and analysis implementation before evaluation."""
    lock_path = Path(lock_path).resolve()
    if file_sha256(lock_path) != lock_sha256:
        raise ValueError("confirmation lock checksum mismatch")
    lock = json.loads(lock_path.read_text())
    record = lock["analysis"]
    if file_sha256(record["path"]) != record["sha256"]:
        raise ValueError("confirmation analysis checksum mismatch")
    analysis = json.loads(Path(record["path"]).read_text())
    if analysis["implementation_sha256"] != implementation_sources():
        raise ValueError("confirmation analysis implementation changed")
    if analysis.get("decision_parameters") != APPROVED_DECISION_PARAMETERS:
        raise ValueError("confirmation decision parameters differ from the approved implementation")
    approval_record = analysis["approval"]
    if file_sha256(approval_record["path"]) != approval_record["sha256"]:
        raise ValueError("confirmation approval checksum mismatch")
    approval = json.loads(Path(approval_record["path"]).read_text())
    if (
        approval["status"] != "user_approved_analysis_plan_not_yet_locked"
        or approval["integral_guardrail"]["relative_margin"] != 0.1
        or approval["unchanged_primary_margins"]
        != {
            "normalized_mse": 0.05,
            "native_vorticity_superiority": 0.0,
            "native_vorticity_pde_noninferiority": 0.1,
        }
    ):
        raise ValueError("confirmation approval does not match the implemented primary margins")
    if not isinstance(analysis.get("engineering_only"), bool):
        raise TypeError("confirmation requires an explicit engineering label")
    if not analysis["engineering_only"] and (
        [r["seed"] for r in lock["runs"]] != [142, 143, 144, 145, 146]
        or lock["datasets"]["confirmation"]["expected_trajectories"] != 64
    ):
        raise ValueError("confirmation production requires five sources and 64 fresh trajectories")
    return lock, analysis


def run_confirmation_cohort(
    lock_path, *, lock_sha256, output, dataset_key="confirmation", condition_key="canonical"
):
    """Evaluate all locked source/checkpoint cells and record complete cache identities."""
    lock_path, output = Path(lock_path).resolve(), Path(output).resolve()
    lock, analysis = verify_analysis_binding(lock_path, lock_sha256)
    if {"dataset": dataset_key, "condition": condition_key} not in analysis["evaluation_tasks"]:
        raise ValueError("confirmation task is not in the frozen analysis")
    # Complete read-only validation before the first output or reconstruction.
    for source in lock["runs"]:
        validate_lock(
            lock_path, source["path"], dataset_key=dataset_key, condition_key=condition_key
        )
    identity = {
        "lock_sha256": lock_sha256,
        "dataset": dataset_key,
        "condition": condition_key,
        "implementation_sha256": implementation_sources(),
    }
    manifest = output / "run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("confirmation cohort identity changed; preserve the previous output")
    write_json(manifest, identity)
    completed = []
    for source in lock["runs"]:
        verify_analysis_binding(lock_path, lock_sha256)
        folder = output / f"seed{source['seed']}"
        rows = evaluate_locked(
            source["path"], lock_path, folder, dataset_key=dataset_key, condition_key=condition_key
        )
        completed.append(
            {
                "seed": source["seed"],
                "rows": len(rows),
                "artifacts": {p.name: file_sha256(p) for p in folder.iterdir() if p.is_file()},
            }
        )
        write_json(output / "progress.json", {**identity, "completed_sources": completed})
    verify_analysis_binding(lock_path, lock_sha256)
    result = {
        "status": "completed_locked_cohort_evaluation",
        **identity,
        "rows": sum(source["rows"] for source in completed),
        "completed_sources": completed,
        "engineering_only": analysis["engineering_only"],
        "main_confirmation_evaluated": not analysis["engineering_only"]
        and dataset_key == "confirmation",
        "scientific_goal_complete": False,
    }
    write_json(output / "complete.json", result)
    return result


def collect_confirmation(lock_path, *, lock_sha256, output, completion_sha256):
    """Read complete pinned cohort evidence; missing caches fail, never trigger evaluation."""
    output = Path(output).resolve()
    lock, analysis = verify_analysis_binding(lock_path, lock_sha256)
    verified = {}

    def read(path, digest):
        path = Path(path).resolve()
        if file_sha256(path) != digest:
            raise ValueError(f"confirmation evidence checksum mismatch: {path}")
        verified[str(path)] = digest
        return json.loads(path.read_text())

    complete = read(output / "complete.json", completion_sha256)
    dataset_key, condition_key = complete["dataset"], complete["condition"]
    if (
        complete["status"] != "completed_locked_cohort_evaluation"
        or complete["lock_sha256"] != lock_sha256
        or complete["implementation_sha256"] != implementation_sources()
        or complete["engineering_only"] != analysis["engineering_only"]
        or {"dataset": dataset_key, "condition": condition_key} not in analysis["evaluation_tasks"]
        or [s["seed"] for s in complete["completed_sources"]] != [s["seed"] for s in lock["runs"]]
    ):
        raise ValueError("confirmation completion differs from the locked cohort")
    rows, expected_cells, schema = [], [], None
    for source, record in zip(lock["runs"], complete["completed_sources"]):
        bound = validate_lock(
            lock_path, source["path"], dataset_key=dataset_key, condition_key=condition_key
        )
        seed = source["seed"]
        grid = json.loads(Path(bound["dataset"]["manifest"]["path"]).read_text())["metadata"]["n"]
        folder = output / f"seed{seed}"
        files = {"protocol.json", *(f"{label}.json" for label in source["checkpoints"])}
        if set(record["artifacts"]) != files:
            raise ValueError("confirmation completion must retain all checkpoints")
        protocol = read(folder / "protocol.json", record["artifacts"]["protocol.json"])
        if (
            protocol["lock_sha256"] != lock_sha256
            or protocol["source_run"] != str(Path(source["path"]).resolve())
            or protocol["dataset_key"] != dataset_key
            or protocol["condition_key"] != condition_key
            or protocol["config_hash"] != bound["resolved"]["config_hash"]
            or {tuple(cell) for cell in protocol["expected_cells"]} != bound["cells"]
            or len(protocol["expected_cells"]) != len(bound["cells"])
            or set(protocol["selected_steps"]) != set(source["checkpoints"])
        ):
            raise ValueError("confirmation cache protocol differs from locked inputs")
        metric_names = set(protocol["metric_names"])
        if schema is None:
            schema = metric_names
        if metric_names != schema or (
            not analysis["engineering_only"] and metric_names != set(analysis["metric_names"])
        ):
            raise ValueError("confirmation metric schema changed")
        condition = bound["condition"]
        count = 0
        for label, checkpoint in source["checkpoints"].items():
            cache = read(folder / f"{label}.json", record["artifacts"][f"{label}.json"])
            if cache["identity"] != {
                "protocol_sha256": record["artifacts"]["protocol.json"],
                "checkpoint_sha256": checkpoint["sha256"],
            }:
                raise ValueError("confirmation cache identity mismatch")
            block = cache["rows"]
            if (
                len(block) != len(bound["cells"])
                or {(r["trajectory"], r["frame"], r["draw"]) for r in block} != bound["cells"]
            ):
                raise ValueError("confirmation requires complete unique paired cache cells")
            fixed = {
                "arm": label,
                "seed": seed,
                "selected_step": protocol["selected_steps"][label],
                "checkpoint": str(Path(checkpoint["path"]).resolve()),
                "native_grid": grid,
                "reynolds": bound["dataset"]["reynolds"],
                "sensor_count": condition["sensors"],
                "sensor_layout": condition["layout"],
                "noise_std_training_units": condition["noise_std"],
                "layout_seed": condition["layout_seed"],
            }
            for row in block:
                if (
                    any(row.get(k) != value for k, value in fixed.items())
                    or row["initial_seed"] != bound["initial_seeds"][row["trajectory"]]
                    or set(row) - set(fixed) - {"trajectory", "frame", "draw", "initial_seed"}
                    != schema
                    or any(
                        isinstance(row[k], bool)
                        or not isinstance(row[k], (float, int))
                        or not math.isfinite(row[k])
                        for k in schema
                    )
                ):
                    raise ValueError(
                        "confirmation cache contains mismatched metadata or nonfinite metrics"
                    )
            if (
                "selected_step" in checkpoint
                and protocol["selected_steps"][label] != checkpoint["selected_step"]
            ):
                raise ValueError("confirmation checkpoint step differs from analysis lock")
            rows.extend(block)
            count += len(block)
        if count != record["rows"]:
            raise ValueError("confirmation source row count mismatch")
        expected_cells.extend((seed, *cell) for cell in sorted(bound["cells"]))
    if len(rows) != complete["rows"]:
        raise ValueError("confirmation total row count mismatch")
    verify_analysis_binding(lock_path, lock_sha256)
    return {
        "rows": rows,
        "expected_cells": expected_cells,
        "metrics": sorted(schema),
        "lock": lock,
        "analysis": analysis,
        "complete": complete,
        "verified_files": verified,
    }


def analyze_confirmation_cohort(
    lock_path, *, lock_sha256, output, completion_sha256, analysis_output
):
    """Authenticate complete outcomes, then apply the fixed arithmetic without reselection."""
    analysis_output = Path(analysis_output)
    if analysis_output.exists():
        raise FileExistsError("preserve the existing confirmation analysis")
    evidence = collect_confirmation(
        lock_path, lock_sha256=lock_sha256, output=output, completion_sha256=completion_sha256
    )
    analysis, complete = evidence["analysis"], evidence["complete"]
    rows, cells, metrics = evidence["rows"], evidence["expected_cells"], evidence["metrics"]
    stages, roles = analysis["checkpoint_stages"], analysis["arms"]
    draws = (
        analysis.get("engineering_bootstrap_draws", 100) if analysis["engineering_only"] else 20000
    )
    if set(stages) != {"selected", "final"} or set(stages["selected"]) != set(stages["final"]):
        raise ValueError("confirmation requires separate matched selected and final stages")
    expected_arms = {arm for stage in stages.values() for arm in stage.values()}
    if {row["arm"] for row in rows} != expected_arms or not set(roles.values()) <= set(
        stages["selected"].values()
    ):
        raise ValueError("confirmation analysis arm mapping differs from the locked evidence")
    primary = complete["dataset"] == "confirmation" and complete["condition"] == "canonical"
    decisions = (
        assess_confirmation(
            rows, arms=roles, expected_cells=cells, integral_margin=0.1, draws=draws
        )
        if primary
        else None
    )
    contrasts = {}
    for stage, labels in stages.items():
        contrasts[stage] = {}
        for label, arm in labels.items():
            if label == "Data":
                continue
            contrasts[stage][label] = {
                metric: paired_effect(
                    rows,
                    arm,
                    labels["Data"],
                    metric,
                    expected_cells=cells,
                    draws=draws,
                    relative=not metric.endswith("vorticity_correlation"),
                )
                for metric in metrics
            }
    seeds = sorted({cell[0] for cell in cells})
    sensitivity = {
        metric: paired_sensitivity(
            rows,
            roles["candidate"],
            roles["data"],
            metric,
            expected_cells=cells,
            source_cohorts=analysis["source_cohorts"],
            draws=draws,
        )
        for metric in (
            "normalized_mse",
            "vorticity_relative_l2",
            "enstrophy_relative_error",
            "energy_dissipation_absolute_error",
        )
    }
    result = {
        "status": "completed_locked_numerical_analysis",
        "lock_sha256": lock_sha256,
        "completion_sha256": completion_sha256,
        "dataset": complete["dataset"],
        "condition": complete["condition"],
        "engineering_only": analysis["engineering_only"],
        "main_confirmation_evaluated": complete["main_confirmation_evaluated"],
        "scientific_goal_complete": False,
        "decisions": decisions,
        "contrasts": contrasts,
        "metrics": metrics,
        "expected_cells": cells,
        "checkpoint_stages": stages,
        "arms": roles,
        "source_seeds": seeds,
        "source_cohorts": analysis["source_cohorts"],
        "source_sensitivity": sensitivity,
        "means": {metric: aggregate(rows, metric) for metric in metrics},
        "per_source_means": {
            str(seed): {
                metric: aggregate([row for row in rows if row["seed"] == seed], metric)
                for metric in metrics
            }
            for seed in seeds
        },
        "selected_steps": {
            arm: {
                str(seed): sorted(
                    {r["selected_step"] for r in rows if r["arm"] == arm and r["seed"] == seed}
                )
                for seed in seeds
            }
            for arm in sorted(expected_arms)
        },
        "verified_files": evidence["verified_files"],
        "implementation_sha256": implementation_sources(),
        "bootstrap_draws": draws,
        "bootstrap_seed": 202709,
        "interpretation": (
            "Engineering fixture only; not fresh scientific evidence"
            if analysis["engineering_only"]
            else "Fresh trajectory evidence conditional on frozen method selection; ordered gates apply only to canonical Re=40 selected checkpoints. Other contrasts are descriptive, not multiplicity-protected."
        ),
    }
    verify_analysis_binding(lock_path, lock_sha256)
    for path, digest in evidence["verified_files"].items():
        if file_sha256(path) != digest:
            raise ValueError("confirmation evidence changed during analysis")
    write_json(analysis_output, result)
    return result
