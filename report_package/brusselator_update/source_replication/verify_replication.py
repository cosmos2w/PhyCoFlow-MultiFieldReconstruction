"""Independent row aggregation and multiplicity-weighted crossed bootstrap."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from frozen_analysis import ARMS, METRICS, PAIRS


def compare(actual, expected):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError("independent verification: changed keys")
        for key, value in expected.items():
            compare(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError("independent verification: changed list")
        for a, e in zip(actual, expected, strict=True):
            compare(a, e)
    elif isinstance(expected, (bool, str)) or expected is None:
        if actual != expected:
            raise ValueError(
                "independent verification: changed decision or availability"
            )
    elif not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-13):
        raise ValueError(f"independent verification: {actual} != {expected}")


def verify_records(records, expected, reported):
    records = {int(seed): arms for seed, arms in records.items()}
    seeds, ids = expected["seeds"], expected["trajectory_ids"]
    if (
        seeds != [143, 144, 145, 146]
        or set(records) != set(seeds)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("independent verification requires complete cohort")
    wanted = {
        (ic, frame, draw) for ic in ids for frame in (1, 120, 239) for draw in (0, 1)
    }
    values = {arm: np.zeros((4, len(ids), len(METRICS))) for arm in ARMS}
    for si, seed in enumerate(seeds):
        if set(records[seed]) != set(ARMS):
            raise ValueError("independent verification requires all arms")
        for arm, record in records[seed].items():
            rows = record["rows"]
            cells = {(r["trajectory_id"], r["frame"], r["draw"]): r for r in rows}
            if (
                record.get("complete") is not True
                or set(cells) != wanted
                or len(rows) != len(wanted)
            ):
                raise ValueError("independent verification requires every row once")
            for ti, ic in enumerate(ids):
                for mi, metric in enumerate(METRICS):
                    entries = [
                        cells[(ic, f, d)]["metrics"][metric]
                        for f in (1, 120, 239)
                        for d in (0, 1)
                    ]
                    if any(not math.isfinite(v) or v < 0 for v in entries):
                        raise ValueError("invalid metric in independent verification")
                    values[arm][si, ti, mi] = math.fsum(entries) / 6
    source_means = {
        arm: np.asarray(
            [
                [math.fsum(row[:, mi]) / len(ids) for mi in range(len(METRICS))]
                for row in matrix
            ]
        )
        for arm, matrix in values.items()
    }
    means = {
        arm: {m: math.fsum(matrix[:, i]) / 4 for i, m in enumerate(METRICS)}
        for arm, matrix in source_means.items()
    }
    per_source = {
        str(s): {
            arm: dict(zip(METRICS, matrix[si].tolist(), strict=True))
            for arm, matrix in source_means.items()
        }
        for si, s in enumerate(seeds)
    }
    compare(reported["means"], means)
    compare(reported["per_source_means"], per_source)
    rng = np.random.default_rng(20260908)
    seed_indices = rng.integers(0, 4, (10000, 4))
    ic_indices = rng.integers(0, len(ids), (10000, len(ids)))
    source_weights = np.asarray(
        [[np.count_nonzero(row == s) for s in range(4)] for row in seed_indices],
        dtype=float,
    )
    ic_weights = np.asarray(
        [[np.count_nonzero(row == i) for i in range(len(ids))] for row in ic_indices],
        dtype=float,
    )
    bootstrap = {
        arm: np.einsum(
            "bs,sim,bi->bm", source_weights, matrix, ic_weights, optimize=True
        )
        / (4 * len(ids))
        for arm, matrix in values.items()
    }
    effects = {}
    for candidate, reference in PAIRS:
        pair = {}
        for mi, metric in enumerate(METRICS):
            reference_mean = means[reference][metric]
            delta = bootstrap[candidate][:, mi] - bootstrap[reference][:, mi]
            reference_samples = bootstrap[reference][:, mi]
            differences = [
                per_source[str(s)][candidate][metric]
                - per_source[str(s)][reference][metric]
                for s in seeds
            ]
            pair[metric] = {
                "difference": means[candidate][metric] - reference_mean,
                "difference_ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
                "relative_change_percent": 100
                * (means[candidate][metric] - reference_mean)
                / reference_mean
                if reference_mean > 0
                else None,
                "relative_ci95_percent": np.percentile(
                    100 * delta / reference_samples, [2.5, 97.5]
                ).tolist()
                if min(reference_samples) > 0
                else None,
                "per_source_difference": dict(
                    zip(map(str, seeds), differences, strict=True)
                ),
                "worst_source_difference": max(differences),
                "leave_one_source_out_difference": {
                    str(s): math.fsum(v for j, v in enumerate(differences) if j != si)
                    / 3
                    for si, s in enumerate(seeds)
                },
            }
        effects[f"{candidate} versus {reference}"] = pair
    compare(reported["contrasts"], effects)
    checks, intervals = {}, {}
    for reference in ("Frozen8+Filter", "ArchivedData+Filter"):
        metrics = effects[f"Filtered8 versus {reference}"]
        checks[reference] = {
            "normalized_mse": metrics["normalized_mse"]["difference"] <= 0,
            "v_gradient_error": metrics["v_gradient_error"]["difference"] < 0,
        }
        intervals[reference] = {
            "normalized_mse": metrics["normalized_mse"]["difference_ci95"][1] <= 0,
            "v_gradient_error": metrics["v_gradient_error"]["difference_ci95"][1] < 0,
        }
    passed = all(all(c.values()) for c in checks.values())
    decision = "fail_development_ordering"
    if passed:
        decision = (
            "pass_development_ordering"
            if all(all(c.values()) for c in intervals.values())
            else "uncertain_development_ordering"
        )
    compare(
        reported["screen"],
        {
            "checks": checks,
            "favorable_interval_checks": intervals,
            "mean_order_passed": passed,
            "decision": decision,
        },
    )
    if (
        reported["source142_included"] is not False
        or reported["confirmation_claim"] is not False
    ):
        raise ValueError("independent verification: scientific scope changed")
    return {
        "means": len(METRICS) * len(ARMS) * 5,
        "contrasts_with_intervals": len(PAIRS) * len(METRICS),
        "screens": 1,
        "raw_rows": sum(len(r["rows"]) for a in records.values() for r in a.values()),
        "scope": "Independent within-IC fsum aggregation and multiplicity-weighted crossed bootstrap; no model or solver rerun.",
    }


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_report(folder, analysis_sha256):
    folder = Path(folder)
    if sha(folder / "analysis.json") != analysis_sha256:
        raise ValueError("report analysis changed")
    payload = json.loads((folder / "analysis.json").read_text())
    receipt = json.loads((folder / "receipt.json").read_text())
    for relative, expected in receipt["artifacts"].items():
        if sha(folder / relative) != expected:
            raise ValueError("report artifact changed")
    if (
        sha(folder / "plan.json") != receipt["plan_sha256"]
        or sha(folder / "imports.json") != receipt["imports_sha256"]
    ):
        raise ValueError("report plan/import changed")
    plan = json.loads((folder / "plan.json").read_text())

    def archived(path):
        path = str(path)
        copy_path = folder / payload["input_copies"][path]
        if sha(copy_path) != payload["input_sha256"][path]:
            raise ValueError("raw input archive changed")
        return json.loads(copy_path.read_text())

    root = Path(plan["output"])
    release = archived(root / "execution-release.json")
    release_hash = payload["input_sha256"][str(root / "execution-release.json")]
    imports = json.loads((folder / "imports.json").read_text())
    canonical_hash = lambda v: hashlib.sha256(
        json.dumps(v, sort_keys=True).encode()
    ).hexdigest()
    if (
        payload["execution_release_sha256"] != release_hash
        or release["plan_digest"] != canonical_hash(plan)
        or release["imports_digest"] != canonical_hash(imports)
    ):
        raise ValueError("independent execution-plan identity mismatch")
    if any(payload["input_sha256"].get(p) != d for p, d in release["files"].items()):
        raise ValueError("independent execution input identity mismatch")
    statuses = {
        seed: archived(root / f"seed{seed}/source_status.json")
        for seed in (143, 144, 145, 146)
    }
    if any(v.get("complete") is not True for v in statuses.values()):
        raise ValueError(
            "independent report verification requires all completed sources"
        )
    records = {}
    for seed, status in statuses.items():
        run_receipt = archived(root / f"seed{seed}/execution.json")
        if (
            run_receipt["release_sha256"] != release_hash
            or str(run_receipt["job"]) != payload["allocation_job"]
            or run_receipt["source_status_sha256"]
            != payload["input_sha256"][str(root / f"seed{seed}/source_status.json")]
        ):
            raise ValueError("independent source execution identity mismatch")
        records[seed] = {
            arm: archived(value["path"]) for arm, value in status["evaluations"].items()
        }
        if records[seed] != payload["records"][str(seed)]:
            raise ValueError("embedded rows differ from raw evaluation archive")
        complete = archived(root / f"seed{seed}/raw/alignment_v1/Data/complete.json")
        history = archived(root / f"seed{seed}/raw/alignment_v1/Data/history.json")
        if [h["step"] for h in history] != list(range(0, 5501, 250)):
            raise ValueError("independent selection-history coverage failed")
        selected = min(history, key=lambda r: r["validation_mse"])
        if (
            complete["steps"] != 5500
            or complete["selected_step"] != selected["step"]
            or complete["best_validation_mse"] != selected["validation_mse"]
        ):
            raise ValueError(
                "independent spent/selected checkpoint reconciliation failed"
            )
        costs = payload["costs"][str(seed)]
        compare(
            {
                k: costs[k]
                for k in (
                    "spent_updates",
                    "selected_step",
                    "noop",
                    "recorded_training_seconds",
                    "training_batch_forward_calls",
                )
            },
            {
                "spent_updates": 5500,
                "selected_step": complete["selected_step"],
                "noop": complete["selected_step"] == 0,
                "recorded_training_seconds": complete["seconds"],
                "training_batch_forward_calls": 49500,
            },
        )
    result = verify_records(
        records,
        {
            "seeds": [143, 144, 145, 146],
            "trajectory_ids": plan["validation_trajectory_ids"],
            "frames": plan["frames"],
            "draws": plan["draws"],
        },
        payload["analysis"],
    )
    if result["raw_rows"] != payload["row_count"]:
        raise ValueError("independent row count differs")
    result.update(
        cost_sources=4,
        analysis_sha256=analysis_sha256,
        authenticated_artifacts=len(receipt["artifacts"]),
        verifier_sha256=sha(__file__),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--analysis-sha256", required=True)
    args = parser.parse_args()
    destination = args.report / "independent-verification.json"
    if destination.exists():
        raise FileExistsError("preserve prior verification")
    result = verify_report(args.report, args.analysis_sha256)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
