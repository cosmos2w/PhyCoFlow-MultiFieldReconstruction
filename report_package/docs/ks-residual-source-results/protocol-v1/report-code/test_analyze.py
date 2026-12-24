"""Engineering records only; these values are not scientific results."""

import copy
import hashlib
import json

import pytest
from analyze import METRICS, analyze_records


def records():
    expected = {
        "case": "ks",
        "source_seed": 142,
        "split": "validation",
        "trajectory_ids": ["ic-a", "ic-b"],
        "frames": [None],
        "draws": 2,
    }
    result = {}
    for arm, factor in [("Interpolation", 1), ("Native", 1.2), ("Base", 1.04)]:
        rows = []
        for identifier, value in [("ic-a", 1), ("ic-b", 3)]:
            for draw in range(2):
                rows.append(
                    {
                        "source_seed": 142,
                        "trajectory_id": identifier,
                        "frame": None,
                        "draw": draw,
                        "metrics": {m: factor * value for m in METRICS},
                    }
                )
        result[arm] = {
            "complete": True,
            "identity": copy.deepcopy(expected),
            "rows": rows,
        }
    return result, expected


def test_screen_uses_ratio_of_ic_means_and_retains_failed_native():
    data, expected = records()
    result = analyze_records(data, expected, ratio=1.05)
    assert result["development_screen"]["passed"] is True
    assert result["means"]["Base"]["normalized_mse"] == pytest.approx(2.08)
    assert result["comparisons"]["Native"]["normalized_mse"]["ratio"] == pytest.approx(
        1.2
    )
    assert result["comparisons"]["Base"]["normalized_mse"][
        "difference_ci95"
    ] == pytest.approx([0.04, 0.12])
    assert result["confirmation_claim"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "test_split",
        "wrong_source",
        "partial",
        "nonfinite",
        "missing_metric",
        "bad_composite",
    ],
)
def test_refuses_incomplete_or_mismatched_evidence(fault):
    data, expected = records()
    record = data["Base"]
    if fault == "missing":
        record["rows"].pop()
    elif fault == "duplicate":
        record["rows"][0] = copy.deepcopy(record["rows"][1])
    elif fault == "test_split":
        record["identity"]["split"] = "test"
    elif fault == "wrong_source":
        record["rows"][0]["source_seed"] = 143
    elif fault == "partial":
        record["complete"] = False
    elif fault == "nonfinite":
        record["rows"][0]["metrics"]["normalized_mse"] = float("nan")
    elif fault == "missing_metric":
        del record["rows"][0]["metrics"]["energy_balance_error"]
    elif fault == "bad_composite":
        record["rows"][0]["metrics"]["derivative_composite_error"] *= 2
    with pytest.raises(ValueError):
        analyze_records(data, expected, ratio=1.05)


def test_zero_control_is_explicit_and_physics_failure_cannot_hide_behind_mse():
    data, expected = records()
    for arm in data:
        for row in data[arm]["rows"]:
            row["metrics"]["mean_field_error"] = 0
            if arm == "Base":
                for key in (
                    "temporal_derivative_error",
                    "curvature_error",
                    "derivative_composite_error",
                ):
                    row["metrics"][key] *= 2
    result = analyze_records(data, expected, ratio=1.05)
    assert result["comparisons"]["Base"]["mean_field_error"]["ratio"] is None
    assert result["development_screen"]["passed"] is False
    assert result["development_screen"]["endpoints"]["normalized_mse"] is True


def test_loader_refuses_unfinished_phase_before_reading_outcomes(tmp_path):
    from analyze import load_trial

    with pytest.raises(FileNotFoundError, match="Native/complete.json"):
        load_trial({"source_root": str(tmp_path)})
    assert list(tmp_path.iterdir()) == []


def trial_files(tmp_path):
    def write(name, obj):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))
        return hashlib.sha256(p.read_bytes()).hexdigest()

    data, expected = records()
    lock = {
        "source_root": str(tmp_path),
        "files": {},
        "expected_evaluation": expected,
        "config_hash": "cfg",
        "source_code_hash": "code",
        "phase_steps": {"Native": 8000, "Base": 1500},
        "release_hashes": {},
        "ratio": 1.05,
    }
    parent = None
    for phase in ("Native", "Base"):
        digest = write(f"{phase}/best.pt", {"engineering_checkpoint": phase})
        complete = {
            "complete": True,
            "config_hash": "cfg",
            "source_code_hash": "code",
            "parent_sha256": parent,
            "steps": lock["phase_steps"][phase],
            "selected_step": 250,
            "noop": False,
            "seconds": 1,
            "best_sha256": digest,
        }
        write(f"{phase}/complete.json", complete)
        data[phase]["identity"].update(
            checkpoint=f"{phase}/best.pt", checkpoint_sha256=digest, selected_step=250
        )
        means = {
            arm: {
                m: sum(r["metrics"][m] for r in data[arm]["rows"]) / 4 for m in METRICS
            }
            for arm in ("Interpolation", phase)
        }
        means[f"{phase}/best.pt"] = means.pop(phase)
        write(
            f"{phase}_validation_receipt.json",
            {
                "complete": True,
                "phase": phase,
                "source_result": complete,
                "release_hashes": {},
                "confirmation_claim": False,
                "means": means,
            },
        )
        parent = digest
    data["Interpolation"]["identity"].update(
        checkpoint="Interpolation", checkpoint_sha256=None, selected_step=0
    )
    for arm, record in data.items():
        name = "Interpolation" if arm == "Interpolation" else f"{arm}_best.pt"
        digest = write(f"validation_v1/{name}.json", record)
        write(f"validation_v1/{name}.sha256.json", {"sha256": digest})
    return lock


def test_loader_authenticates_completed_outputs_and_reconciles_receipt(tmp_path):
    from analyze import load_trial

    lock = trial_files(tmp_path)
    result = load_trial(lock)
    assert result["analysis"]["development_screen"]["passed"] is True
    assert len(result["inputs"]) == 12
    (tmp_path / "Base/best.pt").write_text("changed")
    with pytest.raises(ValueError, match="checkpoint"):
        load_trial(lock)


@pytest.mark.parametrize(
    "fault", ["receipt_mean", "short_budget", "wrong_parent", "checksum"]
)
def test_completed_record_does_not_bypass_provenance(tmp_path, fault):
    from analyze import load_trial

    lock = trial_files(tmp_path)
    if fault == "checksum":
        (tmp_path / "validation_v1/Base_best.pt.json").write_text("{}")
    else:
        name = (
            "Base_validation_receipt.json"
            if fault == "receipt_mean"
            else "Base/complete.json"
        )
        path = tmp_path / name
        value = json.loads(path.read_text())
        if fault == "receipt_mean":
            value["means"]["Base/best.pt"]["normalized_mse"] = 0
        elif fault == "short_budget":
            value["steps"] = 1499
        else:
            value["parent_sha256"] = "wrong"
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_trial(lock)
