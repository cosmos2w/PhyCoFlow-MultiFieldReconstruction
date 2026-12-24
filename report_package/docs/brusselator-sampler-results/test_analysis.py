"""Synthetic comparison records; no scientific outcomes or model execution."""

import copy
import json

import pytest
from analysis import METRICS, analyze


def fixture():
    expected = {
        "case": "brusselator",
        "source_seed": 142,
        "split": "validation",
        "trajectory_ids": ["a", "b"],
        "frames": [1, 120, 239],
        "draws": 2,
    }
    factors = {
        "Frozen8": 1.3,
        "Frozen8_replay": 1.3,
        "Frozen32": 1.0,
        "Align32": 0.8,
        "Align8_updates": 0.9,
        "Align8_calls": 0.7,
        "Align32+Smoothing32": 0.4,
        "Align8_updates+Smoothing32": 0.5,
        "Align8_calls+Smoothing32": 0.3,
        "ArchivedData+Smoothing32": 0.6,
    }
    records = {}
    for arm, factor in factors.items():
        rows = []
        for identifier, value in [("a", 1), ("b", 3)]:
            for frame in expected["frames"]:
                for draw in range(2):
                    rows.append(
                        {
                            "source_seed": 142,
                            "trajectory_id": identifier,
                            "frame": frame,
                            "draw": draw,
                            "metrics": {m: factor * value for m in METRICS},
                        }
                    )
        records[arm] = {
            "complete": True,
            "identity": copy.deepcopy(expected),
            "rows": rows,
        }
    return records, expected


def test_separate_screens_preserve_expensive_control_and_raw_source_failure():
    records, expected = fixture()
    result = analyze(records, expected)
    assert result["screens"]["alignment_mechanism"]["mean_order_passed"] is True
    assert result["screens"]["training_call_advantage"]["mean_order_passed"] is False
    assert result["screens"]["competitive_raw_source"]["mean_order_passed"] is False
    assert result["means"]["Align32"]["normalized_mse"] == pytest.approx(1.6)
    assert result["comparisons"]["Frozen32"]["normalized_mse"][
        "difference_ci95"
    ] == pytest.approx([-0.6, -0.2])
    assert result["confirmation_claim"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "missing_arm",
        "duplicate_cell",
        "missing_frame",
        "test_split",
        "wrong_seed",
        "nonfinite",
        "missing_metric",
        "frozen_replay",
        "partial",
    ],
)
def test_incomplete_or_mismatched_records_cannot_pass(fault):
    records, expected = fixture()
    r = records["Align32"]
    if fault == "missing_arm":
        del records["Align8_calls"]
    elif fault == "duplicate_cell":
        r["rows"][0] = copy.deepcopy(r["rows"][1])
    elif fault == "missing_frame":
        r["rows"].pop()
    elif fault == "test_split":
        r["identity"]["split"] = "test"
    elif fault == "wrong_seed":
        r["rows"][0]["source_seed"] = 143
    elif fault == "nonfinite":
        r["rows"][0]["metrics"]["normalized_mse"] = float("nan")
    elif fault == "missing_metric":
        del r["rows"][0]["metrics"]["reaction_rate_error"]
    elif fault == "frozen_replay":
        records["Frozen8_replay"]["rows"][0]["metrics"]["v_gradient_error"] += 1
    else:
        r["complete"] = False
    with pytest.raises(ValueError):
        analyze(records, expected)


def test_strict_physics_tie_and_zero_controls_remain_explicit():
    records, expected = fixture()
    records["Frozen32"] = copy.deepcopy(records["Align32"])
    records["ArchivedData+Smoothing32"] = copy.deepcopy(records["Align32"])
    for r in records.values():
        for row in r["rows"]:
            row["metrics"]["normalized_mse"] = 0
    result = analyze(records, expected)
    assert result["screens"]["alignment_mechanism"]["mean_order_passed"] is False
    assert result["screens"]["competitive_raw_source"]["mean_order_passed"] is True
    assert (
        result["screens"]["competitive_raw_source"]["apparent_advantage_uncertain"]
        is True
    )
    assert result["comparisons"]["Frozen32"]["normalized_mse"]["ratio"] is None


def test_collection_requires_all_completed_arms_before_opening_outcomes(tmp_path):
    from collect import completed_statuses

    with pytest.raises(FileNotFoundError, match="Align32/trial_status.json"):
        completed_statuses(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_complete_file_collection_and_checkpoint_corruption(tmp_path):
    import h5py
    from collect import collect, digest, sha

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return sha(path)

    records, expected = fixture()
    expected["trajectory_ids"] = ["1", "2"]
    for record in records.values():
        record["identity"]["trajectory_ids"] = ["1", "2"]
        for row in record["rows"]:
            row["trajectory_id"] = {"a": "1", "b": "2"}[row["trajectory_id"]]
    root = tmp_path / "trial"
    source = tmp_path / "source"
    dataset = tmp_path / "metadata.h5"
    with h5py.File(dataset, "w") as f:
        f["trajectory_id"] = [1, 2]
        f["splits/validation"] = [0, 1]
    config_path = tmp_path / "source_config.json"
    write(config_path, {"data": {"path": str(dataset)}})
    original = {"splits": {"validation": [0, 1]}}
    write(source / "resolved_config.json", original)
    settings = {
        "source_output": str(source),
        "source_config": str(config_path),
        "arms": {},
        "archived_smoothing_validation": str(source / "control.json"),
    }
    imports = {}
    release_path = tmp_path / "release.json"
    settings_path = tmp_path / "settings.json"
    release_sha = write(release_path, {"files": {}, "settings": str(settings_path)})

    def evaluation(
        record, path, checkpoint_root, checkpoint, config_hash, steps, mode, selected
    ):
        record = copy.deepcopy(record)
        record["identity"].update(
            checkpoint=checkpoint,
            checkpoint_sha256=sha(checkpoint_root / checkpoint),
            selected_step=selected,
            config_hash=config_hash,
            sampling_steps=steps,
            mode=mode,
            smoothing_grid=32 if mode == "smooth" else None,
        )
        example = path.with_suffix(".examples.npz")
        example.parent.mkdir(parents=True, exist_ok=True)
        example.write_bytes(b"synthetic example bytes; never loaded as model data")
        record["examples_sha256"] = sha(example)
        checksum = write(path, record)
        write(path.with_suffix(".sha256.json"), {"sha256": checksum})
        return {"path": str(path), "sha256": checksum}

    for arm, n, steps in [
        ("Align32", 32, 1500),
        ("Align8_updates", 8, 1500),
        ("Align8_calls", 8, 5500),
    ]:
        run = root / arm
        imported_sha = write(run / "Base/best.pt", {"synthetic weights": n})
        cfg_hash = f"config-{n}"
        imports[arm] = {"checkpoint_sha256": imported_sha, "config_hash": cfg_hash}
        write(
            run / "Base/complete.json",
            {"complete": True, "best_sha256": imported_sha, "selected_step": 0},
        )
        profile = run / "alignment_v1"
        post_settings = {"steps": steps, "validate_every": 250, "checkpoint_every": 250}
        settings["arms"][arm] = {
            "sampling_steps": n,
            "post": post_settings,
            "training_batch_forward_calls": (n + 1) * steps,
        }
        protocol = {"config_hash": cfg_hash, "settings": post_settings}
        write(profile / "protocol.json", protocol)
        checkpoint_sha = write(
            profile / "Data/best.pt", {"synthetic trained weights": arm}
        )
        complete = {
            "complete": True,
            "steps": steps,
            "selected_step": 250,
            "post_hash": digest(protocol),
            "arm": "Data",
            "terms": [],
            "weight": 0,
            "source_sha256": imported_sha,
            "noop": False,
            "best_validation_mse": 1,
            "best_sha256": checkpoint_sha,
            "seconds": 1,
        }
        write(profile / "Data/complete.json", complete)
        write(
            profile / "Data/history.json",
            [
                {"step": s, "validation_mse": 1 if s == 250 else 2}
                for s in range(0, steps + 1, 250)
            ],
        )
        evaluations = {}
        frozen = {
            "Align32": "Frozen32",
            "Align8_updates": "Frozen8",
            "Align8_calls": "Frozen8_replay",
        }[arm]
        for label, record_name, checkpoint, mode in [
            ("Frozen", frozen, "Base/best.pt", "raw"),
            ("Aligned", arm, "alignment_v1/Data/best.pt", "raw"),
            (
                "Aligned+Smoothing32",
                arm + "+Smoothing32",
                "alignment_v1/Data/best.pt",
                "smooth",
            ),
        ]:
            evaluations[label] = evaluation(
                records[record_name],
                run / f"{label}.json",
                run,
                checkpoint,
                cfg_hash,
                n,
                mode,
                0 if label == "Frozen" else 250,
            )
        write(
            run / "trial_status.json",
            {
                "complete": True,
                "state": "complete",
                "release_sha256": release_sha,
                "confirmation_claim": False,
                "training": complete,
                "evaluations": evaluations,
                "peak_allocated_bytes": 100,
                "invocation_seconds": 2,
            },
        )
    checkpoint_sha = write(
        source / "post_v1/Data/best.pt", {"synthetic archived control": 1}
    )
    write(
        source / "post_v1/Data/complete.json",
        {"complete": True, "best_sha256": checkpoint_sha, "selected_step": 150},
    )
    evaluation(
        records["ArchivedData+Smoothing32"],
        source / "control.json",
        source,
        "post_v1/Data/best.pt",
        digest(original),
        8,
        "smooth",
        150,
    )
    write(settings_path, settings)
    imports_path = tmp_path / "imports.json"
    write(imports_path, {"imports": imports})
    plan = {
        "root": str(root),
        "files": {},
        "release": str(release_path),
        "release_sha256": release_sha,
        "imports_receipt": str(imports_path),
        "expected": expected,
    }
    result = collect(plan)
    assert (
        result["analysis"]["screens"]["alignment_mechanism"]["mean_order_passed"]
        is True
    )
    assert sum(c["spent_updates"] for c in result["costs"].values()) == 8500
    history_path = root / "Align32/alignment_v1/Data/history.json"
    history_text = history_path.read_text()
    history_path.write_text(json.dumps(json.loads(history_text)[:-1]))
    with pytest.raises(ValueError, match="history coverage"):
        collect(plan)
    history_path.write_text(history_text)
    (root / "Align32/alignment_v1/Data/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        collect(plan)
