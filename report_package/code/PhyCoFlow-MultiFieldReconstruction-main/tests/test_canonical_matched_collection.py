"""Synthetic files exercise complete-cohort authentication without GPU outcomes."""

import hashlib
import json

import pytest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    from cases.canonical_matched.collection import METRICS
    from cases.canonical_matched.plan import build_search

    root = tmp_path / "source"
    (root / "Base").mkdir(parents=True)
    (root / "Base/best.pt").write_bytes(b"engineering source checkpoint")
    source_hash = digest(root / "Base/best.pt")
    write(
        root / "Base/complete.json",
        {"complete": True, "best_sha256": source_hash, "selected_step": 1500},
    )
    plan = build_search(inactive_families=["B_SF", "C"])
    archive = {"fixture.py": "# synthetic artifact fixture only"}
    code_hash = hashlib.sha256(json.dumps(archive, sort_keys=True).encode()).hexdigest()
    expected = {
        "case": "ks",
        "source_seed": 142,
        "config_hash": "fixture-config",
        "dataset_sha256": "fixture-data",
        "normalization_sha256": "fixture-normalizer",
        "normalization_source_sha256": "fixture-data",
        "split": "validation",
        "trajectory_ids": ["a", "b"],
        "frames": [None],
        "draws": 2,
        "batch_size": 4,
        "sensor_protocol": {"fixture": True},
        "source_code_hash": "fixture-metrics",
        "sampling_steps": 8,
    }
    profile = "matched_post_v1"
    directory = root / profile
    post_settings = {"2e-05": {"lr": 2e-5, "steps": 300, "validate_every": 50}}
    identity = {
        "settings": post_settings["2e-05"],
        "config_hash": "fixture-config",
        "source_sha256": source_hash,
        "source_code_hash": code_hash,
    }
    post_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    post = directory / "lr2e-05"
    write(post / "protocol.json", identity)
    write(post / "sources.json", archive)
    for candidate in plan["candidates"]:
        label = (
            "Data" if candidate["arm"] == "Data" else f"{candidate['arm']}_w{candidate['weight']:g}"
        )
        child = post / label
        child.mkdir()
        (child / "best.pt").write_bytes(candidate["id"].encode())
        complete = {
            "complete": True,
            "post_hash": post_hash,
            "source_sha256": source_hash,
            "arm": candidate["arm"],
            "terms": [] if candidate["arm"] == "Data" else candidate["arm"].split("+"),
            "weight": candidate["weight"],
            "steps": 300,
            "selected_step": 50,
            "noop": False,
            "best_validation_mse": 0.8,
            "best_sha256": digest(child / "best.pt"),
            "seconds": 1.0,
        }
        write(child / "complete.json", complete)
        write(
            child / "history.json",
            [
                {
                    "step": step,
                    "validation_mse": 1.0 if step == 0 else 0.8,
                    "best_validation_mse": 1.0 if step == 0 else 0.8,
                }
                for step in range(0, 301, 50)
            ],
        )
        evaluation = {
            "complete": True,
            "identity": {
                **expected,
                "checkpoint": str((child / "best.pt").relative_to(root)),
                "checkpoint_sha256": complete["best_sha256"],
                "selected_step": 50,
            },
            "rows": [
                {
                    "source_seed": 142,
                    "trajectory_id": i,
                    "frame": None,
                    "draw": draw,
                    "metrics": {m: 1.0 if i == "a" else 3.0 for m in METRICS},
                }
                for i in ["a", "b"]
                for draw in range(2)
            ],
        }
        path = directory / "validation" / (candidate["id"] + ".json")
        write(path, evaluation)
        write(path.with_suffix(".sha256.json"), {"sha256": digest(path)})
    lock = {
        "source_root": str(root),
        "profile": profile,
        "plan": plan,
        "source_sha256": source_hash,
        "expected_evaluation": expected,
        "post_source_code_hash": code_hash,
        "post_settings": post_settings,
    }
    return directory, lock


def test_complete_search_authenticates_and_averages_draws_within_ic(tmp_path):
    from cases.canonical_matched.collection import collect_validation

    _directory, lock = fixture(tmp_path)
    result = collect_validation(lock)
    assert result["candidate_count"] == 7 and result["row_count"] == 28
    assert all(v["normalized_mse"] == 2.0 for v in result["means"].values())
    assert result["source_sha256"] == lock["source_sha256"]
    assert result["inputs"] and result["confirmation_claim"] is False


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_row",
        "duplicate_row",
        "wrong_draw",
        "wrong_seed",
        "wrong_split",
        "missing_metric",
        "nonfinite",
        "wrong_composite",
    ],
)
def test_collection_rejects_corrupt_cohorts_even_with_updated_checksums(tmp_path, corruption):
    from cases.canonical_matched.collection import collect_validation

    directory, lock = fixture(tmp_path)
    path = directory / "validation" / (lock["plan"]["candidates"][0]["id"] + ".json")
    record = json.loads(path.read_text())
    if corruption == "missing_row":
        record["rows"].pop()
    elif corruption == "duplicate_row":
        record["rows"].append(record["rows"][0])
    elif corruption == "wrong_draw":
        record["rows"][0]["draw"] = 9
    elif corruption == "wrong_seed":
        record["rows"][0]["source_seed"] = 999
    elif corruption == "wrong_split":
        record["identity"]["split"] = "test"
    elif corruption == "missing_metric":
        record["rows"][0]["metrics"].pop("curvature_error")
    elif corruption == "nonfinite":
        record["rows"][0]["metrics"]["normalized_mse"] = float("nan")
    else:
        record["rows"][0]["metrics"]["derivative_composite_error"] = 17.0
    write(path, record)
    write(path.with_suffix(".sha256.json"), {"sha256": digest(path)})
    with pytest.raises(ValueError):
        collect_validation(lock)


@pytest.mark.parametrize(
    "corruption",
    ["budget", "selected_step", "noop", "terms", "seconds", "history", "best_score", "checkpoint"],
)
def test_collection_reconciles_selected_checkpoint_with_spent_budget_and_history(
    tmp_path, corruption
):
    from cases.canonical_matched.collection import collect_validation

    directory, lock = fixture(tmp_path)
    child = directory / "lr2e-05/Data"
    path = child / "complete.json"
    record = json.loads(path.read_text())
    if corruption == "budget":
        record["steps"] = 299
    elif corruption == "selected_step":
        record["selected_step"] = 300
    elif corruption == "noop":
        record["noop"] = True
    elif corruption == "terms":
        record["terms"] = ["PDE"]
    elif corruption == "seconds":
        record["seconds"] = -1.0
    elif corruption == "history":
        history = json.loads((child / "history.json").read_text())
        history.pop(1)
        write(child / "history.json", history)
    elif corruption == "best_score":
        record["best_validation_mse"] = 0.9
    else:
        (child / "best.pt").write_bytes(b"changed checkpoint")
    write(path, record)
    with pytest.raises(ValueError):
        collect_validation(lock)


def test_incomplete_last_candidate_stops_before_any_evaluation_is_opened(tmp_path):
    from cases.canonical_matched.collection import collect_validation

    directory, lock = fixture(tmp_path)
    for path in (directory / "validation").glob("*.json"):
        path.unlink()
    last = directory / "lr2e-05/PDE_w1/complete.json"
    value = json.loads(last.read_text())
    value["complete"] = False
    write(last, value)
    with pytest.raises(ValueError, match="completed candidate budget"):
        collect_validation(lock)


def test_valid_step_zero_selection_keeps_the_full_spent_budget(tmp_path):
    from cases.canonical_matched.collection import collect_validation

    directory, lock = fixture(tmp_path)
    child = directory / "lr2e-05/Data"
    complete = json.loads((child / "complete.json").read_text())
    complete.update(selected_step=0, noop=True, best_validation_mse=1.0)
    write(child / "complete.json", complete)
    write(
        child / "history.json",
        [
            {"step": step, "validation_mse": 1.0, "best_validation_mse": 1.0}
            for step in range(0, 301, 50)
        ],
    )
    path = directory / "validation/Data_lr2e-05_w0.json"
    value = json.loads(path.read_text())
    value["identity"]["selected_step"] = 0
    write(path, value)
    write(path.with_suffix(".sha256.json"), {"sha256": digest(path)})
    result = collect_validation(lock)
    assert result["completions"]["Data_lr2e-05_w0"]["noop"] is True
    assert result["completions"]["Data_lr2e-05_w0"]["steps"] == 300
