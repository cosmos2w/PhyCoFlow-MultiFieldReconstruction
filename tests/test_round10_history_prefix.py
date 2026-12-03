"""Completed endpoint prefixes stay byte-exact and stable while sources append."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.analysis.car_round8_cached_summary import ref
from scripts.analysis.car_round10_history_prefix import (
    capture_history_prefix,
    round10_training_history,
)
from scripts.analysis.car_round10_learning_readout import online_action_exposure


def encoded(rows):
    # Deliberately noncanonical formatting: the captured lines must remain exact.
    return b"".join((json.dumps(row, separators=(", ", ": ")) + "\n").encode() for row in rows)


def fixture_run(tmp_path):
    run = tmp_path / "source_run"
    (run / "logs").mkdir(parents=True)
    (run / "metrics").mkdir()
    fields = ["CH4", "T"]
    config = {"dataset": {"field_names": fields}, "optimization": {"multitask": {
        "fidelity_budget": {"denominator_floor": 1e-8},
        "external_policy": {"lagrangian": {"epoch_calibrated_pi": {"steps_per_epoch": 2}}}}}}
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    history, timing, pi, scores, scalable, coupling = [], [], [], [], [], []
    reference = {"CH4": 1.0, "T": 2.0}
    bound = {"CH4": 1.1, "T": 2.2}
    for step in range(1, 5):
        drift = {"CH4": 0.01 * step, "T": -0.01 * step}
        final = {name: drift[name] - 0.1 for name in fields}
        pi.append({"step": step, "epoch": (step + 1) // 2,
                   "field_violation": final, "field_measured_risk_drift": drift,
                   "fidelity_control_epoch": (step - 1) / 2,
                   "multipliers_after": [0.0, 0.0], "z_after": [0.0, 0.0]})
        scores.append({"step": step, "values": {"shape.score": step / 10}})
        scalable.append({"step": step, "update_accepted": True})
        coupling.append({"step": step, "accepted": True, "sample_ids": [f"sample-{step}"]})
        if step % 2 == 0:
            epoch = step // 2
            history.append({"step": step, "epoch": epoch, "batches": 2, "epoch_complete": True,
                            "field_reference_risk": reference, "field_upper_bound": bound})
            timing.append({"epoch": epoch, "step": step, "complete_epoch_duration": True,
                           "accepted_updates": 2, "wall_seconds": 1.0})
    history_columns = [{"name": name, "type": "object", "units": "unit", "meaning": "test"}
                       for name in history[0]]
    score_columns = [{"name": "shape.score", "dtype": "float64", "units": "unit", "meaning": "test"}]
    (run / "logs/recording_definitions.json").write_text(json.dumps({"columns": history_columns,
        "accumulation_order": ["step"], "loss_component_accumulation_order": ["shape.score"]}))
    (run / "logs/score_component_recording_definitions.json").write_text(json.dumps({
        "columns": score_columns, "accumulation_order": ["shape.score"], "start_step": 0, "steps_per_epoch": 2}))
    relative = {"logs/history.jsonl": history, "logs/epoch_timing.jsonl": timing,
                "logs/epoch_calibrated_pi_updates.jsonl": pi, "logs/score_components.jsonl": scores,
                "logs/scalable_updates.jsonl": scalable, "metrics/training_coupling.jsonl": coupling}
    for path, rows in relative.items():
        # The live source may already have a later partial line; it must not be parsed.
        (run / path).write_bytes(encoded(rows) + b'{"unfinished":')
    checkpoint = tmp_path / "endpoint.pt"
    checkpoint.write_bytes(b"completed checkpoint")
    arm = "SecondSeed_Progressive100_BaseShape"
    training = {"schema": "car_round10_training_result_v1", "arm": arm, "target_reached": True,
        "test_locked": True, "target_epoch": 2, "reporting_epoch": 2, "global_step": 4,
        "run_dir": str(run), "checkpoint": ref(checkpoint), "saved_config": ref(run / "resolved_config.yaml"),
        "execution_environment": {"runtime_device": "cuda:1"}}
    training_path = tmp_path / "training.json"
    training_path.write_text(json.dumps(training))
    wrapper = tmp_path / "assessment.json"
    wrapper.write_text(json.dumps({"arm": arm, "epoch": 2, "status": "completed"}))
    endpoint = {"arm": arm, "epoch": 2, "training": training, "wrapper": ref(wrapper),
                "plan": {"round10_training_result": ref(training_path), "checkpoint": ref(checkpoint)}}
    return run, relative, endpoint


def test_exact_prefix_stops_before_partial_tail_and_reuses_closed_files(tmp_path):
    source, rows, endpoint = fixture_run(tmp_path)
    root = tmp_path / "captured"
    # A completed training result can be captured before an assessment exists;
    # the eventual assessed endpoint reuses that same accepted prefix.
    script = Path(__file__).resolve().parents[1] / "scripts/analysis/car_round10_history_prefix.py"
    process = subprocess.run([sys.executable, str(script), "--capture-history",
                              endpoint["plan"]["round10_training_result"]["path"],
                              "--history-prefix-dir", str(root)], check=True, capture_output=True, text=True)
    receipt = json.loads(process.stdout)["history_prefix"]
    prefix = Path(receipt["path"]).parent
    assert ref(prefix / "capture_receipt.json") == receipt
    manifest = json.loads((prefix / "capture_receipt.json").read_text())
    assert manifest["identity"]["original_run"] == str(source.resolve())
    assert manifest["capture_assessment"] is None
    for relative, expected in rows.items():
        assert (prefix / relative).read_bytes() == encoded(expected)
        assert manifest["files"][relative]["lines"] == len(expected)
    first = round10_training_history(endpoint, root)
    # Mutating the synthetic source after capture must not change or reopen it.
    (source / "resolved_config.yaml").write_text("changed after capture")
    for relative in rows:
        with (source / relative).open("ab") as stream:
            stream.write(b"new source bytes")
    second = round10_training_history(endpoint, root)
    assert first["run"] == second["run"] == str(prefix)
    assert first["original_run"] == str(source.resolve())
    assert first["recorded_runtime_device"] == "cuda:1"
    for key in ("history", "pi_journal", "coupling", "component_journal", "history_prefix"):
        assert first[key] == second[key]
    assert first["raw_epochs"] == second["raw_epochs"]
    assert online_action_exposure(second)["complete_0_to_endpoint"]["actions"] == 4


def test_missing_target_row_fails_and_partial_output_is_not_overwritten(tmp_path):
    source, rows, endpoint = fixture_run(tmp_path)
    (source / "logs/epoch_calibrated_pi_updates.jsonl").write_bytes(encoded(rows["logs/epoch_calibrated_pi_updates.jsonl"][:-1]))
    root = tmp_path / "captured"
    with pytest.raises(ValueError, match="incomplete .*step 4"):
        capture_history_prefix(endpoint, root)
    prefix = root / "SecondSeed_Progressive100_BaseShape_Epoch002"
    assert prefix.is_dir() and not (prefix / "capture_receipt.json").exists()
    with pytest.raises(ValueError, match="existing prefix is incomplete"):
        capture_history_prefix(endpoint, root)


def test_existing_prefix_rejects_new_endpoint_and_changed_copy(tmp_path):
    _, _, endpoint = fixture_run(tmp_path)
    root = tmp_path / "captured"
    prefix, _ = capture_history_prefix(endpoint, root)
    original_manifest = (prefix / "capture_receipt.json").read_bytes()
    other_training = tmp_path / "different_training.json"
    other_training.write_text(json.dumps(endpoint["training"]))
    other = dict(endpoint, plan=dict(endpoint["plan"], round10_training_result=ref(other_training)))
    with pytest.raises(ValueError, match="different identity"):
        capture_history_prefix(other, root)
    assert (prefix / "capture_receipt.json").read_bytes() == original_manifest
    with (prefix / "logs/history.jsonl").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="prefix file changed"):
        capture_history_prefix(endpoint, root)
