import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import car_round10_learning_readout as readout


def test_fixed_startup_area_uses_saved_ages_without_legacy_numpy_api(tmp_path, monkeypatch):
    if hasattr(np, "trapezoid"):
        monkeypatch.delattr(np, "trapz", raising=False)
    monkeypatch.setattr(readout.engine, "REPLICATES", 8)
    fields = ["first", "second"]
    binding = {"sample_ids": [f"condition_{i}" for i in range(800)], "field_order": fields}

    def risks(ratios):
        member = np.broadcast_to(ratios, (800, 2))
        return {"member_mse_model_units": member.tolist(),
                "mean_output_mse_model_units": (member - .1).tolist(),
                "unbiased_member_variance_model_units": np.full_like(member, .2).tolist()}

    paths = []
    for age, ratios in ((50, [1.2, .9]), (100, [1.4, 1.1])):
        path = tmp_path / f"startup_{age}.json"
        path.write_text(json.dumps({"schema": "car_round10_train800_field_probe_v1",
            "status": "completed", "test_locked": True, "members": 2,
            "binding": binding, "reporting_epoch": age,
            "SOURCE": risks([1., 1.]), "child": risks(ratios)}))
        paths.append(("Qualified_Startup", path))

    result = readout.fixed_startup(paths, fields)

    assert result["coarse_positive_drift_ratio_epoch_area"]["Qualified_Startup"] == pytest.approx(
        [20., 2.5]
    )


def sample_endpoint(count=3):
    ids = [f"train:{i}" for i in range(count)]
    scores, fields = {side: [] for side in ("SOURCE", "candidate")}, {side: [] for side in ("SOURCE", "candidate")}
    decomposition, position = [], []
    states = {side: [] for side in scores}
    for i, sid in enumerate(ids):
        models, shapes = {}, {}
        for side, shift in (("SOURCE", 0.), ("candidate", .2)):
            score = {"state": .75 + shift}
            for kind in ("self", "mutual"):
                for category in ("finite", "essential"):
                    score[f"shape.{kind}.{category}.attraction"] = .4 + shift
                    score[f"shape.{kind}.{category}.separation"] = .1
            score["shape"] = 4*(.3+shift)
            scores[side].append(score)
            mean, var = 1. + shift + i*.1, .4
            fields[side].append({"member_mse": [mean+.75*var], "ensemble_mean_mse": [mean],
                                 "signed_mean_risk": [mean-.25*var], "unbiased_member_variance": [var]})
            states[side].append([1.+shift, .25, .75+shift])
            block = {"attraction": 2.+shift, "separation": .5, "score": 1.5+shift}
            models[side] = {"blocks": {key: dict(block) for key in readout.BLOCKS},
                            "definitions": {"Complete_Expanded_Prefit": 4.25*(1.5+shift)}}
            ph = np.array([.8+2*shift, .2, .6+2*shift])
            location = np.array([.6+shift, .2, .4+shift])
            native = np.array([1.+shift, .3, .7+shift])
            shapes[side] = {kind: {"ph_ARS": ph.tolist(), "location_ARS": location.tolist(),
                "location_unit_matched_ARS": (location/2).tolist(), "combined_ARS": (.5*(ph+location/2)).tolist(),
                "native_location_ARS": native.tolist(), "native_location_unit_matched_ARS": (native/2).tolist()}
                for kind in ("self", "mutual")}
        decomposition.append({"sample_id": sid, "member_seeds": [1, 2, 3, 4], "models": models})
        position.append({"sample_id": sid, "models": shapes})
    field_summary = [{"field": "T", "unit": "K", "member_ratio": 1.2, "source": {}, "candidate": {}}]
    for side, name in (("SOURCE", "source"), ("candidate", "candidate")):
        for key in readout.engine.RISK_KEYS:
            field_summary[0][name][key] = np.mean([row[key][0] for row in fields[side]])
    endpoint = {"panel": {"sample_ids": ids}, "assessment": {"field_order": ["T"],
        "per_condition_scores": scores, "per_condition_fields": fields},
        "decomposition": {"prefit_coefficients": {"scale."+key: 1. for key in readout.BLOCKS}, "records": decomposition},
        "position": {"location_unit": 2., "records": position}, "member": {"fields": field_summary},
        "scale": {"source_unit": 2., "definitions": {"Complete_Expanded_Prefit": {"mean": 4.25*.2/2.}}}}
    return endpoint, states


def test_transfer_metrics_use_all_conditions_and_reconstruct_fair_scores():
    endpoint, state = sample_endpoint()
    indices = np.array([[0, 1, 2], [0, 0, 2], [2, 2, 2]])
    metrics = readout.transfer_metrics(endpoint, indices, state)
    assert metrics["families"]["State"]["candidate_minus_source"]["mean"] == pytest.approx([.2, 0., .2])
    assert metrics["families"]["Complete expanded Scale"]["candidate_minus_source"]["mean"] == pytest.approx([.85, 0., .85])
    assert metrics["families"]["Location"]["candidate_mean"] == pytest.approx([1.6, .4, 1.2])
    assert metrics["families"]["Location / TRAIN unit"]["candidate_mean"] == pytest.approx([.8, .2, .6])
    assert metrics["risk_decomposition"]["member_mse"]["candidate_minus_source"]["mean"] == pytest.approx([.2])
    endpoint["position"]["records"][1]["models"]["candidate"]["self"]["combined_ARS"][2] += .1
    with pytest.raises(ValueError, match="invalid|reconstruction"):
        readout.transfer_metrics(endpoint, indices, state)


def test_state_companions_reuse_source_and_reject_changed_sealed_score(tmp_path, monkeypatch):
    endpoint, state = sample_endpoint(2)
    cache = tmp_path / "cache"; cache.mkdir()
    manifest = cache / "manifest.json"; manifest.write_text("{}")
    attempt = tmp_path / "attempt"; attempt.mkdir()
    identity = {"path": "fixture", "sha256": "abc"}
    endpoint.update(cache_path=manifest, cache={}, attempt=attempt,
        spec={name: identity for name in ("core", "core_config", "core_manifest", "source_checkpoint", "assessment_contract")},
        plan={"source_selected": identity, "source_baseline": identity},
        source={}, source_selected_path=Path("source"), source_selected={},
        result={"assessment": identity}, position_ref=identity,
        banks={"selected": {"path": Path("child"), "ref": identity, "receipt": {}}})
    class Dataset:
        def close(self):
            pass
    calls = []
    monkeypatch.setattr(readout, "build_state_scale", lambda *args: (Dataset(), {"global_distribution": None}, {"state_bank": None}))
    monkeypatch.setattr(readout, "cached_row", lambda *args: {"matched_identity": {"selected": "same"}})
    monkeypatch.setattr(readout, "row_identity", lambda row: "same")
    monkeypatch.setattr(readout, "read_row", lambda path, receipt, index: {
        "sample_id": endpoint["panel"]["sample_ids"][index], "member_seeds": [1, 2, 3, 4],
        "members_model": str(path), "truth_model": None, "native_masses": None})
    def state_triplet(family, bank, members, truth, masses):
        calls.append(members)
        return state["SOURCE" if members == "source" else "candidate"][0]
    monkeypatch.setattr(readout, "state_triplet", state_triplet)
    first, refs = readout.state_companions(endpoint)
    assert len(calls) == 4 and first["SOURCE"].shape == (2, 3)
    assert Path(refs["source"]["path"]).is_file()
    timing_paths = list((attempt / "state_readout_timings").glob("*.json"))
    assert len(timing_paths) == 1
    timing = json.loads(timing_paths[0].read_text())
    assert timing["status"] == "completed" and timing["requested"] == ["SOURCE", "candidate"]
    assert timing["wall_seconds"] >= 0 and timing["cpu_seconds"] >= 0
    second, again = readout.state_companions(endpoint)
    assert len(calls) == 4 and refs == again
    assert len(list((attempt / "state_readout_timings").glob("*.json"))) == 1
    assert np.array_equal(second["candidate"], first["candidate"])
    broken = copy.deepcopy(endpoint)
    broken["assessment"]["per_condition_scores"]["SOURCE"][0]["state"] += .1
    with pytest.raises(ValueError, match="sealed assessment"):
        readout.state_companions(broken)
    failed_attempt = tmp_path / "failed_attempt"; failed_attempt.mkdir()
    endpoint["attempt"] = failed_attempt
    def fail_read(*args):
        raise RuntimeError("failed fixture")
    monkeypatch.setattr(readout, "read_row", fail_read)
    with pytest.raises(RuntimeError, match="failed fixture"):
        readout.state_companions(endpoint)
    failed_timing = json.loads(next((failed_attempt / "state_readout_timings").glob("*.json")).read_text())
    assert failed_timing["status"] == "failed" and failed_timing["requested"] == ["candidate"]
    assert failed_timing["cpu_seconds"] >= 0 and failed_timing["wall_seconds"] >= 0


def test_validation_gap_uses_separate_paired_intervals():
    summary = lambda value: {"candidate_minus_source": {"mean": [value], "interval_95": [[value-.1], [value+.1]]}}
    make = lambda value: {"metrics": {"families": {"State": summary(value)},
        "risk_decomposition": {"member_mse": summary(value)}, "field": [{"member_ratio": 1+value}]}}
    train, valid = make(.3), make(.1)
    valid.update(arm="example", epoch=100)
    gap = readout.transfer_validation_gap(train, valid)
    assert gap["families"]["State"]["train_minus_validation"] == pytest.approx([.2])
    assert gap["member_mse_ratio"]["train_minus_validation"] == pytest.approx([.2])
    assert "no cross-panel paired interval" in gap["interpretation"]


def test_prepare_source_without_child_and_reuse(tmp_path, monkeypatch):
    import torch
    attempt = tmp_path / "assessment" / "attempt"; attempt.mkdir(parents=True)
    cache_parent = tmp_path / "cache"; cache_parent.mkdir()
    cache_dir = cache_parent / "source"
    ids = ["train:0", "train:1"]
    baseline_dir = tmp_path / "baseline"; baseline_dir.mkdir()
    for i, sid in enumerate(ids):
        torch.save({"sample_id": sid, "scores": {"state": .75}}, baseline_dir / f"{i:04d}.pt")
    identity = {"path": str(baseline_dir / "baseline.json"), "sha256": "unused"}
    baseline = {"schema": "car_round7_source_baseline_v1", "status": "completed", "test_locked": True,
                "members": 4, "sample_ids": ids, "source_native": identity, "source_selected": identity,
                "binding": {"same": True}, "files_sha256": [readout.digest(baseline_dir / f"{i:04d}.pt") for i in range(2)]}
    (baseline_dir / "baseline.json").write_text(json.dumps(baseline))
    plan = {"source_baseline": identity, "source_selected": identity}
    spec = {name: identity for name in ("source_native_receipt", "core", "core_config", "core_manifest",
                                        "source_checkpoint", "assessment_contract")}
    spec["campaign_root"] = str(tmp_path)
    panel, source = {"sample_ids": ids}, {}
    monkeypatch.setattr(readout.transfer_engine, "context", lambda attempt: (plan, spec, panel, source))
    monkeypatch.setattr(readout.transfer_engine.engine, "baseline_binding", lambda spec: {"same": True})
    monkeypatch.setattr(readout.transfer_engine.engine, "verify_bank", lambda *args: (baseline_dir / "baseline.json", {"checkpoint_sha256": "unused"}))
    monkeypatch.setattr(readout, "checked_ref", lambda item: Path(item["path"]))
    monkeypatch.setattr(readout, "load_frozen_observer", lambda *args: ({}, None, None, [], [], {}))
    monkeypatch.setattr(readout, "cache_binding", lambda *args: {})
    def create_cache(path, *args):
        path.mkdir()
        (path / "manifest.json").write_text("{}")
        return {}
    monkeypatch.setattr(readout, "build_source_cache", create_cache)
    monkeypatch.setattr(readout, "open_source_cache", lambda *args: {})
    monkeypatch.setattr(readout, "cached_row", lambda *args: {"matched_identity": {"selected": "same"}})
    monkeypatch.setattr(readout, "row_identity", lambda row: "same")
    monkeypatch.setattr(readout, "read_row", lambda path, receipt, i: {"member_seeds": [1, 2, 3, 4],
        "members_model": None, "truth_model": None, "native_masses": None})
    class Dataset:
        def close(self):
            pass
    calls = []
    monkeypatch.setattr(readout, "build_state_scale", lambda *args: (Dataset(), {"global_distribution": None}, {"state_bank": None}))
    def state_triplet(*args):
        calls.append(True)
        return [1., .25, .75]
    monkeypatch.setattr(readout, "state_triplet", state_triplet)
    first = readout.prepare_transfer_source(attempt, cache_dir)
    again = readout.prepare_transfer_source(attempt, cache_dir)
    assert first == again and len(calls) == 2
    assert Path(first["source_state"]["path"]).is_file()
    torch.save({"sample_id": ids[0], "scores": {"state": .76}}, baseline_dir / "0000.pt")
    with pytest.raises(ValueError, match="baseline row changed"):
        readout.prepare_transfer_source(attempt, cache_dir)


def test_source_binding_is_stable_across_identical_code_snapshots(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"; manifest.write_text("{}")
    identity = {"path": "frozen", "sha256": "hash"}
    endpoint = {"cache_path": manifest, "plan": {"source_selected": identity, "source_baseline": identity},
                "spec": {key: identity for key in ("core", "core_config", "core_manifest",
                                                     "source_checkpoint", "assessment_contract")}}
    bindings = []
    for name in ("snapshot_one", "snapshot_two"):
        root = tmp_path / name
        path = root / "scripts/analysis/car_round8_support_readout.py"
        path.parent.mkdir(parents=True)
        path.write_text("identical observer code\n")
        monkeypatch.setattr(readout, "CODE", root)
        bindings.append(readout._state_binding(endpoint))
    assert bindings[0] == bindings[1]
    assert "state_readout_code_sha256" in bindings[0]


def test_cross_panel_identity_rejects_different_support_or_observer(tmp_path):
    common = tmp_path / "position.json"
    common.write_text(json.dumps({"query_batches": [1, 2], "kind_weights": {"self": 1}, "location_unit": 2.}))
    identity = {"path": "frozen", "sha256": "hash"}
    spec = {key: identity for key in readout.TRANSFER_FROZEN}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": {"name": "same"}, "rollout": {"steps": 4},
                                  "observation_consistency": {"mode": "same"}}))
    spec["run_config"] = readout.ref(config)
    position = {"location_unit": 2., "kind_weights": {"self": 1}, "query_batches": [1, 2]}
    train = {"plan": {"epoch": 100, "checkpoint": identity, "position_fit": identity}, "spec": spec,
             "panel": {"query_indices": [2, 3]}, "assessment": {"field_order": ["T"],
             "field_units": ["K"], "physical_mask": "physical"}, "position": position,
             "decomposition": {"prefit_coefficients": {"scale.signed": 1}},
             "source": {"normalizer_sha256": "normalizer", "source_parameter_buffer_sha256": "weights"}}
    valid = {"epoch": 100, "plan": {"checkpoint": identity}, "spec": copy.deepcopy(spec),
             "panel": {"query_indices": [2, 3]}, "assessment": copy.deepcopy(train["assessment"]),
             "position": {**position, "fit": identity, "cached_source": readout.ref(common)},
             "decomposition": copy.deepcopy(train["decomposition"]),
             "source_bank": {"receipt": copy.deepcopy(train["source"])}}
    readout.check_transfer_validation(train, valid)
    valid["panel"]["query_indices"] = [2, 4]
    with pytest.raises(ValueError, match="support or frozen observer"):
        readout.check_transfer_validation(train, valid)
    valid["panel"]["query_indices"] = [2, 3]
    valid["spec"]["core"] = {"path": "other", "sha256": "other"}
    with pytest.raises(ValueError, match="support or frozen observer"):
        readout.check_transfer_validation(train, valid)
