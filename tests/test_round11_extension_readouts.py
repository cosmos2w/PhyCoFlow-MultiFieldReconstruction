"""The authorized late ages preserve cached score arithmetic and old envelopes."""

import pytest
import test_round11_extension_qualification as qualification
from test_round11_extension_qualification import completed, write

from scripts.analysis import car_round11_closeout_readout as closeout
from scripts.analysis import car_round11_learning_readout as learning
from scripts.analysis import report_car_round11 as report
from scripts.posttraining import car_round11_extension as extension

# Re-export the fixture consumed through pytest's parameter injection.
authorized = qualification.authorized


def test_extension_adds_direct_contrasts_without_changing_earlier_comparisons():
    items = {name: {"kind": "historical", "endpoint": {"epoch": age, "arm": "historical"}}
             for name, age in zip(learning.HISTORICAL, (300, 500, 300, 500, 1000))}
    for arm in learning.ALLOWANCES:
        for age in ((100, 300, 500, 1000) if arm == extension.ARM else (100, 300)):
            items[f"{arm}_{age}"] = {"kind": "round11", "endpoint": {"arm": arm, "epoch": age}}
    earlier = set(learning.comparison_pairs(items))
    for age in extension.AGES:
        items[f"{extension.ARM}_{age}"] = {"kind": "round11", "endpoint": {"arm": extension.ARM, "epoch": age}}
    pairs = set(learning.comparison_pairs(items))
    added = {(f"{extension.ARM}_{age}", f"{extension.ARM}_{reference}")
             for age in extension.AGES for reference in (300, 500, 1000)}
    added.add((f"{extension.ARM}_1500", f"{extension.ARM}_1250"))
    added.update((f"{extension.ARM}_{age}", historical)
                 for age in extension.AGES for historical in ("R9_StaticBase300", "R9_StaticBase500"))
    assert pairs == earlier | added


@pytest.mark.parametrize("epoch", extension.AGES)
def test_late_cached_endpoint_requires_literal_state_and_explicit_authorization(authorized, epoch):
    training = completed(authorized, epoch)
    args = {"epoch": epoch, "training": training, "checkpoint": training["checkpoint"],
                "prepared": authorized["contract"]["extension_matrix"]}
    with pytest.raises(ValueError, match="explicit extension authorization"):
        learning.extension_endpoint(authorized["campaign"], None, **args)
    for authorization in (authorized["authorization"], authorized["contract"]["authorization"]):
        assert learning.extension_endpoint(authorized["campaign"], authorization, **args) == authorized["contract"]["authorization"]
    with pytest.raises(ValueError, match="checkpoint or prepared matrix"):
        learning.extension_endpoint(authorized["campaign"], authorized["authorization"],
            **{**args, "checkpoint": authorized["source"]["checkpoint"]})
    with pytest.raises(ValueError, match="checkpoint or prepared matrix"):
        learning.extension_endpoint(authorized["campaign"], authorized["authorization"],
            **{**args, "prepared": authorized["contract"]["original_matrix"]})
    with pytest.raises(ValueError, match="exact completed same-run milestone"):
        learning.extension_endpoint(authorized["campaign"], authorized["authorization"],
            **{**args, "training": dict(training, global_step=epoch * 12 - 1)})


def test_extended_transfer_uses_same_legacy_scores_and_binds_validation(authorized, monkeypatch):
    campaign, contract = authorized["campaign"], authorized["contract"]
    training = completed(authorized, 1500)
    training_path = write(campaign / "operations/completed1500.json", training)
    attempt = campaign / "assessment/terminal1500"
    attempt.mkdir(parents=True)
    copied = attempt / "endpoint.pt"
    copied.write_bytes(extension.checked(training["checkpoint"]).read_bytes())
    plan = {"campaign_round": 11, "label": extension.ARM, "epoch": 1500,
        "training_result": extension.reference(training_path), "checkpoint": extension.reference(copied),
        "extension_authorization": contract["authorization"]}
    plan_path = write(attempt / "plan.json", plan)
    result_path = write(attempt / "transfer_result.json", {"plan": extension.reference(plan_path)})
    field_path = write(attempt / "field.json", {"saved": "same field rows"})
    wrapper = {"schema": "car_round11_transfer_result_v1", "status": "completed", "test_locked": True,
        "label": extension.ARM, "epoch": 1500, "legacy_engine_result": extension.reference(result_path),
        "field": extension.reference(field_path)}
    wrapper_path = write(attempt / "round11_transfer.json", wrapper)
    endpoint_receipt = write(campaign / "assessment/validation1500/round11_assessment.json", {})
    summary = {"kind": "round11", "arm": extension.ARM, "epoch": 1500, "checkpoint": extension.reference(copied),
                   "receipt": extension.reference(endpoint_receipt)}
    validation_path = write(campaign / "assessment/analysis/readout.json", {
        "schema": "car_round11_learning_readout_v1", "status": "completed", "test_locked": True,
        "mode": "round11_development_review", "inputs": {"extension_authorization": contract["authorization"]},
        "endpoints": [summary]})
    source_cache = write(campaign / "cache/inherited/manifest.json", {})
    source_state = write(source_cache.parent / "state_ars_train800_v1.json", {})
    pins = {"source_cache": extension.reference(source_cache), "source_state": extension.reference(source_state)}
    calls = []
    def endpoint(path, *, extension_authorization):
        assert path == endpoint_receipt and extension_authorization == contract["authorization"]
        return {"same_validation": True}
    monkeypatch.setattr(learning, "load_endpoint", endpoint)
    monkeypatch.setattr(closeout, "child_position", lambda *args: calls.append(args))
    monkeypatch.setattr(closeout.legacy, "transfer_readout", lambda *args, **kwargs: {
        "endpoints": [{"metrics": {"families": {"PH Shape": "unchanged legacy result"}}}]})
    monkeypatch.setattr(closeout.legacy, "load_transfer", lambda *args, **kwargs: {})
    monkeypatch.setattr(closeout, "member_decisions", lambda *args, **kwargs: ([{"same_field_rows": True}], {"1.03": False, "1.05": True}))
    args = {"arm": extension.ARM, "epoch": 1500, "cache_pins": pins}
    with pytest.raises(ValueError, match="completed R11 terminal transfer"):
        closeout.transfer_readout(campaign, validation_path, wrapper_path, **args)
    out = closeout.transfer_readout(campaign, validation_path, wrapper_path,
        **args, extension_authorization=contract["authorization"])
    assert out["terminal"]["checkpoint"] == plan["checkpoint"]
    assert out["extension_authorization"] == contract["authorization"]
    assert out["endpoints"][0]["metrics"]["families"]["PH Shape"] == "unchanged legacy result"
    assert out["endpoints"][0]["member_point_decisions"] == {"1.03": False, "1.05": True}
    assert calls == [(attempt, pins["source_cache"])]
    changed = closeout.load(validation_path)
    changed["inputs"].pop("extension_authorization")
    write(validation_path, changed)
    with pytest.raises(ValueError, match="same extension authorization"):
        closeout.transfer_readout(campaign, validation_path, wrapper_path,
            **args, extension_authorization=contract["authorization"])
    assert len(calls) == 1  # Refusal precedes any child companion calculation.


def test_extended_cost_tail_requires_same_authorization_and_terminal(authorized):
    campaign, contract = authorized["campaign"], authorized["contract"]
    training = completed(authorized, 1500)
    terminal = {"arm": extension.ARM, "epoch": 1500, "checkpoint": training["checkpoint"]}
    ledger = write(campaign / "operations/closed_ledger.json", {"schema": "car_gpu_ledger_v1", "closed": [], "active": {}})
    tail = {"schema": "car_round11_final_cpu_tail_v1", "status": "completed", "test_locked": True,
        "cpu_inside_gpu_lease": False, "terminal": terminal, "cpu_queue_tail_seconds": 12.5}
    path = write(campaign / "operations/final_tail1500.json", tail)
    with pytest.raises(ValueError, match="extension authorization"):
        closeout.closed_costs(campaign, ledger, final_cpu_tail=path, terminal=terminal)
    with pytest.raises(ValueError, match="same literal terminal checkpoint"):
        closeout.closed_costs(campaign, ledger, final_cpu_tail=path, terminal=terminal,
            extension_authorization=contract["authorization"])
    tail["extension_authorization"] = contract["authorization"]
    write(path, tail)
    cost = closeout.closed_costs(campaign, ledger, final_cpu_tail=path, terminal=terminal,
        extension_authorization=authorized["authorization"])
    assert cost["cpu_queue_tail_seconds"] == 12.5
    assert cost["extension_authorization"] == contract["authorization"]
    assert cost["occupied_gpu_seconds"] == 0. and cost["active_lease_count"] == 0
    with pytest.raises(ValueError, match="selected03 extension authorization"):
        closeout.closed_costs(campaign, ledger, terminal={**terminal, "epoch": 1250},
            extension_authorization=authorized["authorization"])
    tail["terminal"] = {**terminal, "checkpoint": authorized["source"]["checkpoint"]}
    write(path, tail)
    with pytest.raises(ValueError, match="same literal terminal checkpoint"):
        closeout.closed_costs(campaign, ledger, final_cpu_tail=path, terminal=terminal,
            extension_authorization=authorized["authorization"])


def _report_fixture(fixture):
    contract, campaign = fixture["contract"], fixture["campaign"]
    endpoints = {}
    for age in (300, 500, 1000, 1250, 1500):
        training = completed(fixture, age)
        training_path = write(campaign / f"operations/assessed{age}.json", training)
        endpoints[extension.ARM, age] = {"arm": extension.ARM, "epoch": age,
            "training_result": extension.reference(training_path), "checkpoint": training["checkpoint"],
            "extension_authorization": contract["authorization"]}
    data = {"inputs": {"extension_authorization": contract["authorization"]}}
    inputs = {"campaign": str(campaign), "extension_authorization": contract["authorization"],
        "decisions": {"terminal": {"arm": extension.ARM, "epoch": 1500},
                       "preferred": {"arm": extension.ARM, "epoch": 300}}}
    return data, inputs, endpoints


def test_report_extension_keeps_all_five_literal_nomination_ages_and_hard_terminal(authorized):
    data, inputs, endpoints = _report_fixture(authorized)
    for age in (300, 500, 1000, 1250, 1500):
        inputs["decisions"]["preferred"]["epoch"] = age
        assert report.report_horizon(data, inputs, endpoints)["authorization"] == authorized["contract"]["authorization"]
    inputs["decisions"]["terminal"]["epoch"] = 1250
    with pytest.raises(ValueError, match="terminal epoch1500"):
        report.report_horizon(data, inputs, endpoints)
    inputs["decisions"]["terminal"]["epoch"] = 1500
    endpoints.pop((extension.ARM, 1250))
    with pytest.raises(ValueError, match="both matched1250/1500"):
        report.report_horizon(data, inputs, endpoints)


def test_report_keeps_historical_horizon_without_explicit_extension_input(authorized):
    data, inputs, endpoints = _report_fixture(authorized)
    inputs.pop("extension_authorization")
    with pytest.raises(ValueError, match="explicit report authorization"):
        report.report_horizon(data, inputs, endpoints)
    data["inputs"].clear()
    with pytest.raises(ValueError, match="terminal age through1000"):
        report.report_horizon(data, inputs, endpoints)
    inputs["decisions"]["terminal"]["epoch"] = 1000
    assert report.report_horizon(data, inputs, endpoints) is None
    inputs["decisions"]["preferred"]["epoch"] = 1250
    with pytest.raises(ValueError, match="checkpoint through1000"):
        report.report_horizon(data, inputs, endpoints)
