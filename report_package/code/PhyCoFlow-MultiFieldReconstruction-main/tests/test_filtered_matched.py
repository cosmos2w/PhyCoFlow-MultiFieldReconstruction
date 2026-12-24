"""Brusselator matched search preserves the filter and equal strategy budgets."""

import pytest


def test_brusselator_plan_has_equal_budgets_and_native_v_selection():
    from cases.filtered_matched.plan import build_search, select_search_means

    plan = build_search(inactive_families=[])
    assert len(plan["candidates"]) == 49 and plan["optimizer_updates"] == 14700
    assert {c["arm"] for c in plan["candidates"]} == {
        "Data",
        "PDE",
        "A",
        "B",
        "C",
        "A+B",
        "A+C",
        "B+C",
        "A+B+C",
    }
    means = {c["id"]: {"normalized_mse": 1.0, "v_gradient_error": 2.0} for c in plan["candidates"]}
    means["B_lr2e-05_w0.1"]["v_gradient_error"] = 1.0
    means["C_lr2e-05_w1"] = {"normalized_mse": 1.06, "v_gradient_error": 0.1}
    chosen = select_search_means(plan, means)
    assert chosen["strategies"]["coherence"]["id"] == "B_lr2e-05_w0.1"
    assert chosen["full_combination"]["arm"] == "A+B+C"
    assert chosen["confirmation_claim"] is False
    assert len(build_search(inactive_families=["C"])["candidates"]) == 21
    with pytest.raises(ValueError):
        build_search(inactive_families=["A", "B", "C"])


def test_filtered_search_gates_training_and_preserves_source_through_full_child(tmp_path):
    import json

    import torch
    from test_canonical_filtered_source import aligned_source

    from cases.canonical_extension.post import CanonicalPost
    from cases.canonical_filtered.experiment import import_filtered_alignment
    from cases.filtered_matched.execution import MatchedSearch
    from cases.filtered_matched.plan import build_search

    torch.set_num_threads(2)
    raw = aligned_source(tmp_path)
    try:
        from cases.canonical_extension.training import CanonicalExperiment

        raw = CanonicalExperiment({**raw.cfg, "batch_size": 4}, raw.data, tmp_path / "batch4")
        raw.train_phase("Native")
        raw.train_phase("Base")
        CanonicalPost(
            raw,
            {"steps": 2, "lr": 1e-4, "validate_every": 1, "checkpoint_every": 1},
            profile="alignment_v1",
        ).train_child("Data", 0)
        source = import_filtered_alignment(raw, tmp_path / "filtered", grid=8)
        settings = {
            "steps": 300,
            "lr": 2e-5,
            "validate_every": 50,
            "checkpoint_every": 50,
            "calibration_batches": 2,
            "auxiliary": {"brusselator_grid": 8},
        }
        calibration = CanonicalPost(source, settings, profile="probe").calibration()
        inactive = [f for f in ("A", "B", "C") if f in calibration["inactive_families"]]
        search = MatchedSearch(source, settings, build_search(inactive_families=inactive))
        initial = (source.output / "Base/best.pt").read_bytes()
        with pytest.raises(RuntimeError, match="activity gate"):
            search.train_candidate("Data_lr2e-05_w0", max_updates=1)
        assert not list(search.output.rglob("resume.pt"))
        search.prepare()
        assert search.train_candidate("Data_lr2e-05_w0", max_updates=1) == {
            "complete": False,
            "step": 1,
        }
        with pytest.raises(ValueError, match="completed candidate"):
            search.evaluate_candidate("Data_lr2e-05_w0")
        complete = search.train_candidate("Data_lr2e-05_w0")
        assert complete["steps"] == 300
        evaluation = search.evaluate_candidate("Data_lr2e-05_w0")
        assert evaluation["identity"]["case"] == "brusselator"
        assert evaluation["identity"]["frames"] == [1]  # Three-snapshot tiny fixture.
        assert len(evaluation["rows"]) == 2
        assert "v_gradient_error" in evaluation["rows"][0]["metrics"]
        assert (source.output / "Base/best.pt").read_bytes() == initial
        state = torch.load(search.posts[2e-5].output / "Data/resume.pt", weights_only=False)
        assert all(float(v["step"]) == 300 for v in state["optimizer_state"]["state"].values())
        for arm in ("PDE", "A", "B", "C", "A+B", "A+C", "B+C", "A+B+C"):
            name = f"{arm}_lr2e-05_w1"
            assert search.train_candidate(name, max_updates=1) == {"complete": False, "step": 1}
        gate = search.output / "activity_gate.json"
        gate.write_text(json.dumps({}))
        with pytest.raises(ValueError, match="gate"):
            search.train_candidate("Data_lr2e-05_w0")
    finally:
        raw.data.close()


def test_full_native_report_matches_independent_replay_and_rejects_corruption():
    import copy

    from cases.filtered_matched.analysis import analyze
    from cases.filtered_matched.collection import METRICS
    from cases.filtered_matched.plan import build_search
    from cases.filtered_matched.verify import verify_records

    plan = build_search(inactive_families=[])
    expected = {
        "case": "brusselator",
        "source_seed": 142,
        "split": "validation",
        "trajectory_ids": [str(i) for i in range(70192, 70224)],
        "frames": [1, 120, 239],
        "draws": 2,
    }
    records = {}
    for ri, name in enumerate([c["id"] for c in plan["candidates"]] + ["Base"]):
        records[name] = {
            "complete": True,
            "identity": expected.copy(),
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
                for ii, ic in enumerate(expected["trajectory_ids"])
                for f in expected["frames"]
                for d in (0, 1)
            ],
        }
    report = analyze(plan, records, expected)
    result = verify_records(plan, expected, records, report)
    assert result["means"] == 850 and result["contrasts_and_intervals"] == 153
    corrupted = copy.deepcopy(report)
    corrupted["contrasts"]["Coherence strategy versus Data strategy"]["v_gradient_error"][
        "difference_ci95"
    ][0] += 0.1
    with pytest.raises(ValueError, match="interval"):
        verify_records(plan, expected, records, corrupted)
    del records[plan["candidates"][0]["id"]]["rows"][-1]
    with pytest.raises(ValueError, match="coverage"):
        analyze(plan, records, expected)
