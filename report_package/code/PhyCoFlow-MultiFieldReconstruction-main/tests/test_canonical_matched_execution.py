"""Real residual-source execution gates and complete-cohort collection."""

import pytest
import torch


def residual_fixture(tmp_path):
    from test_canonical_extension_post import source_experiment

    from cases.canonical_residual.training import ResidualExperiment

    torch.set_num_threads(2)
    original = source_experiment(tmp_path, temporal_ratio=2)
    cfg = {k: v for k, v in original.cfg.items() if k != "native_retention"}
    cfg["residual_native_retention"] = 0.1
    experiment = ResidualExperiment(cfg, original.data, tmp_path / "residual")
    experiment.train_phase("Native")
    experiment.train_phase("Base")
    settings = {
        "steps": 300,
        "lr": 2e-5,
        "validate_every": 50,
        "checkpoint_every": 50,
        "calibration_batches": 2,
        "auxiliary": {
            "ks_lag_steps": [1, 3],
            "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
            "ks_floor": 1e-12,
            "ks_support_fraction": 1e-8,
            "ks_spatial_grid": 32,
            "ks_topology_slices": 3,
        },
    }
    return experiment, settings


def test_no_candidate_can_optimize_before_the_complete_activity_gate(tmp_path):
    from cases.canonical_matched.execution import MatchedSearch
    from cases.canonical_matched.plan import build_search

    experiment, settings = residual_fixture(tmp_path)
    try:
        plan = build_search(inactive_families=["C"])
        search = MatchedSearch(experiment, settings, plan)
        with pytest.raises(RuntimeError, match="activity gate"):
            search.train_candidate(plan["candidates"][0]["id"], max_updates=1)
        assert not list(search.output.rglob("resume.pt"))
    finally:
        experiment.data.close()


def test_real_calibration_gate_allows_one_update_and_rejects_tampered_readiness(tmp_path):
    from cases.canonical_extension.post import CanonicalPost
    from cases.canonical_matched.execution import MatchedSearch
    from cases.canonical_matched.plan import FAMILIES, build_search

    experiment, settings = residual_fixture(tmp_path)
    try:
        reference = CanonicalPost(
            experiment, settings, profile="reference_calibration"
        ).calibration()
        inactive = [name for name in FAMILIES if name in reference["inactive_families"]]
        plan = build_search(inactive_families=inactive)
        search = MatchedSearch(experiment, settings, plan)
        source = (experiment.output / "Base/best.pt").read_bytes()
        gate = search.prepare()
        assert gate["complete"] and gate["inactive_families"] == inactive
        assert len(gate["calibrations"]) == len(search.posts)
        path = search.output / "activity_gate.json"
        original = path.read_bytes()
        path.write_text("{}")
        with pytest.raises(ValueError, match="gate"):
            search.train_candidate(plan["candidates"][0]["id"], max_updates=1)
        assert not list(search.output.rglob("resume.pt"))
        path.write_bytes(original)
        first = search.train_candidate(plan["candidates"][0]["id"], max_updates=1)
        assert first == {"complete": False, "step": 1}
        with pytest.raises(ValueError, match="completed candidate"):
            search.evaluate_candidate(plan["candidates"][0]["id"])
        assert (experiment.output / "Base/best.pt").read_bytes() == source
    finally:
        experiment.data.close()
