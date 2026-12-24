"""The family search has an explicit strategy-level budget and immutable manifest."""

from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def test_family_grid_has_equal_strategy_budgets_unique_paths_and_all_combinations(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_family_run")
    grid = module.candidate_grid("full_complex_p0_b0")
    assert len(grid) == 64
    assert len({row["checkpoint"] for row in grid.values()}) == 64
    for regime in ("coherence", "assisted", "static"):
        rows = [row for row in grid.values() if row["regime"] == regime and row["arm"] != "Data"]
        assert len(rows) == 21
        if regime == "coherence":
            assert {row["arm"] for row in rows} == {"A", "B", "C", "AB", "AC", "BC", "ABC"}
            assert {row["weight"] for row in rows} == {0.01, 0.1, 1}
        else:
            assert {row["balance_mode"] for row in rows} == {
                "raw",
                "balanced_equal",
                "balanced_primary10",
            }
            assert {row["weight"] for row in rows} == {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}
    assert grid["Data"]["weight"] == 0
    with pytest.raises(ValueError, match="definition"):
        module.candidate_grid("choose_B_automatically_from_test")


def test_family_runner_resumes_requested_trial_and_refuses_changed_B_manifest(
    tmp_path, monkeypatch
):
    import json

    from test_kolmogorov_family_posttrain import tiny_experiment

    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    module = load_case_module("scale_family_run")
    candidate = "static_balanced_equal/PDE_w0.1"
    first = module.run_suite(
        exp.output, "full_complex_p0_b0", candidates=[candidate], max_updates=1, cpu_storage=True
    )
    assert first[candidate]["complete"] is False
    second = module.run_suite(
        exp.output,
        "full_complex_p0_b0",
        candidates=[candidate],
        cpu_storage=True,
        evaluate_validation=True,
    )
    assert second[candidate]["steps"] == 2
    assert (exp.output / "post_family_v1/static_balanced_equal/PDE_w0.1/last.pt").exists()
    protocol = json.loads(
        (exp.output / "post_family_v1/static_balanced_equal/protocol.json").read_text()
    )
    assert protocol["settings"]["pde_component_weights"]["pressure_poisson"] != 1
    manifest = json.loads((exp.output / "post_family_v1/matrix.json").read_text())
    assert len(manifest["candidates"]) == 64
    assert manifest["b_definition"] == "full_complex_p0_b0"
    evaluation = json.loads((exp.output / "post_family_v1/validation_requested.json").read_text())
    assert evaluation["full_matrix_training_complete"] is False
    assert {Path(x).name for x in evaluation["checkpoints"]} == {"best.pt", "last.pt"}
    with pytest.raises(ValueError, match="manifest"):
        module.run_suite(exp.output, "power_only", candidates=[candidate], cpu_storage=True)
