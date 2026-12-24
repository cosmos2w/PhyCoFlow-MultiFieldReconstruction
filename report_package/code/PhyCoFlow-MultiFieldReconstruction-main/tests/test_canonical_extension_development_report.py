"""A paper must display authenticated cohorts, not invent missing comparisons."""

import pytest
from test_canonical_extension_numerics import case_module


def test_development_paper_refuses_missing_cohort_before_creating_claim_artifacts(tmp_path):
    build = case_module("canonical_extension", "development_report").build_development_report
    output = tmp_path / "paper"
    with pytest.raises(ValueError, match="cohort"):
        build(
            tmp_path / "sources",
            tmp_path / "selections",
            output,
            cases=("ks", "brusselator"),
            seeds=(142, 143),
        )
    assert not output.exists()


def test_development_paper_preserves_real_engineering_results_and_claim_limits(tmp_path):
    import shutil

    from test_canonical_extension_post import source_experiment

    exp = source_experiment(tmp_path / "fixture")
    sources = tmp_path / "sources"
    destination = sources / "ks/seed142"
    shutil.copytree(exp.output, destination)
    exp.output = destination
    settings = {
        "steps": 1,
        "lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "calibration_batches": 1,
        "weights": [0.01],
        "arms": {"ks": ["A"]},
        "baseline_max_interpolation_ratio": 0.5,
        "development_mse_tolerance": 0.05,
        "evaluation_draws": 1,
        "auxiliary": {
            "ks_lag_steps": [1, 3],
            "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
            "ks_floor": 1e-15,
            "ks_support_fraction": 1e-10,
            "ks_spatial_grid": 32,
            "ks_topology_slices": 3,
        },
    }
    selections = tmp_path / "selections"
    case_module("canonical_extension", "study").run_source(
        exp, settings, selections / "ks.json", screen=True
    )
    supplementary = {
        "common_grids": {"ks": [16, 32]},
        "smooth_grids": {"ks": [16, 32]},
        "mse_tolerance": 0.05,
        "draws": 1,
        "include_fourier_cubic": False,
    }
    case_module("canonical_extension", "supplement_study").run_supplement_source(
        exp, supplementary, selections / "ks.json", selections / "ks_filter.json", screen=True
    )
    build = case_module("canonical_extension", "development_report").build_development_report
    output = tmp_path / "paper"
    result = build(
        sources,
        selections,
        output,
        cases=("ks",),
        seeds=(142,),
        bootstrap_draws=100,
        require_supplement=True,
    )
    assert result["engineering_only"] is True
    assert result["claims"]["fresh_confirmation"] is False
    assert result["means"]["ks"]["A"]["normalized_mse"] > 0
    assert (output / "manuscript.pdf").stat().st_size > 10000
    assert "PDE comparability is not established" in (output / "manuscript.md").read_text()
    assert result["supplement"]["means"]["ks"]["Data+Smoothing"]["normalized_mse"] > 0
    assert len(result["supplement"]["example_figures"]["ks"]) == min(
        2, len(exp.data.splits["test"])
    )
    assert (output / "supplementary_physics.png").exists()
    evaluation = destination / "supplement_v1/Data_test.json"
    evaluation.write_text(evaluation.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        build(
            sources,
            selections,
            tmp_path / "tampered_paper",
            cases=("ks",),
            seeds=(142,),
            require_supplement=True,
        )
    assert not (tmp_path / "tampered_paper").exists()
    exp.data.close()
