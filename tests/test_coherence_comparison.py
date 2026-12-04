"""Scientific/display contracts of the cache-only comparison seam."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from phycoflow_reconstruction.evaluation.coherence_comparison import (
    field_error_summary,
    load_comparison,
    render_cached_comparison,
    render_comparison,
    validate_comparison,
)


def cache_example(*, members=1, structured=False):
    """Deliberately non-combustion example; descriptor values are illustrative."""
    coords = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    if not structured:
        coords[3] = (.83, .72)
    reference = np.array([[0., 2.], [1., 2.5], [2., 3.], [3., 3.5]])
    arrays = {
        "reference": reference,
        "before": np.stack([reference + .8 + .1 * j for j in range(members)]),
        "after": np.stack([reference + .2 + .05 * j for j in range(members)]),
        "coordinates": coords,
        "physical_weights": np.array([[1., 1.], [2., 0.], [1., 1.], [0., 3.]]),
        "member_ids": np.asarray([f"draw_{i}" for i in range(members)]),
        "state_x": np.array([0., 1., 2., 3., 4.]),
        "state_reference": np.array([0., .25, .5, .75, 1.]),
        "state_before": np.array([0., .05, .25, .5, .8]),
        "state_after": np.array([0., .2, .45, .7, 1.]),
        "scale_x": np.arange(1, 5),
        "scale_reference": np.array([.4, .3, .2, .1]),
        "scale_before": np.array([.7, .2, .08, .02]),
        "scale_after": np.array([.45, .28, .18, .09]),
        "shape_reference": np.array([[.1, .6], [.4, .8]]),
        "shape_before": np.array([[.1, .35], [.5, .55]]),
        "shape_after": np.array([[.12, .58], [.39, .78]]),
    }
    if structured:
        arrays["grid_index"] = np.arange(4).reshape(2, 2)
    mode = "deterministic" if members == 1 else "conditional"
    r = 0. if members == 1 else .2
    metadata = {
        "schema": "coherence_comparison_v1",
        "sample_id": "illustrative_condition_0", "split": "illustrative",
        "selection": "predeclared synthetic illustration; no measured efficacy claim",
        "physical_support": "explicit per-field positive site weights; zero weights are excluded",
        "model_law": "same illustrative observation/output law at both endpoints",
        "endpoint_law_ids": ["illustrative_output_law", "illustrative_output_law"],
        "member_mode": mode, "members_independent": members > 1,
        "endpoint_labels": ["Before repair", "After repair"],
        "field_names": ["tracer_density", "potential"],
        "field_units": ["kg/m^3", "V"], "coordinate_labels": ["x [m]", "y [m]"],
        "view": {"kind": "native_2d", "description": "explicit coordinates; no inferred connectivity"},
        "observer": {"identity": "illustrative_frozen_observer", "fit_split": "train", "frozen": True,
                     "definition": "illustrative saved descriptors and A/R/S; not model evidence",
                     "shape_domain": "explicit illustrative finite birth/death diagrams; no topology computed"},
        "score_scope": "one illustrative condition", "score_sample_ids": ["illustrative_condition_0"],
        "scores": [
            {"family": family, "label": "saved illustrative score", "units": "illustrative observer units",
             "definition": "synthetic A/R/S chosen for interface demonstration",
             "before": [1., r, 1. - r], "after": [.5, r, .5 - r]}
            for family in ("State", "Scale", "Shape")
        ],
        "diagnostics": [
            {"family": "State", "kind": "curves", "label": "marginal CDF",
             "definition": "illustrative supplied mass CDF; no CDF computed by renderer",
             "member_scope": "illustrative saved distribution", "x_label": "tracer_density [kg/m^3]",
             "y_label": "CDF", "x": "state_x", "reference": "state_reference",
             "before": "state_before", "after": "state_after"},
            {"family": "Scale", "kind": "curves", "label": "band energy fractions",
             "definition": "illustrative supplied spectral-band profile; no FFT computed by renderer",
             "member_scope": "illustrative saved profile", "x_label": "declared band index",
             "y_label": "energy fraction", "x": "scale_x", "reference": "scale_reference",
             "before": "scale_before", "after": "scale_after"},
            {"family": "Shape", "kind": "diagram", "label": "finite persistence",
             "definition": "illustrative finite pairs only; essential features excluded explicitly",
             "member_scope": "one declared illustrative member", "x_label": "birth [observer units]",
             "y_label": "death [observer units]", "reference": "shape_reference",
             "before": "shape_before", "after": "shape_after"},
        ],
    }
    return arrays, metadata


def test_weighted_field_errors_use_field_masks_and_masked_nan_sentinels():
    arrays, metadata = cache_example(members=2)
    mask = arrays["physical_weights"] == 0
    for key in ("reference", "before", "after"):
        if arrays[key].ndim == 2:
            arrays[key][mask] = np.nan
        else:
            arrays[key][:, mask] = np.nan
    comparison = validate_comparison(arrays, metadata)
    summary = field_error_summary(comparison)
    np.testing.assert_allclose(summary["before"]["displayed_mean_rmse"], [.85, .85])
    np.testing.assert_allclose(summary["before"]["expected_member_rmse"], np.sqrt((.8**2 + .9**2) / 2))
    np.testing.assert_allclose(summary["before"]["rms_member_spread"], [.05, .05])
    assert summary["before"]["expected_member_rmse"] != summary["before"]["displayed_mean_rmse"]


def test_j1_never_synthesizes_separation_or_unbiased_member_variance():
    arrays, metadata = cache_example()
    summary = field_error_summary(validate_comparison(arrays, metadata))
    assert summary["before"]["rms_member_spread"] is None
    np.testing.assert_array_equal(summary["before"]["expected_member_rmse"],
                                  summary["before"]["displayed_mean_rmse"])
    metadata["scores"][0]["before"] = [1., .1, .9]
    with pytest.raises(ValueError, match="J1 separation"):
        validate_comparison(arrays, metadata)


@pytest.mark.parametrize("change,match", [
    (lambda a, m: m.update(member_mode="conditional"), "J1"),
    (lambda a, m: m.update(members_independent=True), "independent"),
    (lambda a, m: m.update(endpoint_law_ids=["source_output_law", "changed_output_law"]), "output laws differ"),
    (lambda a, m: m["observer"].update(frozen=False), "frozen"),
    (lambda a, m: m["observer"].update(fit_split="validation"), "TRAIN"),
    (lambda a, m: m["scores"][0].update(before=[1., 0., .4]), "attraction minus"),
    (lambda a, m: m["scores"].pop(), "State, Scale and Shape"),
    (lambda a, m: m.update(score_sample_ids=["unmatched_condition"]), "displayed condition"),
    (lambda a, m: a.update(coordinates=np.zeros((4, 3))), "2D slice"),
    (lambda a, m: a.update(after=np.zeros((2, 4, 2))), "must match"),
    (lambda a, m: a.update(physical_weights=np.zeros((4, 2))), "nonempty"),
    (lambda a, m: a.update(grid_index=np.zeros((2, 2), dtype=int)), "permutation"),
    (lambda a, m: a.update(shape_before=np.array([[.5, .2]])), "birth <= death"),
])
def test_refuses_changed_or_incomplete_cache_contracts(change, match):
    arrays, metadata = cache_example()
    change(arrays, metadata)
    with pytest.raises(ValueError, match=match):
        validate_comparison(arrays, metadata)


@pytest.mark.parametrize("structured", [False, True])
def test_real_npz_reload_and_render_preserve_scores_and_annotate_error_panels(tmp_path, monkeypatch, structured):
    import matplotlib.axes
    import matplotlib.image

    import phycoflow_reconstruction.evaluation.coherence_comparison as rendering

    arrays, metadata = cache_example(members=1 if structured else 3, structured=structured)
    if not structured:
        # A float32 reduction would lose the middle draw. The title must score
        # exactly the float64 mean actually passed to the physical map.
        arrays["before"] = arrays["before"].astype(np.float32)
        arrays["before"][:, :, 0] = np.array([1e8, 1., -1e8])[:, None]
    np.savez(tmp_path / "cache.npz", **arrays)
    (tmp_path / "cache.json").write_text(json.dumps(metadata))
    titles = []
    original = matplotlib.axes.Axes.set_title

    def record_title(axis, title, *args, **kwargs):
        titles.append(title)
        return original(axis, title, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "set_title", record_title)
    displayed = []
    original_draw = rendering._draw_field

    def record_display(axis, comparison, values, field, **kwargs):
        displayed.append(values.copy())
        return original_draw(axis, comparison, values, field, **kwargs)

    monkeypatch.setattr(rendering, "_draw_field", record_display)
    result = render_cached_comparison(tmp_path / "cache.npz", tmp_path / "cache.json", tmp_path / "render")
    assert len(result["figures"]) == 3
    assert sum("RMSE" in title for title in titles) == 4
    assert any("[V]" in title for title in titles if "RMSE" in title)
    assert result["metadata"]["scores"] == metadata["scores"]
    assert result["additional_inference"] is result["observer_scores_recomputed"] is False
    assert result["topology_computed"] is False
    assert result["inputs"]["payload"]["sha256"]
    weights = arrays["physical_weights"][:, 0]
    displayed_rmse = np.sqrt(np.sum(weights * (displayed[1] - displayed[0])**2) / weights.sum())
    assert result["field_errors"]["before"]["displayed_mean_rmse"][0] == pytest.approx(displayed_rmse)
    if not structured:
        np.testing.assert_allclose(displayed[1], 1 / 3)
    for item in result["figures"]:
        assert (tmp_path / "render" / item["pdf"]).read_bytes().startswith(b"%PDF-")
        assert matplotlib.image.imread(tmp_path / "render" / item["png"]).shape[-1] in (3, 4)
    loaded = load_comparison(tmp_path / "cache.npz", tmp_path / "cache.json")
    np.testing.assert_array_equal(loaded.arrays["coordinates"], arrays["coordinates"])
    with pytest.raises(FileExistsError):
        render_comparison(loaded, tmp_path / "render")
    assert json.loads((tmp_path / "render" / "comparison.json").read_text())["members"] == (1 if structured else 3)


def test_bad_field_selection_does_not_create_output(tmp_path):
    arrays, metadata = cache_example()
    with pytest.raises(ValueError, match="absent"):
        render_comparison(validate_comparison(arrays, metadata), tmp_path / "bad", fields=["unknown"])
    assert not (tmp_path / "bad").exists()


def test_unstructured_cache_never_invents_connectivity_or_calls_scoring():
    arrays, metadata = cache_example()
    original = deepcopy(arrays)
    comparison = validate_comparison(arrays, metadata)
    assert "grid_index" not in comparison.arrays
    field_error_summary(comparison)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], original[key])
