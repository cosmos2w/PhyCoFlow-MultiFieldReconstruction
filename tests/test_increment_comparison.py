"""The assessment cache measures states before comparing conditional reconstructions."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from phycoflow_reconstruction.coherence.increment_scale import sampled_increment_scale
from phycoflow_reconstruction.coherence.query_sampling import (
    SharedQuerySampler,
    full_target_query_batch,
)
from phycoflow_reconstruction.evaluation.increment_comparison import (
    lag_metrics,
    render_increment_comparison,
)
from phycoflow_reconstruction.evaluation.increment_panel import (
    IncrementPanel,
    Lag,
    PanelSpec,
    Prediction,
    measure_increment_panel,
    periodic_grid_geometry,
)


def example(n=2, *, sampled=False):
    fields = tuple(f"species{i}" for i in range(n))
    batch = SharedQuerySampler(fields, seed=2).draw() if sampled else full_target_query_batch(n)
    ids = tuple(f"frame_{i}" for i in range(4))
    spec = PanelSpec(
        "Synthetic",
        "VALIDATION",
        ids,
        fields,
        ("1",) * n,
        "periodic",
        "fixed",
        "m",
        (Lag("x", 0.2, 0.25, 12), Lag("y", 0.1, 0.75, 12)),
        batch,
    )
    geometry = periodic_grid_geometry((3, 4), ((0, 1), (1, 0)))
    fields = np.random.default_rng(234).normal(size=(4, 12, n))
    flipped = fields.copy()
    flipped[:, :, 0] *= -1
    models = {
        "sign": Prediction(flipped[:, None], "paired", "sign reversal", ids),
        "draws": Prediction(
            np.stack([fields, -fields, fields * 2], axis=1),
            "conditional",
            "synthetic member arithmetic",
            ids,
        ),
    }
    scales = np.arange(1, 2 * n + 1, dtype=float).reshape(2, n)
    return spec, geometry, scales, fields, models


@pytest.mark.parametrize(("n", "sampled"), [(1, False), (2, False), (45, True)])
def test_panel_round_trip_matches_shared_scoring(n, sampled, tmp_path):
    spec, geometry, scales, fields, models = example(n, sampled=sampled)
    panel = measure_increment_panel(spec, geometry, scales, fields, models, chunk_size=3)
    path = tmp_path / "panel.npz"
    panel.save(path)
    with pytest.raises(FileExistsError):
        panel.save(path)
    loaded = IncrementPanel.load(path)
    assert loaded.spec == spec and loaded.spec.exhaustive != sampled
    for name, model in models.items():
        expected = sampled_increment_scale(
            torch.from_numpy(model.values).transpose(0, 1),
            torch.from_numpy(fields),
            batch=spec.queries,
            geometry=geometry,
            scales=scales,
            mode=model.mode,
            lag_weights=(0.25, 0.75),
            capture_score_components=True,
        )
        actual = loaded.scores(name)
        assert ("Mutual" in actual) == (n > 1)
        for term, values in expected["score_breakdown"]["increment"].items():
            np.testing.assert_allclose(actual["Scale"][term], values.numpy(), atol=1e-14)
    if sampled:
        assert len(spec.labels) <= 4
    if n == 1:
        np.testing.assert_array_equal(loaded.scores("sign")["Scale"]["score"], 0)


def test_periodic_direction_sign_counts_and_member_first():
    args = example()
    panel = measure_increment_panel(*args)
    raw = args[3].reshape(4, 3, 4, 2)
    dx = np.roll(raw, -1, axis=2) - raw
    np.testing.assert_allclose(panel.reference[:, 2, 0], dx.prod(axis=-1).mean((1, 2)) / 2)
    np.testing.assert_allclose(panel.models["draws"].values.mean(axis=1), 2 * panel.reference)
    np.testing.assert_allclose(
        panel.models["sign"].values[:, 0, :, :],
        panel.reference * np.array([1, 1, -1])[None, :, None],
    )
    rows = list(lag_metrics(panel, "sign"))
    assert rows[0]["opposite"] is None
    assert rows[-1]["opposite"] == rows[-1]["resolved_reference_members"] == 4
    assert list(lag_metrics(panel, "sign", sign_floor=100))[-1]["resolved_reference_members"] == 0
    with pytest.raises(ValueError, match="nonzero"):
        periodic_grid_geometry((3, 4), ((3, 0),))


def test_mismatched_conditions_and_invalid_members():
    spec, geometry, scales, fields, models = example()
    with pytest.raises(ValueError, match="sample IDs"):
        measure_increment_panel(
            spec,
            geometry,
            scales,
            fields,
            {"bad": replace(models["sign"], sample_ids=spec.sample_ids[::-1])},
        )
    with pytest.raises(ValueError, match="sample"):
        replace(spec, sample_ids=("same",) * 4)
    with pytest.raises(ValueError, match="unit total"):
        replace(spec, lags=(spec.lags[0],))
    panel = measure_increment_panel(spec, geometry, scales, fields, models)
    with pytest.raises(ValueError, match="independent"):
        replace(panel, models={"bad": replace(panel.models["sign"], mode="conditional")})
    with pytest.raises(ValueError, match="finite"):
        replace(panel, reference=panel.reference * np.nan)


def test_comparison_outputs_and_paired_intervals(tmp_path):
    pytest.importorskip("matplotlib")
    panel = measure_increment_panel(*example())
    directory = tmp_path / "report"
    options = {"before": "sign", "after": "draws", "focus": [panel.spec.labels[-1]]}
    with pytest.raises(ValueError, match="blocks"):
        render_increment_comparison(panel, directory, block_size=3, **options)
    result = render_increment_comparison(panel, directory, block_size=2, **options)
    assert len(result["figures"]) == 2
    for figure in result["figures"]:
        for filename in figure.values():
            assert (directory / filename).stat().st_size > 1000
    assert json.loads((directory / "comparison.json").read_text())["coverage"] == "all queries"
    with (directory / "summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 18 and rows[0]["query"] == "Scale"
    diff = panel.scores("draws")["Scale"]["score"] - panel.scores("sign")["Scale"]["score"]
    assert float(rows[0]["change"]) == pytest.approx(diff.mean())
    assert float(rows[0]["low95"]) == pytest.approx(diff.reshape(2, 2).mean(1).min())
    assert float(rows[0]["high95"]) == pytest.approx(diff.reshape(2, 2).mean(1).max())
    with pytest.raises(FileExistsError):
        render_increment_comparison(panel, directory, **options)


def test_single_field_zero_change_renders_without_mutual_or_intervals(tmp_path):
    pytest.importorskip("matplotlib")
    panel = measure_increment_panel(*example(n=1))
    same = replace(panel, models={"baseline": panel.models["sign"], "again": panel.models["sign"]})
    result = render_increment_comparison(same, tmp_path / "flat", before="baseline", after="again")
    assert result["bootstrap"] is None
    with (tmp_path / "flat" / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["query"] for row in rows} == {"Scale", "Self", "self species0"}
    assert all(not row["low95"] and float(row["change"]) == 0 for row in rows)


def test_position_scores_match_global_panel_and_detect_sign():
    from phycoflow_reconstruction.coherence.increment_position import IncrementPosition
    from phycoflow_reconstruction.evaluation.position_scale import measure_position_scores

    spec, geometry, scales, fields, models = example(1)
    base = measure_increment_panel(spec, geometry, scales, fields, models)
    xy = torch.cartesian_prod(torch.arange(3), torch.arange(4))
    pos = IncrementPosition.build(xy, geometry, {"bins": [2, 2], "locality": 0}, periods=[3, 4])
    rows = measure_position_scores(spec, pos, scales, fields, models, chunk_size=3)
    for name in models:
        for key, values in base.scores(name)["Scale"].items():
            np.testing.assert_allclose(rows[name]["increment"][key], values, atol=1e-14)
    assert np.all(rows["sign"]["signed"]["score"] > 0)
    assert np.all(rows["sign"]["increment"]["score"] == 0)
    with pytest.raises(ValueError, match="sample IDs"):
        measure_position_scores(
            spec,
            pos,
            scales,
            fields,
            {"shuffled": replace(models["sign"], sample_ids=spec.sample_ids[::-1])},
        )


def test_fitted_spatial_residual_against_explicit_filter():
    from helpers.spectral import _fitted, _grid, _signed_config, _smooth_states

    from phycoflow_reconstruction.evaluation.position_scale import fitted_band_terms

    grid = _grid(10)
    states = _smooth_states(grid, 12, fields=3, seed=3)
    family = _fitted(_signed_config(), grid, states)
    coords = grid[None].expand(4, -1, -1)
    draws = states[4:].reshape(2, 4, *states.shape[1:])
    row = fitted_band_terms(
        family, draws, states[:4], coords, mode="conditional", bands=[0], train_power_rms=2
    )
    basis = family.basis
    matrix = (basis * family.filters[0]) @ basis.T * family.mass
    errors = [matrix @ (family._select(x) - family._select(states[:4])) for x in draws]
    expected = (errors[0] * errors[1] * family.mass[:, None]).sum(1) / 2
    torch.testing.assert_close(row["score"], expected.double(), rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="geometry"):
        fitted_band_terms(family, draws, states[:4], coords.flip(1), mode="conditional")


@pytest.mark.parametrize("locality", [0.4, 1.0])
def test_regional_panel_round_trip_and_projection(tmp_path, locality):
    from phycoflow_reconstruction.coherence.increment_position import IncrementPosition

    spec, geometry, scales, y, models = example(5, sampled=True)
    xy = torch.cartesian_prod(torch.arange(3), torch.arange(4))
    plan = IncrementPosition.build(xy, geometry, {"bins":[2, 2], "locality":locality}, periods=[3,4])
    panel = measure_increment_panel(spec, geometry, scales, y, models, position=plan, chunk_size=3)
    panel.save(tmp_path / "regional.npz")
    restored = IncrementPanel.load(tmp_path / "regional.npz")
    global_only = measure_increment_panel(spec, geometry, scales, y, models)
    projected = restored.global_projection()
    np.testing.assert_allclose(projected.reference, global_only.reference, atol=1e-12)
    for key, model in models.items():
        np.testing.assert_allclose(projected.models[key].values, global_only.models[key].values, atol=1e-12)
        expected = sampled_increment_scale(
            torch.from_numpy(model.values).transpose(0, 1), torch.from_numpy(y), spec.queries, geometry,
            scales, mode=model.mode, lag_weights=[lag.weight for lag in spec.lags], position=plan,
            capture_score_components=True)["score_breakdown"]
        for name, group in [("Scale","increment"),("Self","self"),("Mutual","mutual")]:
            for term, values in restored.scores(key)[name].items():
                np.testing.assert_allclose(values, expected[group][term], atol=1e-12)
