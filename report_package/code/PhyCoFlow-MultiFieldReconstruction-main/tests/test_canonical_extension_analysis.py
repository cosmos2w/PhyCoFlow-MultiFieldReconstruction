"""Validation-only selection and crossed source/trajectory uncertainty."""

import pytest
from test_canonical_extension_numerics import case_module


def result(values, split="validation"):
    return {
        "complete": True,
        "identity": {"split": split, "source_seed": 142},
        "rows": [
            {
                "source_seed": 142,
                "trajectory_id": str(i),
                "frame": None,
                "draw": d,
                "metrics": {"normalized_mse": m, "derivative_composite_error": p},
            }
            for i, (m, p) in enumerate(values)
            for d in (0, 1)
        ],
    }


def test_weight_selection_uses_validation_physics_with_explicit_mse_guard_only():
    select = case_module("canonical_extension", "analysis").select_weights
    data = result([(1.0, 1.0), (1.0, 1.0)])
    candidates = {
        "B_SF": [
            (0.01, result([(1.02, 0.8), (1.02, 0.8)])),
            (0.1, result([(1.10, 0.5), (1.10, 0.5)])),
        ]
    }
    selected = select("ks", data, candidates, mse_tolerance=0.05)
    assert selected["arms"]["B_SF"]["weight"] == 0.01
    assert selected["arms"]["B_SF"]["mse_guard_passed"] is True
    assert selected["primary_candidate"] == "B_SF"
    assert selected["confirmation_claim"] is False
    with pytest.raises(ValueError, match="validation"):
        select("ks", result([(1.0, 1.0)], split="test"), candidates, mse_tolerance=0.05)


def test_crossed_contrast_counts_sources_and_ics_not_diffusion_draws():
    contrast = case_module("canonical_extension", "analysis").contrast_records
    records = {"candidate": [], "Data": []}
    for seed in (142, 143):
        for arm, factor in (("candidate", 0.8), ("Data", 1.0)):
            record = result([(factor, 2 * factor), (2 * factor, 3 * factor)], split="test")
            record["identity"].update(source_seed=seed, selected_step=1)
            for row in record["rows"]:
                row["source_seed"] = seed
            records[arm].append(record)
    effect = contrast(records, "candidate", "Data", "normalized_mse", draws=500)
    assert effect["counts"]["sources"] == 2
    assert effect["counts"]["trajectories"] == 2
    assert effect["counts"]["diffusion_draws"] == 2
    assert effect["relative_change"] == pytest.approx(-0.2)
    assert effect["low"] == pytest.approx(-0.2)
    assert effect["high"] == pytest.approx(-0.2)
