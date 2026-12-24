"""Known gradient geometry and corrupt-input checks, without model execution."""

import copy

import numpy as np
import pytest
from summarize import NAMES, summarize_rows


def fixture():
    vectors = {
        "MSE": [1.0, 0.0],
        "Data": [1.0, 0.0],
        "PDE": [0.0, 1.0],
        "A": [1.0, 0.0],
        "B": [-1.0, 0.0],
        "C": [0.0, 0.0],
    }
    norms = {name: float(np.linalg.norm(value)) for name, value in vectors.items()}
    cosines = {
        a: {
            b: None
            if norms[a] * norms[b] <= 1e-24
            else float(np.dot(vectors[a], vectors[b]) / (norms[a] * norms[b]))
            for b in vectors
        }
        for a in vectors
    }
    return [
        {
            "batch_seed": seed,
            "filtered": filtered,
            "norms": norms.copy(),
            "cosines": copy.deepcopy(cosines),
            "raw_losses": dict.fromkeys(vectors, 1.0),
        }
        for seed in (700000, 700001, 700002)
        for filtered in (False, True)
    ]


def test_exact_cancellation_and_inactive_family_stay_explicit():
    result = summarize_rows(fixture())
    assert result["filtered"]["inactive_objectives"] == ["C"]
    assert len(result["combinations"]) == 42
    for row in result["combinations"]:
        if "C" in row["combination"]:
            assert not row["available"]
        elif row["combination"] == "A+B":
            assert row["available"] and row["norm"] == 0
            assert row["cancellation_ratio"] == 0
            assert set(row["cosines"].values()) == {None}


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_row",
        "duplicate_row",
        "negative_norm",
        "asymmetry",
        "non_psd",
        "zero_cosine",
    ],
)
def test_incomplete_or_invalid_gradient_geometry_is_rejected(corruption):
    rows = fixture()
    if corruption == "missing_row":
        rows.pop()
    elif corruption == "duplicate_row":
        rows[-1] = copy.deepcopy(rows[1])
    elif corruption == "negative_norm":
        rows[0]["norms"]["A"] = -1
    elif corruption == "asymmetry":
        rows[0]["cosines"]["A"]["B"] = 0.2
    elif corruption == "zero_cosine":
        rows[0]["cosines"]["C"]["C"] = 1.0
    else:
        for left, right, value in (
            ("MSE", "Data", 0.9),
            ("MSE", "PDE", 0.9),
            ("Data", "PDE", -0.9),
        ):
            rows[0]["cosines"][left][right] = rows[0]["cosines"][right][left] = value
    with pytest.raises(ValueError):
        summarize_rows(rows)


def test_all_combination_formulas_match_explicit_gradient_vector_sums():
    rows, vectors = fixture(), {}
    rng = np.random.default_rng(90210)
    for row in rows:
        values = {name: rng.normal(size=9) for name in NAMES}
        vectors[row["batch_seed"], row["filtered"]] = values
        row["norms"] = {
            name: float(np.linalg.norm(value)) for name, value in values.items()
        }
        row["cosines"] = {
            a: {
                b: float(
                    np.dot(values[a], values[b]) / (row["norms"][a] * row["norms"][b])
                )
                for b in NAMES
            }
            for a in NAMES
        }
    result = summarize_rows(rows)
    for record in result["combinations"]:
        filtered = record["variant"] == "filtered"
        selected = [row for row in rows if row["filtered"] is filtered]
        rms = {
            name: np.sqrt(np.mean([row["norms"][name] ** 2 for row in selected]))
            for name in NAMES
        }
        group = record["combination"].split("+")
        values = vectors[record["batch_seed"], filtered]
        scaled = [values[name] * rms["Data"] / rms[name] for name in group]
        combined = np.mean(scaled, axis=0)
        norm = np.linalg.norm(combined)
        assert record["available"]
        assert record["norm"] == pytest.approx(norm, rel=1e-12)
        assert record["cancellation_ratio"] == pytest.approx(
            norm / np.mean([np.linalg.norm(v) for v in scaled]), rel=1e-12
        )
        for name in ("MSE", "Data", "PDE"):
            expected = np.dot(combined, values[name]) / (
                norm * np.linalg.norm(values[name])
            )
            assert record["cosines"][name] == pytest.approx(expected, abs=1e-12)
