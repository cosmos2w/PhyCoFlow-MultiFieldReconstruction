"""Fixed descriptive validation contrasts; never a confirmation decision."""

import math

import numpy as np

from cases.filtered_matched.collection import METRICS
from cases.filtered_matched.plan import select_search_means


def analyze(plan, records, expected):
    if (
        set(records) != {r["id"] for r in plan["candidates"]} | {"Base"}
        or expected["case"] != "brusselator"
        or expected["split"] != "validation"
        or len(expected["frames"]) != 3
        or len(set(expected["frames"])) != 3
        or expected["draws"] != 2
        or not expected["trajectory_ids"]
        or len(set(expected["trajectory_ids"])) != len(expected["trajectory_ids"])
    ):
        raise ValueError("Require the complete declared Brusselator validation comparison")
    coverage = {
        (i, f, d) for i in expected["trajectory_ids"] for f in expected["frames"] for d in (0, 1)
    }
    arrays = {}
    for name, record in records.items():
        cells = [(r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]]
        if (
            record.get("complete") is not True
            or any(record["identity"].get(k) != v for k, v in expected.items())
            or set(cells) != coverage
            or len(cells) != len(coverage)
        ):
            raise ValueError("Incomplete or inconsistent validation identity/coverage")
        for row in record["rows"]:
            values = row["metrics"]
            if (
                row["source_seed"] != expected["source_seed"]
                or set(values) != set(METRICS)
                or any(not math.isfinite(v) or v < 0 for v in values.values())
            ):
                raise ValueError("Invalid source or native metric payload")
        arrays[name] = np.array(
            [
                [
                    math.fsum(r["metrics"][m] for r in record["rows"] if r["trajectory_id"] == i)
                    / 6
                    for m in METRICS
                ]
                for i in expected["trajectory_ids"]
            ]
        )
    means = {
        name: {m: math.fsum(values[:, j]) / len(values) for j, m in enumerate(METRICS)}
        for name, values in arrays.items()
    }
    selection = select_search_means(plan, {r["id"]: means[r["id"]] for r in plan["candidates"]})
    roles = {
        name + " strategy": selection["strategies"][key]["id"]
        for name, key in [("Data", "Data"), ("PDE", "PDE"), ("Coherence", "coherence")]
    }
    for name, key in [
        ("Best single", "best_single"),
        ("Best proper subset", "best_proper_subset"),
        ("ABC", "full_combination"),
    ]:
        if selection[key] is not None:
            roles[name] = selection[key]["id"]
    for name, key in [("Coherence-rate Data", "coherence"), ("PDE-rate Data", "PDE")]:
        roles[name] = f"Data_lr{selection['strategies'][key]['lr']:g}_w0"
    roles.update(Base="Base")
    pairs = [
        ("Coherence strategy", "Data strategy"),
        ("Coherence strategy", "Coherence-rate Data"),
        ("Coherence strategy", "PDE strategy"),
        ("PDE strategy", "Data strategy"),
        ("PDE strategy", "PDE-rate Data"),
        ("ABC", "Best single"),
        ("ABC", "Best proper subset"),
        ("Coherence strategy", "Base"),
        ("Data strategy", "Base"),
    ]
    n = len(expected["trajectory_ids"])
    indices = np.random.default_rng(20260908).integers(n, size=(10000, n))
    weights = np.array([np.bincount(row, minlength=n) for row in indices]) / n
    bootstrap = {
        name: np.einsum("bi,im->bm", weights, arrays[name], optimize=False)
        for name in set(roles.values())
    }
    contrasts = {}
    for left, right in pairs:
        if left not in roles or right not in roles:
            continue
        a, b = roles[left], roles[right]
        difference = bootstrap[a] - bootstrap[b]
        ci = np.quantile(difference, [0.025, 0.975], axis=0)
        values = {}
        for j, metric in enumerate(METRICS):
            reference = means[b][metric]
            relative = (means[a][metric] / reference - 1) * 100 if reference > 0 else None
            relative_ci = (
                np.quantile(
                    (bootstrap[a][:, j] / bootstrap[b][:, j] - 1) * 100, [0.025, 0.975]
                ).tolist()
                if np.all(bootstrap[b][:, j] > 0)
                else None
            )
            values[metric] = {
                "difference": means[a][metric] - reference,
                "difference_ci95": ci[:, j].tolist(),
                "relative_change_percent": relative,
                "relative_change_ci95_percent": relative_ci,
            }
        contrasts[left + " versus " + right] = values
    return {
        "means": means,
        "selection": selection,
        "roles": roles,
        "contrasts": contrasts,
        "bootstrap": {
            "resamples": 10000,
            "seed": 20260908,
            "source_seeds": 1,
            "unit": "paired IC after averaging three frames and two draws",
        },
        "confirmation_claim": False,
        "limitations": [
            "Validation was used for checkpoint and strategy selection.",
            "Intervals condition on the selected source/methods and do not account for selection or source variability.",
            "Nominal descriptive intervals; no multiplicity adjustment or new confirmation threshold.",
        ],
    }
