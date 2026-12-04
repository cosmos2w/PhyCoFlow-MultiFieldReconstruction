"""Read R11 member-field limits from cached native physical assessment rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from scripts.analysis.car_round8_cached_summary import paired_interval
from scripts.posttraining import assess_car_round9 as historical


def summarize_member_fields(assessment, *, epsilon, bootstrap=2000, seed=6042026):
    if epsilon not in (.03, .05) or assessment.get("status") != "completed" or assessment["members"] != 4:
        raise ValueError("complete J4 assessment and explicit R11 allowance required")
    ids, fields = assessment["sample_ids"], assessment["field_order"]
    n = len(ids)
    if len(set(ids)) != n or assessment["split"] not in ("train", "validation"):
        raise ValueError("matched TRAIN or VALIDATION panel required; TEST locked")
    arrays = {}
    for side in ("SOURCE", "candidate"):
        rows = assessment["per_condition_fields"][side]
        arrays[side] = {key: np.asarray([row[key] for row in rows], dtype=np.float64) for key in
            ("member_mse", "ensemble_mean_mse", "unbiased_member_variance")}
        if any(value.shape != (n, len(fields)) or not np.isfinite(value).all() for value in arrays[side].values()):
            raise ValueError("finite ordered native field records required")
        if not np.allclose(arrays[side]["member_mse"], arrays[side]["ensemble_mean_mse"] + .75*arrays[side]["unbiased_member_variance"], rtol=2e-5, atol=1e-9):
            raise ValueError("J4 member = ensemble-mean + spread identity differs")
    source, child = arrays["SOURCE"], arrays["candidate"]
    denominator = source["member_mse"].mean(0)
    if (denominator <= 0).any():
        raise ValueError("positive matched SOURCE member risk required")
    ratio = child["member_mse"].mean(0)/denominator
    indices = np.random.default_rng(seed).integers(0, n, size=(bootstrap, n))
    boot_ratio = np.concatenate([child["member_mse"][chunk].mean(1)/source["member_mse"][chunk].mean(1)
                                 for chunk in np.array_split(indices, 32) if len(chunk)])
    ratio_ci = np.quantile(boot_ratio, [.025, .975], axis=0)
    delta = paired_interval(child["member_mse"]-source["member_mse"], indices)
    margin = paired_interval(child["member_mse"]-(1+epsilon)*source["member_mse"], indices)
    table = []
    for index, field in enumerate(fields):
        entry = {"field": field, "unit": assessment["field_units"][index], "member_ratio": float(ratio[index]),
            "member_ratio_interval_95": ratio_ci[:, index].tolist(), "point_limit": 1+epsilon,
            "member_point_pass": bool(ratio[index] <= 1+epsilon),
            "member_mse_change": float(delta["mean"][index]),
            "member_mse_change_interval_95": [row[index] for row in delta["interval_95"]],
            "member_margin": float(margin["mean"][index]),
            "member_margin_interval_95": [row[index] for row in margin["interval_95"]]}
        for side in ("SOURCE", "candidate"):
            entry[side] = {key: float(value[:, index].mean()) for key, value in arrays[side].items()}
            entry[side]["member_rmse"] = float(np.sqrt(entry[side]["member_mse"]))
            entry[side]["ensemble_mean_rmse"] = float(np.sqrt(entry[side]["ensemble_mean_mse"]))
            entry[side]["member_spread_contribution"] = .75*entry[side]["unbiased_member_variance"]
        table.append(entry)
    # Preserve the R10 sensitivity exactly: ten fixed contiguous validation
    # groups of ten frames and the same seed. Shuffled TRAIN has no such claim.
    temporal = None
    if assessment["split"] == "validation" and ids == [f"trajectory_000000:{index}" for index in range(8000, 8100)]:
        draw = np.random.default_rng(seed).integers(0, 10, size=(bootstrap, 10))
        blocks = np.arange(100).reshape(10, 10)[draw].reshape(bootstrap, 100)
        block_ratios = np.concatenate([child["member_mse"][chunk].mean(1)/source["member_mse"][chunk].mean(1)
                                       for chunk in np.array_split(blocks, 32) if len(chunk)])
        block_ci = np.quantile(block_ratios, [.025, .975], axis=0)
        for index, row in enumerate(table):
            row["temporal_block_member_ratio_interval_95"] = block_ci[:, index].tolist()
        temporal = {"blocks": 10, "frames_per_block": 10, "seed": seed,
            "definition": "Existing R10 ten fixed contiguous VALIDATION100 blocks in manifest order."}
    return {"schema": "car_round11_member_field_readout_v1", "status": "completed", "split": assessment["split"],
        "sample_ids": ids, "members": 4, "field_order": fields, "relative_member_mse_allowance": epsilon, "fields": table,
        "all_field_point_limits_pass": all(row["member_point_pass"] for row in table),
        "mask": assessment.get("physical_mask", "native physical area weights on the declared mask"),
        "bootstrap": {"replicates": bootstrap, "seed": seed, "temporal_sensitivity": temporal},
        "interpretation": "Native member MSE with this panel's matched SOURCE denominator; units are decoded dataset units. Point bounds remain point bounds. Intervals describe within-panel uncertainty, not training-seed uncertainty. Historical signed-risk allowances are not the R11 limit.",
        "test_locked": True}


def write_member_readout(attempt, spec, *, assessment_path=None):
    path = Path(assessment_path) if assessment_path else Path(attempt) / "score/assessment.json"
    assessment = json.loads(path.read_text())
    cfg = yaml.safe_load(Path(spec["run_config"]["path"]).read_text())
    epsilon = cfg["optimization"]["multitask"]["fidelity_budget"]["relative_increase"]
    result = summarize_member_fields(assessment, epsilon=epsilon)
    output = Path(attempt) / "round11_member_fields.json"
    historical._write_or_verify(output, result)
    return historical.ref(output)
