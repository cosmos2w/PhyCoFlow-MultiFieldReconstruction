#!/usr/bin/env python3
"""Bounded TRAIN/SOURCE support and ensemble probes from immutable banks.

The first 64 declared TRAIN800 rows are fixed before results are read. These
cached predictions use the assessment T256 observation protocol, not the
stochastic online observation law. No model inference or TEST access occurs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("CAR_ROUND9_SCIENTIFIC_CODE_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np
import torch

from phycoflow_reconstruction.coherence.physical_risk import physical_ensemble_risk
from phycoflow_reconstruction.coherence.query_runtime import _scale_statistics
from phycoflow_reconstruction.coherence.state_compute import (
    common_distance,
    exact_common_embeddings,
)
from phycoflow_reconstruction.training.fidelity_quadrature import (
    complement_indices,
    stratified_field_risks,
)
from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.analysis.car_round8_support_readout import build_state_scale
from scripts.analysis.car_scale_cached_decomposition import fair_terms
from scripts.posttraining.assess_car_round7 import read_row, verify_selected_reference


def state_parts(family, bank, members, truth, masses):
    """The existing frozen exact State distance, preserving endpoint gradients."""
    converted = [family._in_declared_units(x, truth)[0] for x in members]
    target = family._in_declared_units(members[0], truth)[1]
    context = {"generated_weights": masses.unsqueeze(0), "reference_weights": masses.unsqueeze(0)}
    left, right = family._endpoint_measures(members[0], truth, context, required=True)
    features = exact_common_embeddings([*converted, target], [left] * len(members) + [right],
        bank["directions"], family.components_by_key["self_marginal_w2"].channel_weights)
    target_features = features.pop()
    def distance(a, b):
        return common_distance(a[0], a[1], b[0], b[1],
            marginal_weight=family.component_weights["self_marginal_w2"],
            mixed_weight=family.component_weights.get("cross_joint_topk_swd", 0.0)).mean()
    attraction = torch.stack([distance(x, target_features) for x in features]).mean()
    separation = sum((distance(features[i], features[k]) for i, k in itertools.combinations(range(len(features)), 2)),
        attraction.new_zeros(())) / (len(features) * (len(features) - 1))
    return attraction, separation


def logpower_parts(family, members, truth):
    """Exact frozen log-power-self Scale block, before prefit weighting."""
    descriptors = torch.stack([_scale_statistics(family, x)[2] for x in members])
    target = _scale_statistics(family, truth)[2]
    attraction, separation = fair_terms(descriptors, target)
    return attraction.mean(), separation.mean()


def probe_score(parts, members, truth, masses, *, epsilon):
    """Derivatives and finite differences along declared mean/spread directions."""
    values = members.detach().clone().requires_grad_(True)
    mean = values.detach().mean(0, keepdim=True)
    shifts = {"mean_away_from_truth": (mean - truth).expand_as(values),
              "centered_spread": values.detach() - mean}
    attraction, separation = parts(values)
    risk = physical_ensemble_risk(values.permute(1, 0, 2, 3), truth, masses,
        metric="member_mse").mean()
    terms = {"attraction": attraction, "separation": separation,
             "fair_score": attraction - separation, "field_risk_mean_model_units": risk}
    result = {}
    for name, value in terms.items():
        gradient = torch.autograd.grad(value, values, retain_graph=True)[0]
        result[name] = {"value": float(value.detach()),
            "directional_derivative": {key: float((gradient * direction).sum()) for key, direction in shifts.items()}}
    for direction_name, direction in shifts.items():
        moved = members.detach() + epsilon * direction
        with torch.no_grad():
            a, r = parts(moved)
            risk_after = physical_ensemble_risk(moved.permute(1, 0, 2, 3), truth, masses,
                metric="member_mse").mean()
        after = {"attraction": a, "separation": r, "fair_score": a-r,
                 "field_risk_mean_model_units": risk_after}
        for name, value in after.items():
            result[name].setdefault("finite_delta", {})[direction_name] = float(value) - result[name]["value"]
    return result


def pair_identity(parts, members):
    a, r = parts(members)
    pairs = []
    for i, j in itertools.combinations(range(len(members)), 2):
        pair_a, pair_r = parts(members[[i, j]])
        pairs.append(float((pair_a-pair_r).detach()))
    score = float((a-r).detach())
    return {"j4_score": score, "j2_pair_scores": pairs, "j2_mean": float(np.mean(pairs)),
            "absolute_difference": abs(score-float(np.mean(pairs))),
            "pair_definition": "six overlapping J2 pairs of the same J4; not independent experiments"}


def audit_row(native, selected, query, ordinal, draws):
    verify_selected_reference(native, selected, query)
    members = native["members_model"].double().permute(1, 0, 2, 3)
    truth = native["truth_model"].double()
    mass = native["native_masses"].double()
    n, _count = len(mass), len(query)
    total = mass.sum()
    mean = members.mean(1)
    mse = physical_ensemble_risk(members, truth, mass, metric="member_mse")[0]
    mean_mse = ((mean-truth).square() * mass[None, :, None]).sum(1)[0] / total
    variance = ((members-mean[:, None]).square().sum(1) / (members.shape[1]-1)
                * mass[None, :, None]).sum(1)[0] / total
    identity_error = (mse-mean_mse-(members.shape[1]-1)/members.shape[1]*variance).abs()
    errors = (members-truth[:, None]).square().mean(1)[0]
    keep = torch.ones(n, dtype=torch.bool)
    keep[query] = False
    complement = torch.arange(n)[keep]
    selected_contribution = (errors[query] * mass[query, None]).sum(0) / total
    selected_mass = mass[query].sum()
    exact_complement = (errors[complement] * mass[complement, None]).sum(0) / total
    # Closed-form design variance for sampling without replacement, conditional
    # on these fixed members. The whole complement, not selected mass, is random.
    element = errors[complement] * mass[complement, None]
    population_variance = element.var(dim=0, unbiased=True)
    estimates = {}
    for size in (512, 1024):
        rows = []
        for draw in range(draws):
            chosen = complement_indices(query[None], n, size,
                seed=93000000 + ordinal * 10000, absolute_step=draw)[0]
            value = stratified_field_risks(members[:, :, query], truth[:, query],
                members[:, :, chosen], truth[:, chosen], query[None], chosen[None], mass,
                metric="member_mse")[0]
            rows.append(value.numpy())
        sample = np.asarray(rows)
        analytic_sd = (len(complement) / total * ((1-size/len(complement)) * population_variance / size).sqrt())
        estimates[str(size)] = {"mean": sample.mean(0).tolist(), "sample_sd": sample.std(0, ddof=1).tolist(),
            "analytic_design_sd": analytic_sd.tolist(), "estimates": sample.tolist()}
    separately_selected = selected["members_model"].double()
    native_slice = native["members_model"].double()[:, :, query]
    delta = separately_selected-native_slice
    relative = ((delta.square().mean((0, 1)) * mass[query, None]).sum(0) /
                ((native_slice.square().mean((0, 1)) * mass[query, None]).sum(0)).clamp_min(1e-30)).sqrt()
    return {"sample_id": native["sample_id"], "native_member_mse_model_units": mse.tolist(),
            "mean_output_mse": mean_mse.tolist(), "unbiased_member_variance": variance.tolist(),
            "member_identity_max_abs_error": float(identity_error.max()),
            "selected_contribution_native_mass": selected_contribution.tolist(),
            "complement_contribution_native_mass": exact_complement.tolist(),
            "selected_self_normalized": (selected_contribution * total / selected_mass).tolist(),
            "selected_mass_fraction": float(selected_mass/total), "estimates": estimates,
            "selected_vs_native_slice_weighted_relative_l2": relative.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--selected-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--probe-conditions", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.draws < 2 or not 1 <= args.probe_conditions <= 4 or args.threads < 1:
        parser.error("draws >= 2, 1-4 probe conditions, and positive threads required")
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    spec = json.loads(args.spec.read_text())
    panel_path = checked_ref(spec["panel"])
    panel = json.loads(panel_path.read_text())
    native_path = checked_ref(spec["source_native_receipt"])
    native_receipt = json.loads(native_path.read_text())
    selected_path = args.selected_receipt.resolve(strict=True)
    selected_receipt = json.loads(selected_path.read_text())
    source_sha = spec["source_checkpoint"]["sha256"]
    if (spec["split"] != "train" or len(panel["sample_ids"]) != 800
            or selected_receipt["sample_ids"] != panel["sample_ids"]
            or native_receipt["sample_ids"] != panel["sample_ids"]
            or native_receipt["checkpoint_sha256"] != source_sha
            or selected_receipt["checkpoint_sha256"] != source_sha
            or native_receipt["members"] != 4 or selected_receipt["members"] != 4):
        raise ValueError("matched SOURCE TRAIN800/J4 panel required")
    frozen_ids = panel["sample_ids"][:64]
    query = torch.as_tensor(panel["query_indices"], dtype=torch.long)
    if len(query) != 4096:
        raise ValueError("frozen Q4096 geometry required")
    dataset, families, core = build_state_scale(spec, native_receipt)
    rows, probes = [], []
    try:
        for ordinal, sample_id in enumerate(frozen_ids):
            native = read_row(native_path, native_receipt, ordinal)
            selected = read_row(selected_path, selected_receipt, ordinal)
            if native["sample_id"] != sample_id:
                raise ValueError("frozen diagnostic order differs")
            rows.append(audit_row(native, selected, query, ordinal, args.draws))
            if ordinal < args.probe_conditions:
                members = selected["members_model"].double()
                truth = selected["truth_model"].double()
                masses = selected["native_masses"].double()
                state = lambda x, masses=masses, truth=truth: state_parts(families["global_distribution"], core["state_bank"], x, truth, masses)
                power = lambda x, truth=truth: logpower_parts(families["multiscale_spectrum"], x, truth)
                probes.append({"sample_id": sample_id,
                    "state": probe_score(state, members, truth, masses, epsilon=0.01),
                    "scale_logpower_self": probe_score(power, members, truth, masses, epsilon=0.01),
                    "state_pair_identity": pair_identity(state, members),
                    "scale_logpower_pair_identity": pair_identity(power, members)})
    finally:
        dataset.close()
    native_risks = np.asarray([row["native_member_mse_model_units"] for row in rows])
    summaries = {}
    for size in ("512", "1024"):
        draws = np.asarray([row["estimates"][size]["estimates"] for row in rows])
        analytic = np.asarray([row["estimates"][size]["analytic_design_sd"] for row in rows])
        pooled_sd = np.sqrt((analytic**2).sum(0)) / len(rows)
        summaries[size] = {"mean_estimated_over_draws_and_conditions": draws.mean((0, 1)).tolist(),
            "pooled_draw_sd": draws.mean(0).std(0, ddof=1).tolist(),
            "analytic_pooled_design_sd": pooled_sd.tolist(),
            "analytic_pooled_sd_fraction_of_native": (pooled_sd / native_risks.mean(0)).tolist()}
    output = {"schema": "car_round9_cached_mechanism_audit_v1", "status": "completed",
        "split": "train", "sample_ids": frozen_ids, "members": 4, "fields": native_receipt["field_order"],
        "observation_law": "saved fixed T256 assessment; not online stochastic observations",
        "population_scope": "64 predeclared diagnostic conditions from existing TRAIN800, not a new population evaluation",
        "physical_support": "native positive-mass sites; fixed Q4096 plus uniform without-replacement complement, native total mass",
        "draws_per_size_per_condition": args.draws, "native_pooled_member_mse_model_units": native_risks.mean(0).tolist(),
        "quadrature_summary": summaries, "condition_records": rows, "endpoint_probes": probes,
        "probe_scope": "Frozen State and log-power-self Scale endpoint gradients; shared mean shift and centered spread, epsilon 0.01. Field risk is the mean of model-normalized field risks on Q4096, self-normalized by selected physical mass; it is a directional diagnostic, not the S+C training-risk estimator. No claim about parameter-space ConFIG or Adam direction.",
        "inputs": {"spec": ref(args.spec), "panel": ref(panel_path), "native_receipt": ref(native_path),
                   "selected_receipt": ref(selected_path), "script": ref(Path(__file__)),
                   "scientific_code_root": str(ROOT),
                   "scientific_source_manifest": ref(ROOT / "source_manifest.json") if (ROOT / "source_manifest.json").is_file() else None},
        "test_locked": True, "wall_seconds": time.monotonic()-start}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
