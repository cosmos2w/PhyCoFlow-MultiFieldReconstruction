#!/usr/bin/env python3
"""Assess the raw Senseiver and coverage FFM Round 1 children on VALIDATION100."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.analysis.car_round11_learning_readout import VALIDATION_IDS, sample_indices
from scripts.posttraining import assess_car_round12 as r12
from scripts.posttraining.assess_car_round7 import checked, load, ref, write

CASE = ROOT / "cases/turbulent_combustion/runs"
CAMPAIGN = CASE / "02_Posttrained/_Campaigns/Theory_Repair/Round_01"
REPAIR = CASE / "coherence_adaptive_repair"
R12 = REPAIR / "round_12"
LEASE_ENV = "PHYCOFLOW_THEORY_REPAIR_GPU_LEASE_TOKEN"
NAMES = {"senseiver": "Senseiver", "ffm": "FFM"}
AGES = {"senseiver": (500, 600, 1000), "ffm": (1500, 1600, 2000)}
TEMPERATURE_CUT = 2068.4599609375
ALERT_CUTS = {"hot_zone_co": 0.004839448183882363, "hot_reverse_area": 0.194382855053772}
MONITOR_UNITS = {"hot_zone_co": "CO mass fraction", "hot_reverse_area": "area fraction"}
FIELD_ORDER = ["CH4", "CO", "T", "U_1", "p"]


def assessment_root():
    campaign = CAMPAIGN.resolve(strict=True)
    data2 = Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction").resolve(strict=True)
    if not campaign.is_relative_to(data2):
        raise ValueError("Round 1 assessment payloads must be owned by DATA2")
    return campaign / "assessment"


def r12_attempt(model, epoch):
    label = "SOURCE" if epoch == 0 else f"Epoch{epoch}"
    return R12 / "assessment" / f"{NAMES[model]}_{label}_VALIDATION100_R12_v1"


def compact_rows(rows):
    return {
        "coherence": {name: [r["scores"][name] for r in rows] for name in ("state", "shape")}
        | {"scale_complete_expanded": [r["expanded_scale"]["score"] for r in rows]},
        "fields": {
            name: [r["fields"][name] for r in rows]
            for name in ("member_mse", "ensemble_mean_mse", "unbiased_member_variance")
            if rows[0]["fields"][name] is not None
        },
    }


def native_readout(row, members):
    """Replay the premise calculations: float32 affine decode, then float64 integration."""
    if row["members_model"].shape != (members, 1, 40300, 5):
        raise ValueError("native archive must preserve all members, sites and fields")
    weights = row["native_masses"].double().numpy()
    if weights.shape != (40300,) or not (weights > 0).all() or not np.isfinite(weights).all():
        raise ValueError("positive finite native physical area required")
    weights = weights / weights.sum()
    scale, offset = (row[key].numpy() for key in ("normalizer_scale", "normalizer_offset"))

    def scalars(model_values):
        physical = (model_values * scale + offset).astype(np.float64)
        if not np.isfinite(physical).all():
            raise ValueError("monitor fields must be finite")
        co, temperature, velocity = np.moveaxis(physical[..., 1:4], -1, 0)
        hot = temperature > TEMPERATURE_CUT
        return np.stack(
            (
                np.sum(weights * (co * hot), axis=-1),
                np.sum(weights * (hot & (velocity < 0)), axis=-1),
            ),
            axis=-1,
        )

    return scalars(row["truth_model"][0].numpy()), scalars(row["members_model"][:, 0].numpy())


def physical_records(banks, members):
    """Read each cached native bank once and retain the same T256 and coupled streams."""
    from scripts.posttraining.assess_car_round2_checkpoints import matched_rows

    bank_paths = [checked(identity) for identity in banks.values()]
    receipts = [load(path) for path in bank_paths]
    for receipt in receipts:
        if (
            receipt.get("status") != "completed"
            or receipt.get("split") != "validation"
            or receipt.get("support", "native") != "native"
            or receipt.get("sample_ids") != VALIDATION_IDS
            or receipt.get("members") != members
        ):
            raise ValueError("the frozen native VALIDATION100 member protocol is required")
    records = {role: [] for role in banks}
    for i, sid in enumerate(VALIDATION_IDS):
        rows = [
            r12.read_row(path, receipt, i)
            for path, receipt in zip(bank_paths, receipts, strict=True)
        ]
        for role, row in zip(banks, rows, strict=True):
            matched_rows(rows[0], row)
            reference, values = native_readout(row, members)
            records[role].append(
                {
                    "sample_id": sid,
                    **{
                        key: {
                            "reference": float(reference[j]),
                            "prediction": float(values[:, j].mean()),
                            "members": values[:, j].tolist(),
                        }
                        for j, key in enumerate(ALERT_CUTS)
                    },
                }
            )
    return records


def r12_records(model, epoch, checkpoint_sha):
    attempt = r12_attempt(model, epoch)
    plan, donor, panel, donor_source = r12.context(attempt)
    paths, _, _ = r12.access_banks(attempt, plan, donor, panel, donor_source)
    assessment_path = attempt / "score" / "assessment.json"
    assessment = load(assessment_path)
    if (
        assessment.get("status") != "completed"
        or assessment["sample_ids"] != VALIDATION_IDS
        or assessment["child_checkpoint"] != plan["checkpoint"]
        or plan["checkpoint"]["sha256"] != checkpoint_sha
        or assessment["child_banks"]["native"] != ref(paths["native"])
        or assessment["source_checkpoint"] != plan["source_checkpoint"]
    ):
        raise ValueError("historical Round 12 endpoint binding differs")
    return (
        compact_rows(assessment["per_condition"]["SOURCE"]),
        compact_rows(assessment["per_condition"]["child"]),
        assessment["source_banks"]["native"],
        assessment["child_banks"]["native"],
        plan["source_checkpoint"],
        [ref(attempt / "plan.json"), ref(assessment_path), ref(attempt / "generation_result.json")],
    )


def ffm_parent_records(donor_path, source, source_bank, checkpoint_sha):
    """Recover the already-scored R11 parent in the identical R12 score units."""
    history_path = donor_path.parent / "round11_assessment.json"
    history = load(history_path)
    field_and_shape_ref = history["state_and_ph"]
    field_and_shape = load(checked(field_and_shape_ref))
    decomp_path = donor_path.parent / "score" / "decomposition.json"
    decomposition = load(decomp_path)
    bank = field_and_shape["child_native"]
    source_receipt = load(checked(source_bank))
    bank_receipt = load(checked(bank))
    if (
        history.get("status") != "completed"
        or history["sample_ids"] != VALIDATION_IDS
        or field_and_shape["sample_ids"] != VALIDATION_IDS
        or decomposition["sample_ids"] != VALIDATION_IDS
        or bank_receipt["checkpoint_sha256"] != checkpoint_sha
        or bank_receipt["source_bank_sha256"] != source_bank["sha256"]
        or bank_receipt["source_sha256"] != source_receipt["source_sha256"]
        or field_and_shape["source_native"] != source_bank
        or decomposition["child_receipt"] != field_and_shape["child_selected"]
        or field_and_shape["spec"] != ref(donor_path)
    ):
        raise ValueError("historical FFM fork parent is on a different assessment protocol")

    def unpack(role):
        score_rows = field_and_shape["per_condition_scores"][role]
        field_rows = field_and_shape["per_condition_fields"][role]
        return compact_rows(
            [
                {
                    "scores": scores,
                    "fields": fields,
                    "expanded_scale": {
                        "score": scale["models"][role]["definitions"]["Complete_Expanded_Prefit"]
                    },
                }
                for scores, fields, scale in zip(
                    score_rows, field_rows, decomposition["records"], strict=True
                )
            ]
        )

    old_source = unpack("SOURCE")
    for group, values in source.items():
        for key, expected in values.items():
            np.testing.assert_allclose(old_source[group][key], expected, rtol=1e-12, atol=1e-14)
    return unpack("candidate"), bank, [ref(history_path), field_and_shape_ref, ref(decomp_path)]


def freeze_controls(_args):
    import torch

    root = assessment_root()
    output = root / "historical_controls_v1.json"
    if output.exists():
        raise FileExistsError(output)
    started, cpu = time.monotonic(), time.process_time()
    torch.set_num_threads(2)
    plan_record = CAMPAIGN / "sources" / "plan_record.json"
    plan = load(plan_record)
    donor_path = r12.common_spec(R12, "validation")
    donor = load(donor_path)
    calibration_path = (
        ROOT
        / "UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study"
        / "evidence/monitor_alert_calibration.csv"
    )
    with calibration_path.open(newline="") as input_file:
        calibration = list(csv.DictReader(input_file))
    if [int(row["frame"]) for row in calibration] != list(range(0, 8000, 10)):
        raise ValueError("systematic TRAIN alert calibration identities differ")
    for monitor, cut in ALERT_CUTS.items():
        observed = np.quantile([float(row[monitor]) for row in calibration], 0.75)
        np.testing.assert_allclose(observed, cut, rtol=1e-13, atol=1e-15)

    arms = {}
    for model, (parent_epoch, _, final_epoch) in AGES.items():
        roles = {"fork_parent": parent_epoch, "equal_age_control": final_epoch}
        if model == "senseiver":
            roles["age_2000_research_candidate"] = 2000
        checkpoints = {}
        for role, epoch in roles.items():
            entry = next(
                (
                    row
                    for row in plan["endpoints"]
                    if f"/{NAMES[model]}_" in row["entry"] and row["epoch"] == epoch
                ),
                None,
            )
            path = (
                CASE / entry["checkpoint"]
                if entry is not None
                else CASE / "02_Posttrained/Senseiver_MemberMSE03_Round12_Epoch2000/checkpoint.pt"
            )
            checkpoints[role] = ref(path)
            if entry is not None and checkpoints[role]["sha256"] != entry["sha256"]:
                raise ValueError(f"literal historical checkpoint changed: {path}")
        own_source, equal_age, src_bank, age_bank, src_checkpoint, age_refs = r12_records(
            model, final_epoch, checkpoints["equal_age_control"]["sha256"]
        )
        checked(src_checkpoint)
        endpoints = {"SOURCE": own_source, "equal_age_control": equal_age}
        banks = {"SOURCE": src_bank, "equal_age_control": age_bank}
        evidence = {"equal_age_control": age_refs}
        if model == "ffm":
            parent, parent_bank, parent_refs = ffm_parent_records(
                donor_path, own_source, src_bank, checkpoints["fork_parent"]["sha256"]
            )
        else:
            old_source, parent, parent_source, parent_bank, _, parent_refs = r12_records(
                model, parent_epoch, checkpoints["fork_parent"]["sha256"]
            )
            if old_source != own_source or parent_source != src_bank:
                raise ValueError("Senseiver fork parent SOURCE differs")
            latest_source, latest, latest_bank_source, latest_bank, _, latest_refs = r12_records(
                model,
                roles["age_2000_research_candidate"],
                checkpoints["age_2000_research_candidate"]["sha256"],
            )
            if latest_source != own_source or latest_bank_source != src_bank:
                raise ValueError("Senseiver age-2000 research candidate SOURCE differs")
            endpoints["age_2000_research_candidate"] = latest
            banks["age_2000_research_candidate"] = latest_bank
            evidence["age_2000_research_candidate"] = latest_refs
        endpoints["fork_parent"], banks["fork_parent"] = parent, parent_bank
        evidence["fork_parent"] = parent_refs
        baseline = r12_attempt(model, 0) / "baseline" / "baseline.json"
        baseline_doc = load(baseline)
        if (
            baseline_doc["banks"]["native"] != src_bank
            or baseline_doc["source_checkpoint"] != src_checkpoint
        ):
            raise ValueError("the cached baseline does not bind the historical own SOURCE")
        catalog_source = (
            CASE
            / "01_Pretrained"
            / (
                "Senseiver_PosttrainingSource_Epoch4930"
                if model == "senseiver"
                else "FFM_Coverage_EMA_Epoch5000"
            )
            / "checkpoint.pt"
        )
        catalog_identity = ref(catalog_source)
        if catalog_identity["sha256"] != src_checkpoint["sha256"]:
            raise ValueError("historical SOURCE is not the cataloged native endpoint")
        arms[model] = {
            "members": r12.MEMBERS[model],
            "epochs": {"SOURCE": 0, **roles},
            "checkpoints": {"SOURCE": src_checkpoint, **checkpoints},
            "source_catalog_checkpoint": catalog_identity,
            "source_baseline": ref(baseline),
            "native_banks": banks,
            "evidence": evidence,
            "per_condition": endpoints,
            "physical_monitors": physical_records(banks, r12.MEMBERS[model]),
        }
    normalizers = load(checked(donor["assessment_contract"]))["normalizers"]
    output.parent.mkdir(parents=True, exist_ok=True)
    write(
        output,
        {
            "schema": "theory_repair_round1_historical_controls_v1",
            "status": "completed",
            "split": "validation",
            "test_locked": True,
            "sample_ids": VALIDATION_IDS,
            "field_order": FIELD_ORDER,
            "physical_mask": donor["physical_mask"],
            "panel": donor["panel"],
            "observer_spec": ref(donor_path),
            "frozen_score_units": normalizers,
            "plan_record": ref(plan_record),
            "temperature_cut": TEMPERATURE_CUT,
            "alert_cuts": ALERT_CUTS,
            "train_alert_calibration": ref(calibration_path),
            "arms": arms,
            "wall_seconds": time.monotonic() - started,
            "cpu_seconds": time.process_time() - cpu,
        },
    )
    print(output, flush=True)


def prepare(args):
    root = assessment_root()
    permitted = AGES[args.model][1:]
    if args.epoch not in permitted:
        raise ValueError(f"child assessment ages are {permitted}")
    args.split = "validation"
    args.source_baseline = r12_attempt(args.model, 0) / "baseline" / "baseline.json"
    run = args.run.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    if not (run / "resolved_config.yaml").is_file() or checkpoint.parent != run / "checkpoints":
        raise ValueError("supply the child run and a checkpoint from that run")
    if (CAMPAIGN.resolve(strict=True) / "runs" / "formal") not in run.parents:
        raise ValueError("child must belong to a Round 1 formal run")
    plan = r12.prepare_endpoint(
        args,
        assessment_root=root,
        donor_path=r12.common_spec(R12, "validation"),
        permitted_epochs=(args.epoch,),
        bind_config=True,
    )
    write(
        args.output / "round1_binding.json",
        {
            "plan": ref(args.output / "plan.json"),
            "training_checkpoint": {
                "path": str(checkpoint),
                "sha256": plan["checkpoint"]["sha256"],
            },
            "training_run": str(run),
            "model": args.model,
            "epoch": args.epoch,
            "additional_epochs": args.epoch - AGES[args.model][0],
        },
    )


def read_binding(attempt):
    attempt = attempt.resolve(strict=True)
    if assessment_root() not in attempt.parents:
        raise ValueError("assessment attempt must belong to Round 1 DATA2")
    binding = load(attempt / "round1_binding.json")
    if binding["plan"] != ref(attempt / "plan.json"):
        raise ValueError("child binding and immutable assessment plan differ")
    return binding


def generate(args):
    read_binding(args.attempt)
    r12.generate(args, lease_token_env=LEASE_ENV)


def differences(start, end, blocks, *, unit=1.0):
    """Mean/paired block effects, with ten individual chronological differences."""
    delta = (np.asarray(end) - np.asarray(start)) / unit
    return {
        "delta": delta.mean(axis=0).tolist(),
        "ten_block_interval_95": np.quantile(
            delta[blocks].mean(axis=1), [0.025, 0.975], axis=0
        ).tolist(),
        "ten_block_deltas": delta.reshape(10, 10, *delta.shape[1:]).mean(axis=1).tolist(),
    }


def compare_endpoints(source, comparator, child, normalizers, blocks):
    comparison = {"coherence": {}, "fields": {}}
    for key, previous in comparator["coherence"].items():
        current = child["coherence"][key]
        unit = normalizers["scale" if key == "scale_complete_expanded" else key]
        source_score = float(np.mean(source["coherence"][key]))
        comparison["coherence"][key] = {
            "comparator_mean": float(np.mean(previous)),
            "child_mean": float(np.mean(current)),
            "child_change_percent_vs_source": 100 * (float(np.mean(current)) / source_score - 1),
            "source_score": source_score,
            "paired_delta_frozen_units": differences(previous, current, blocks, unit=unit),
        }
    for key, previous in comparator["fields"].items():
        current = np.asarray(child["fields"][key])
        previous = np.asarray(previous)
        source_rmse = np.sqrt(np.asarray(source["fields"][key]).mean(axis=0))
        comparator_rmse = np.sqrt(previous.mean(axis=0))
        child_rmse = np.sqrt(current.mean(axis=0))
        paired_bootstrap = np.sqrt(current[blocks].mean(axis=1)) - np.sqrt(
            previous[blocks].mean(axis=1)
        )
        comparison["fields"][key] = {
            "source_root_mean": source_rmse.tolist(),
            "comparator_root_mean": comparator_rmse.tolist(),
            "child_root_mean": child_rmse.tolist(),
            "child_ratio_to_source": (child_rmse / source_rmse).tolist(),
            "child_minus_comparator": (child_rmse - comparator_rmse).tolist(),
            "ten_block_interval_95": np.quantile(paired_bootstrap, [0.025, 0.975], axis=0).tolist(),
        }
    return comparison


def compare_monitors(previous, current):
    # Preserve the registered premise-study paired monitor resampling.
    draws = np.random.default_rng(20261210).integers(0, 10, size=(10000, 10))
    blocks = np.arange(100).reshape(10, 10)[draws].reshape(10000, 100)
    result = {}
    for key, cut in ALERT_CUTS.items():

        def get(rows, column, *, key=key):
            return np.asarray([row[key][column] for row in rows])

        truth = get(previous, "reference")
        np.testing.assert_array_equal(truth, get(current, "reference"))
        old, new = get(previous, "prediction"), get(current, "prediction")
        old_error, new_error = np.abs(old - truth), np.abs(new - truth)
        actual = truth > cut
        old_alert, new_alert = old > cut, new > cut
        was_correct, is_correct = old_alert == actual, new_alert == actual

        def counts(alert, actual):
            return {
                "TP": int((alert & actual).sum()),
                "FP": int((alert & ~actual).sum()),
                "FN": int((~alert & actual).sum()),
                "TN": int((~alert & ~actual).sum()),
            }

        result[key] = {
            "unit": MONITOR_UNITS[key],
            "alert_cut": cut,
            "comparator_mae": float(old_error.mean()),
            "child_mae": float(new_error.mean()),
            "mae_change_percent": float(100 * (new_error.mean() / old_error.mean() - 1)),
            "mae_change": differences(old_error, new_error, blocks),
            "comparator_alerts": counts(old_alert, actual),
            "child_alerts": counts(new_alert, actual),
            "alert_accuracy_change": differences(
                was_correct.astype(float), is_correct.astype(float), blocks
            ),
            "corrected_sample_ids": [
                sid
                for sid, flag in zip(VALIDATION_IDS, is_correct & ~was_correct, strict=True)
                if flag
            ],
            "newly_wrong_sample_ids": [
                sid
                for sid, flag in zip(VALIDATION_IDS, was_correct & ~is_correct, strict=True)
                if flag
            ],
        }
    return result


def score(args):
    import torch

    started, cpu = time.monotonic(), time.process_time()
    attempt = args.attempt.resolve(strict=True)
    binding = read_binding(attempt)
    root = assessment_root()
    output = args.output.resolve() if args.output else attempt / "score"
    if attempt not in output.parents:
        raise ValueError("score output must be within its own assessment attempt")
    controls_path = root / "historical_controls_v1.json"
    controls = load(controls_path)
    arm = controls["arms"][binding["model"]]
    r12.score(args, output=output)
    assessment_path = output / "assessment.json"
    assessment = load(assessment_path)
    if (
        assessment["sample_ids"] != VALIDATION_IDS
        or assessment["field_order"] != FIELD_ORDER
        or assessment["model"] != binding["model"]
        or assessment["epoch"] != binding["epoch"]
        or assessment["source_baseline"] != arm["source_baseline"]
        or assessment["source_banks"]["native"] != arm["native_banks"]["SOURCE"]
    ):
        raise ValueError("child and historical comparisons differ in panel or own SOURCE")
    child = compact_rows(assessment["per_condition"]["child"])
    own_source = arm["per_condition"]["SOURCE"]
    if compact_rows(assessment["per_condition"]["SOURCE"]) != own_source:
        raise ValueError("child scorer did not reuse the frozen SOURCE scores")
    _, blocks = sample_indices()
    roles = ["SOURCE", "fork_parent"]
    if binding["additional_epochs"] == 500:
        roles.append("equal_age_control")
        if binding["model"] == "senseiver":
            roles.append("age_2000_research_candidate")
    torch.set_num_threads(args.threads)
    monitors = physical_records({"child": assessment["child_banks"]["native"]}, arm["members"])[
        "child"
    ]
    summary = assessment["summary"]
    source_scale_change = 100 * (
        summary["coherence"]["scale_complete_expanded"]["child"]
        / summary["coherence"]["scale_complete_expanded"]["source"]
        - 1
    )
    field_guard = summary["fields"]["pooled_member_rmse_ratio"]["all_fields_pass"]
    criteria = {
        "all_field_guards_pass": field_guard,
        "complete_scale_change_percent": source_scale_change,
        "shape_gain_over_source": summary["coherence"]["shape"]["child"]
        < summary["coherence"]["shape"]["source"],
    }
    if binding["model"] == "ffm":
        criteria["scale_target_pass"] = source_scale_change <= 3.79
    else:
        criteria["scale_target_pass"] = source_scale_change < 0
    write(
        output / "round1_summary.json",
        {
            "schema": "theory_repair_round1_child_assessment_v1",
            "status": "completed",
            "split": "validation",
            "test_locked": True,
            "selection_use": "development",
            "assessment": ref(assessment_path),
            "controls": ref(controls_path),
            "binding": binding,
            "criteria": criteria,
            "endpoint_comparisons": {
                role: compare_endpoints(
                    own_source,
                    arm["per_condition"][role],
                    child,
                    controls["frozen_score_units"],
                    blocks,
                )
                for role in roles
            },
            "monitor_comparisons": {
                role: compare_monitors(arm["physical_monitors"][role], monitors) for role in roles
            },
            "per_condition_child_monitors": monitors,
            "wall_seconds": time.monotonic() - started,
            "cpu_seconds": time.process_time() - cpu,
        },
    )
    print(output / "round1_summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("controls")
    cmd = commands.add_parser("prepare")
    cmd.add_argument("--model", choices=tuple(AGES), required=True)
    cmd.add_argument("--epoch", type=int, required=True)
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd = commands.add_parser("generate")
    cmd.add_argument("--attempt", type=Path, required=True)
    cmd.add_argument("--device", required=True)
    cmd = commands.add_parser("score")
    cmd.add_argument("--attempt", type=Path, required=True)
    cmd.add_argument("--threads", type=int, default=2)
    cmd.add_argument(
        "--output", type=Path, help="fresh score directory within this assessment attempt"
    )
    args = parser.parse_args()
    {"controls": freeze_controls, "prepare": prepare, "generate": generate, "score": score}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
