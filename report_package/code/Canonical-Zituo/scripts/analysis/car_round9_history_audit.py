#!/usr/bin/env python3
"""Audit immutable R8 plotted risk, LR and PI records without model evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(previous, output):
    import numpy as np
    import yaml

    output.mkdir(parents=True, exist_ok=False)
    summary = {"schema": "car_round9_history_audit_v1", "test_locked": True,
        "scope": "immutable R8 records only; no inference, gradients, optimizer updates or new validation access",
        "plotted_risk": "Arithmetic mean of the five model-normalized physical member-MSE estimates from Q4096 plus fresh C512, averaged over the 12 changing online batches per epoch; it is not a fixed-panel SOURCE ratio or a native training loss.",
        "coherence_sum": "Reporting sum only; ConFIG supplies a parameter direction without a scalar objective.",
        "arms": {}}
    started = time.time()
    for shape in ("BaseShape", "SpatialShape"):
        name = f"MemberMSE_{shape}"
        receipt = json.loads((previous / f"operations/{name}_Review100_v1.json").read_text())
        run = Path(receipt["run_dir"])
        cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
        histories = rows(run / "logs/history.jsonl")
        actions = rows(run / "logs/epoch_calibrated_pi_updates.jsonl")
        warmup = rows(run / "metrics/lr_warmup_updates.jsonl")
        fields = cfg["dataset"]["field_names"]
        pi = cfg["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]
        delta = 1 / pi["steps_per_epoch"]
        nu = math.exp(-delta / pi["tau_epochs"])
        ki, kp = pi["gamma"] * .0012, pi["gamma"] * .0012 * pi["horizon_epochs"]
        first = histories[0]
        reference = np.array([first["field_reference_risk"][field] for field in fields])
        bound = np.array([first["field_upper_bound"][field] for field in fields])
        # The R8 member-MSE reference uses its positive SOURCE risk as scale.
        z = (reference - bound) / reference
        multiplier = np.zeros(len(fields))
        max_z_error = max_multiplier_error = 0.
        for action in actions:
            error = np.array([action["field_violation"][field] for field in fields])
            new_z = nu * z + (1-nu) * error
            multiplier = np.maximum(0., multiplier + ki*delta*error + kp*(new_z-z))
            max_z_error = max(max_z_error, float(np.max(np.abs(new_z-action["z_after"]))))
            max_multiplier_error = max(max_multiplier_error,
                float(np.max(np.abs(multiplier-action["multipliers_after"]))))
            z = new_z
        if max_z_error > 1e-12 or max_multiplier_error > 1e-12:
            raise ValueError("saved PI recursion does not reproduce its action journal")
        records = []
        for item in histories:
            epoch_actions = actions[(int(item["epoch"])-1)*pi["steps_per_epoch"]:int(item["epoch"])*pi["steps_per_epoch"]]
            record = {"epoch": item["epoch"], "plotted_data_loss": item["data_loss"],
                "endpoint_data_loss": item["endpoint_data_loss"], "learning_rate": item["optimizer_lr"],
                "coherence_direction_norm": item["coherence_direction_norm"],
                "weighted_field_direction_norm": item["constraint_gradient_norm"],
                "clipping": item["gradient_clip_coefficient"]}
            for index, field in enumerate(fields):
                # Structured epoch-history mappings keep the final action;
                # scalar data_loss is an epoch mean. Reconstruct matching
                # per-action risks from the complete signed PI journal.
                risk = float(np.mean([action["field_violation"][field]*reference[index]+bound[index]
                                      for action in epoch_actions]))
                record[f"{field}_online_source_ratio"] = risk/reference[index]
                record[f"{field}_online_final_excess"] = (risk-bound[index])/reference[index]
            records.append(record)
        with (output/f"{name}_online_history.csv").open("x", newline="") as stream:
            writer=csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        equality_error = max(abs(item["data_loss"] - sum(record[f"{field}_online_source_ratio"]*reference[index]
            for index,field in enumerate(fields))/len(fields))
            for item,record in zip(histories,records,strict=True))
        summary["arms"][name] = {"run": str(run), "epochs": len(histories), "accepted_actions": len(actions),
            "lr_warmup_epochs": cfg["optimization"]["lr_warmup"]["epochs"],
            "lr_first": warmup[0]["optimizer_lr"], "lr_last_warmup": warmup[-1]["optimizer_lr"],
            "max_plotted_risk_mean_error": equality_error,
            "structured_history_semantics": "Nested field mappings retain the last action; epoch means here are reconstructed from every signed action violation. Scalar history quantities are epoch means.",
            "pi": {"gamma": pi["gamma"], "integral_gain": ki, "proportional_gain": kp,
                "tau_epochs": pi["tau_epochs"], "z_replay_max_abs_error": max_z_error,
                "multiplier_replay_max_abs_error": max_multiplier_error,
                "first_feedback_action": next((row["step"] for row in actions if any(x>0 for x in row["multipliers_after"])),None)},
            "epoch_windows": {f"{lo}_{hi}":{
                field:{"mean_online_source_ratio": float(np.mean([r[f"{field}_online_source_ratio"] for r in records[lo-1:hi]])),
                    "mean_online_final_excess": float(np.mean([r[f"{field}_online_final_excess"] for r in records[lo-1:hi]]))}
                for field in fields} for lo,hi in ((1,10),(41,50),(91,100))},
            "optimizer_windows": {f"{lo}_{hi}": {
                **{key: float(np.mean([row[key] for row in histories[lo-1:hi]]))
                   for key in ("coherence_direction_norm", "constraint_gradient_norm",
                       "combined_direction_norm", "gradient_clip_coefficient",
                       "action_displacement_norm", "optimizer_lr",
                       "family_gradient_evaluations", "constraint_gradient_evaluations")},
                "mean_field_to_coherence_norm_ratio": float(np.mean([
                    row["constraint_gradient_norm"] / row["coherence_direction_norm"]
                    for row in histories[lo-1:hi]])),
            } for lo, hi in ((1,10),(41,50),(91,100))},
            "retained_ages": sorted(int(path.stem.split('_')[1]) for path in (run/'checkpoints').glob('epoch_*.pt')),
            "early_components": "PH/location unavailable in historical records; not interpolated"}
    summary.update(wall_seconds=time.time()-started)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(output/"summary.json")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    audit(args.previous,args.output)
