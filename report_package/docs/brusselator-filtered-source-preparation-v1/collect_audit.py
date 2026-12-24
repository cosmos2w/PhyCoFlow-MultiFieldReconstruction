"""Authenticate the complete training-only audit and export all diagnostics."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from summarize import NAMES, summarize_rows

PLAN_SHA = "eabc1b7a07482c8e90855767893eb1688309ed5f1af92678025ba363d46120ab"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def collect(source, expected_sha):
    status = json.loads((source / "status.json").read_text())
    if (
        status.get("complete") is not True
        or status.get("state") != "complete"
        or status.get("completed_rows") != 6
    ):
        raise ValueError("require the complete six-row audit before collection")
    if (
        sha(source / "analysis.json") != expected_sha
        or json.loads((source / "analysis.sha256.json").read_text())["sha256"]
        != expected_sha
    ):
        raise ValueError("completed audit changed")
    if sha(source / "plan.json") != PLAN_SHA:
        raise ValueError("fixed audit plan changed")
    plan = json.loads((source / "plan.json").read_text())
    audit = json.loads((source / "analysis.json").read_text())
    if (
        audit.get("complete") is not True
        or audit["plan_sha256"] != PLAN_SHA
        or audit["source_model_modified"] is not False
        or audit["gradient_updates"] != 0
        or audit["device"] != "cpu"
    ):
        raise ValueError("audit execution contract changed")
    for path, digest in plan["files"].items():
        actual = (
            source / audit["input_copies"][path]
            if path in audit["input_copies"]
            else Path(path)
        )
        if sha(actual) != digest:
            raise ValueError("audit provenance changed: " + path)

    def archived(path):
        return json.loads((source / audit["input_copies"][path]).read_text())

    resolved = archived(plan["resolved_config"])
    if (
        audit["dataset_sha256"] != resolved["dataset_sha256"]
        or audit["normalizer_sha256"] != resolved["normalizer"]
    ):
        raise ValueError("data or normalization identity differs")
    config = archived(plan["source_config"])
    with h5py.File(config["data"]["path"], "r") as dataset:
        training = list(map(int, dataset["splits/train"][:]))
        identifiers = list(map(str, dataset["trajectory_id"][:]))
        nt = dataset["time"].size
    if (
        training != audit["training_split_indices"]
        or training != resolved["splits"]["train"]
    ):
        raise ValueError("training split changed")
    for row in audit["rows"]:
        rng = np.random.default_rng(row["batch_seed"])
        indices = rng.choice(training, 4, replace=False).tolist()
        frames = rng.integers(1, nt - 1, 4).tolist()
        ids = [f"{identifiers[i]}:{f}" for i, f in zip(indices, frames, strict=True)]
        if (
            row["training_indices"] != indices
            or row["frames"] != frames
            or row["sample_ids"] != ids
            or row["noise_seed"] != row["batch_seed"] + 100000
            or row["max_sensor_error"] != 0
        ):
            raise ValueError("paired training cohort or sensors changed")
        label = "filtered" if row["filtered"] else "raw"
        if (
            row["grid"] != (32 if row["filtered"] else None)
            or json.loads(
                (source / f"row-{row['batch_seed']}-{label}.json").read_text()
            )
            != row
        ):
            raise ValueError("saved row or filter definition changed")
    summary = summarize_rows(audit["rows"])
    for seed in plan["batch_seeds"]:
        pair = [row for row in audit["rows"] if row["batch_seed"] == seed]
        if pair[0]["native_retention_loss"] != pair[1]["native_retention_loss"]:
            raise ValueError("native retention draws are not paired")

    # Independent matrix arithmetic checks the scalar pair-sum implementation.
    reconciled = 0
    for item in summary["combinations"]:
        if not item["available"]:
            continue
        row = next(
            r
            for r in audit["rows"]
            if r["batch_seed"] == item["batch_seed"]
            and r["filtered"] == (item["variant"] == "filtered")
        )
        norms = np.array([row["norms"][name] for name in NAMES])
        gram = np.array(
            [
                [
                    0.0 if row["cosines"][a][b] is None else row["cosines"][a][b]
                    for b in NAMES
                ]
                for a in NAMES
            ]
        ) * np.outer(norms, norms)
        group = item["combination"].split("+")
        weights = np.array(
            [
                summary[item["variant"]]["diagnostic_scales"][name] / len(group)
                if name in group
                else 0.0
                for name in NAMES
            ]
        )
        square = float(weights @ gram @ weights)
        scale = float(np.abs(weights) @ np.abs(gram) @ np.abs(weights))
        if abs(item["norm"] ** 2 - square) > 1e-10 * max(scale, 1e-30):
            raise ValueError("combination norm does not reconcile")
        separate = float(weights @ norms)
        if item["cancellation_ratio"] is not None and not np.isclose(
            item["cancellation_ratio"] * separate, item["norm"], rtol=1e-10, atol=1e-25
        ):
            raise ValueError("cancellation ratio does not reconcile")
        for name, cosine in item["cosines"].items():
            if cosine is not None:
                expected_dot = float(weights @ gram[:, NAMES.index(name)])
                reported_dot = cosine * item["norm"] * row["norms"][name]
                if abs(expected_dot - reported_dot) > 1e-10 * max(
                    abs(expected_dot), item["norm"] * row["norms"][name], 1e-30
                ):
                    raise ValueError("combination direction does not reconcile")
        reconciled += 1
    return audit, plan, summary, reconciled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit, plan, summary, reconciled = collect(args.source, args.audit_sha256)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(args.source / "inputs", args.output / "inputs")
    for name in ("analysis.json", "analysis.sha256.json", "plan.json", "status.json"):
        shutil.copyfile(args.source / name, args.output / name)
    for path in args.source.glob("row-*.json"):
        shutil.copyfile(path, args.output / path.name)
    for path in (Path(__file__), Path(__file__).with_name("summarize.py")):
        shutil.copyfile(path, args.output / path.name)
    write(args.output / "summary.json", summary)
    with (args.output / "objectives.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["filtered", "batch_seed", "objective", "loss", "gradient_norm"]
        )
        for row in audit["rows"]:
            for name in NAMES:
                writer.writerow(
                    [
                        row["filtered"],
                        row["batch_seed"],
                        name,
                        row["raw_losses"][name],
                        row["norms"][name],
                    ]
                )
    with (args.output / "pairwise.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filtered", "batch_seed", "left", "right", "cosine"])
        for row in audit["rows"]:
            for a in NAMES:
                for b in NAMES:
                    writer.writerow(
                        [row["filtered"], row["batch_seed"], a, b, row["cosines"][a][b]]
                    )
    with (args.output / "combinations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "variant",
                "batch_seed",
                "combination",
                "available",
                "reason",
                "norm",
                "cancellation_ratio",
                "MSE_cosine",
                "Data_cosine",
                "PDE_cosine",
            ]
        )
        for row in summary["combinations"]:
            writer.writerow(
                [
                    row.get(name)
                    for name in (
                        "variant",
                        "batch_seed",
                        "combination",
                        "available",
                        "reason",
                        "norm",
                        "cancellation_ratio",
                    )
                ]
                + [row.get("cosines", {}).get(name) for name in ("MSE", "Data", "PDE")]
            )
    receipt = {
        "audit_sha256": args.audit_sha256,
        "plan_sha256": PLAN_SHA,
        "authenticated_inputs": len(plan["files"]),
        "objective_records": 36,
        "pairwise_records": 216,
        "combination_records": 42,
        "available_combinations_independently_reconciled": reconciled,
        "training_rows_frames_ids_replayed": 24,
        "dataset_check": "audit/resolved digest agreement and direct split/ID/time metadata; full dataset bytes not rehashed by this collector",
        "confirmation_claim": False,
    }
    receipt["artifacts"] = {
        str(path.relative_to(args.output)): sha(path)
        for path in args.output.rglob("*")
        if path.is_file()
    }
    write(args.output / "receipt.json", receipt)
    print(
        json.dumps({"output": str(args.output), "reconciled_combinations": reconciled})
    )


if __name__ == "__main__":
    main()
