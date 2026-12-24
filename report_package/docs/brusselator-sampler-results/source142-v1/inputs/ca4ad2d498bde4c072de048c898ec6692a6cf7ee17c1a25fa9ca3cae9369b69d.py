"""Read completed ensemble evidence without training or changing source artifacts."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_family_report import freeze_validation_selection, verified_validation_rows
from scale_family_run import candidate_grid
from scale_smoothing_cohort import verified_structure_rows


def collect_ensemble_rows(runs, selection_path, *, engineering_only=False):
    """Verify shared selection, coefficients, every exposure and complete structure rows."""
    if not isinstance(engineering_only, bool):
        raise TypeError("explicit Boolean engineering flag required")
    runs, selection_path = [Path(run).resolve() for run in runs], Path(selection_path).resolve()
    evidence = json.loads(selection_path.read_text())
    selection = evidence["selection"]
    if (
        selection["status"] != "selected_on_validation_only"
        or evidence["fresh_confirmation_evaluated"] is not False
    ):
        raise ValueError("complete development-only selection required")
    selection_runs = [Path(row["run"]).resolve() for row in evidence["source_manifests"]]
    if not runs or len(set(runs)) != len(runs) or not set(selection_runs) <= set(runs):
        raise ValueError("distinct sources retaining the complete selection cohort required")
    with TemporaryDirectory(prefix="phycoflow-ensemble-report-") as temporary:
        verified = freeze_validation_selection(selection_runs, temporary, selection["b_definition"])
    if verified != evidence:
        raise ValueError("complete frozen selection evidence changed")
    selection_hash = file_sha256(selection_path)
    choices = {
        arm: selection["groups"][arm]
        for arm in ("B", "ABC")
        if selection["groups"][arm] is not None
    }
    if not choices:
        raise ValueError("no eligible B or ABC; withhold ensemble sensitivity")
    count, sizes, profile = (
        (8, [4, 8], "post_ensemble_engineering_run_v1")
        if engineering_only
        else (16, [4, 8, 16], "post_ensemble_v1")
    )
    weights = {"Data": 0, **{arm: row["weight"] for arm, row in choices.items()}}
    children = {
        "Data": {
            "arm": "Data",
            "ensemble_size": count,
            "checkpoint": f"{profile}/group{count}/Data/best.pt",
        }
    }
    children.update(
        {
            f"{arm}_g{size}": {
                "arm": arm,
                "ensemble_size": size,
                "checkpoint": f"{profile}/group{size}/{arm}_w{weights[arm]:g}/best.pt",
            }
            for arm in choices
            for size in sizes
        }
    )
    grid = candidate_grid(selection["b_definition"])
    anchors = {
        "Base": "Base/best.pt",
        "MainData": grid["Data"]["checkpoint"],
        **{f"Main{arm}": row["checkpoint"] for arm, row in choices.items()},
    }
    anchor_names = [
        anchors["Base"],
        *[
            str(Path(path).with_name(which))
            for label, path in anchors.items()
            if label != "Base"
            for which in ("best.pt", "last.pt")
        ],
    ]
    checkpoint_names = anchor_names + [
        str(Path(row["checkpoint"]).with_name(which))
        for row in children.values()
        for which in ("best.pt", "last.pt")
    ]
    donor_cfg = json.loads((selection_runs[0] / "resolved_config.json").read_text())["config"]
    donor_matrix = json.loads((selection_runs[0] / "post_family_v1/matrix.json").read_text())
    package = PROJECT / "src/phycoflow_reconstruction"
    protocol_doc = PROJECT.parents[1] / "docs/kolmogorov-ensemble-protocol.md"
    runtime_paths = {
        Path(__file__).with_name("scale_ensemble_run.py").resolve(),
        protocol_doc,
        *(
            Path(__file__).with_name(name).resolve()
            for name in set(donor_matrix["source_files"])
            | {
                "scale_ensemble.py",
                "canonical_benchmark.py",
                "scale_family_report.py",
                "scale_family_selection.py",
                "analyze_canonical.py",
                "scale_structure_evaluate.py",
                "scale_smoothing_cohort.py",
                "structure_controls.py",
                "scale_metrics.py",
                "physical_metrics.py",
                "scale_evaluate.py",
            }
        ),
    }
    runtime_paths.update((package / "coherence").rglob("*.py"))
    runtime_paths.update(
        package / name
        for name in (
            "contracts.py",
            "data/normalization.py",
            "data/observations.py",
            "models/generative/diffusion_pde.py",
        )
    )
    runtime_hashes = {str(path): file_sha256(path) for path in sorted(runtime_paths)}
    reporting_paths = {
        Path(__file__).resolve(),
        *(
            Path(__file__).with_name(name).resolve()
            for name in (
                "scale_ensemble_report.py",
                "scale_report.py",
                "confirmation_statistics.py",
            )
        ),
    }
    source_hashes = {
        **runtime_hashes,
        **{str(path): file_sha256(path) for path in sorted(reporting_paths)},
    }
    sources, seeds = [], []
    for run in runs:
        resolved_path = run / "resolved_config.json"
        resolved = json.loads(resolved_path.read_text())
        cfg = resolved["config"]
        seeds.append(cfg["seed"])
        if {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}} != {
            k: v for k, v in donor_cfg.items() if k not in {"seed", "cpu_storage"}
        }:
            raise ValueError("same scientific configuration required")
        source_hash = file_sha256(run / "Base/best.pt")
        matrix_path = run / "post_family_v1/matrix.json"
        matrix = json.loads(matrix_path.read_text())
        if matrix != {
            **donor_matrix,
            "source_hash": source_hash,
            "config_hash": resolved["config_hash"],
        }:
            raise ValueError("same frozen family matrix and matching source required")
        dataset = PROJECT / cfg["dataset"]
        stat = dataset.stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            resolved["dataset_size"],
            resolved["dataset_mtime_ns"],
        ):
            raise ValueError("source dataset identity changed")
        with h5py.File(dataset, "r") as handle:
            train_ids = handle["splits/train"][:]
            frame_count = handle["fields"].shape[1]
            n, m = json.loads(handle.attrs["grid_shape"])
            if not handle.attrs.get("complete", False) or n != m:
                raise ValueError("completed square DNS required")
        if count > len(train_ids):
            raise ValueError("sufficient distinct training trajectories required")
        donor = run / "post_family_v1/coherence"
        donor_paths = [donor / "protocol.json", donor / "calibration.json"]
        donor_protocol, donor_calibration = [json.loads(path.read_text()) for path in donor_paths]
        donor_hashes = {str(path): file_sha256(path) for path in donor_paths}
        scales = donor_calibration["scales"]
        if (
            set(scales) != {"A", "B", "C"}
            or any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in scales.values())
            or not donor_calibration["training_trajectory_ids"]
            or not set(donor_calibration["training_trajectory_ids"]) <= set(map(int, train_ids))
        ):
            raise ValueError("positive finite training-only donor calibration required")
        if (
            donor_calibration["source_hash"] != source_hash
            or donor_calibration["post_hash"]
            != hashlib.sha256(json.dumps(donor_protocol, sort_keys=True).encode()).hexdigest()
        ):
            raise ValueError("donor calibration/source/protocol mismatch")
        _, anchor_provenance, _ = verified_validation_rows([run], anchor_names)
        destination = run / profile
        manifest_path = destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        expected = {
            "status": "fixed_before_ensemble_updates",
            "selection_path": manifest["selection_path"],
            "selection_sha256": selection_hash,
            "selection_seeds": selection["seeds"],
            "seed": cfg["seed"],
            "engineering_only": engineering_only,
            "optimizer_batch_size": count,
            "ensemble_sizes": sizes,
            "steps": cfg["post_steps"],
            "examples_per_child": count * cfg["post_steps"],
            "weights": weights,
            "selected_candidates": choices,
            "children": children,
            "anchors": anchor_provenance,
            "source_hash": source_hash,
            "matrix_sha256": file_sha256(matrix_path),
            "resolved_config_sha256": file_sha256(resolved_path),
            "donor_calibration_sha256": file_sha256(donor_paths[1]),
            "donor_protocol_sha256": file_sha256(donor_paths[0]),
            "source_files": runtime_hashes,
            "primary_checkpoint": "last.pt",
            "secondary_checkpoint": "best.pt",
            "fresh_confirmation_evaluated": False,
        }
        if manifest != expected:
            raise ValueError("ensemble manifest/weights/exposure/runtime mismatch")
        implementation = file_sha256(Path(__file__).with_name("scale_ensemble.py"))
        for size in sizes:
            group = destination / f"group{size}"
            protocol = json.loads((group / "protocol.json").read_text())
            expected_protocol = {
                **donor_protocol,
                "settings": {
                    **donor_protocol["settings"],
                    "ensemble_sensitivity": {
                        "ensemble_size": size,
                        "optimizer_batch_size": count,
                        "microbatch_size": 4,
                        "weights": weights,
                        "donor_hashes": donor_hashes,
                        "implementation_sha256": implementation,
                        "calibration": "unchanged batch-four donor scales; no ensemble-specific retuning",
                        "primary_checkpoint": "last.pt",
                        "checkpoint_microbatches": True,
                    },
                },
            }
            if protocol != expected_protocol or protocol["settings"]["steps"] != cfg["post_steps"]:
                raise ValueError("ensemble grouping/forward protocol changed")
            post_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
            calibration = json.loads((group / "calibration.json").read_text())
            if calibration != {
                **donor_calibration,
                "post_hash": post_hash,
                "policy": "copied training-only batch-four scales; no ensemble recalibration",
            }:
                raise ValueError("ensemble calibration changed")
            for child in (child for child in children.values() if child["ensemble_size"] == size):
                path = run / child["checkpoint"]
                completion = json.loads(path.with_name("complete.json").read_text())
                expected_completion = {
                    "post_hash": post_hash,
                    "source_hash": source_hash,
                    "arm": child["arm"],
                    "weight": weights[child["arm"]],
                    "steps": cfg["post_steps"],
                    "optimizer_batch_size": count,
                    "ensemble_size": size,
                    "examples_seen": count * cfg["post_steps"],
                }
                if any(completion[key] != value for key, value in expected_completion.items()):
                    raise ValueError("ensemble completion/exposure/source mismatch")
                history_path = path.with_name("history.json")
                history = json.loads(history_path.read_text())
                if len(history) != cfg["post_steps"]:
                    raise ValueError("complete per-update exposure history required")
                for step, row in enumerate(history):
                    rng = np.random.default_rng(cfg["seed"] + 200000 + step)
                    ids = rng.choice(train_ids, count, replace=False)
                    frames = rng.integers(1, frame_count - 1, size=count)
                    sample_ids = [
                        f"trajectory_{int(i)}:{int(frame)}" for i, frame in zip(ids, frames)
                    ]
                    if (
                        row["step"] != step + 1
                        or row["examples_seen"] != (step + 1) * count
                        or row["sample_ids"] != sample_ids
                    ):
                        raise ValueError(
                            "ensemble history violates paired sample/exposure contract"
                        )
        block, provenance, cells = verified_structure_rows(
            [run], dict.fromkeys(checkpoint_names, False)
        )
        record_path = destination / "validation.json"
        record = json.loads(record_path.read_text())
        expected_record = {
            "manifest_sha256": file_sha256(manifest_path),
            "checkpoints": checkpoint_names,
            "rows": block,
            "provenance": provenance,
            "expected_cells": [list(cell) for cell in sorted(cells)],
            "engineering_only": engineering_only,
            "fresh_confirmation_evaluated": False,
            "interpretation": "Development-only ensemble sensitivity, not weight selection or a claim gate",
        }
        if record != expected_record:
            raise ValueError("completed ensemble validation evidence changed")
        sources.append(
            {
                "run": str(run),
                "manifest_sha256": file_sha256(manifest_path),
                "validation_sha256": file_sha256(record_path),
                "manifest": manifest,
                "reference_grid": n,
                "history_hashes": {
                    name: file_sha256((run / child["checkpoint"]).with_name("history.json"))
                    for name, child in children.items()
                },
            }
        )
    if not engineering_only and (
        sorted(seeds) != [142, 143, 144, 145, 146]
        or selection["seeds"] != [142, 143, 144]
        or selection["b_definition"] != "full_complex_p0_b1"
        or donor_cfg["post_steps"] != 200
        or any(row["reference_grid"] != 256 for row in sources)
    ):
        raise ValueError("complete declared five-source 256-grid ensemble required")
    rows, provenance, cells = verified_structure_rows(runs, dict.fromkeys(checkpoint_names, False))
    if not engineering_only and len(cells) != 960:
        raise ValueError("complete production validation cells required")
    if file_sha256(selection_path) != selection_hash or any(
        file_sha256(Path(path)) != digest for path, digest in source_hashes.items()
    ):
        raise ValueError("source or shared selection changed during collection")
    design = {
        "children": children,
        "anchors": anchors,
        "steps": donor_cfg["post_steps"],
        "optimizer_batch_size": count,
        "ensemble_sizes": sizes,
        "main_optimizer_batch_size": donor_cfg["batch_size"],
        "weights": weights,
    }
    receipt = {
        "selection_path": str(selection_path),
        "selection_sha256": selection_hash,
        "selection": selection,
        "sources": sources,
        "validation_provenance": provenance,
        "source_files": source_hashes,
        "engineering_only": engineering_only,
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
    }
    return rows, design, cells, receipt


if __name__ == "__main__":
    import argparse

    import torch
    from scale_ensemble_report import render_ensemble_report, summarize_ensemble

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--selection-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows, design, cells, evidence = collect_ensemble_rows(args.runs, args.selection_path)
    summary = summarize_ensemble(
        rows, design, expected_cells=cells, selection_seeds=evidence["selection"]["seeds"]
    )
    render_ensemble_report(summary, args.output)
    write_json(args.output / "verified_evidence.json", evidence)
    write_json(args.output / "validation_rows.json", rows)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("source_seeds", "rows_per_checkpoint", "examples_per_sensitivity_child")
            }
        )
    )
