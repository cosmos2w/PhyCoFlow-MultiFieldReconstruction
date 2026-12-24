"""Run a separate matched-exposure sensitivity from verified shared validation choices."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_ensemble import EnsembleExperiment
from scale_experiment import ScaleExperiment
from scale_family_report import freeze_validation_selection, verified_validation_rows
from scale_family_run import candidate_grid
from scale_smoothing_cohort import verified_structure_rows
from scale_streaming import data_from_config
from scale_structure_evaluate import evaluate_controls

TRAINER_SHA256 = "5f1178376c22b7f744776778037aa68c1c28c84a068f6fad25a770ad824db708"
PROTOCOL_SHA256 = "9d910cce7cb7e7f44af611d4b2883c51af77c68cb1cd061c647f3c00dc3bdc72"


def _verify_training_history(post, arm, result):
    """Check every exposure against the independently reconstructed declared sampler."""
    weight = post.weights[arm]
    name = "Data" if arm == "Data" else f"{arm}_w{weight:g}"
    history = json.loads((post.output / name / "history.json").read_text())
    steps, count = post.settings["steps"], post.optimizer_batch_size
    if (
        result["steps"] != steps
        or result["examples_seen"] != steps * count
        or result["optimizer_batch_size"] != count
        or result["ensemble_size"] != post.ensemble_size
        or result["weight"] != weight
        or len(history) != steps
    ):
        raise ValueError("completed ensemble exposure/settings mismatch")
    for step, row in enumerate(history):
        rng = np.random.default_rng(post.cfg["seed"] + 200000 + step)
        ids = rng.choice(post.data.splits["train"], count, replace=False)
        frames = rng.integers(1, post.data.fields.shape[1] - 1, size=count)
        expected = [f"trajectory_{int(i)}:{int(frame)}" for i, frame in zip(ids, frames)]
        if (
            row["step"] != step + 1
            or row["examples_seen"] != (step + 1) * count
            or row["sample_ids"] != expected
        ):
            raise ValueError("ensemble update history violates paired sample/exposure contract")


def run_ensemble_suite(
    run,
    selection_path,
    *,
    max_updates=None,
    cpu_storage=False,
    evaluate_validation=False,
    engineering_design=None,
):
    """Use a complete development selection; never infer weights from fresh outcomes."""
    run, selection_path = Path(run).resolve(), Path(selection_path).resolve()
    evidence = json.loads(selection_path.read_text())
    selected = evidence["selection"]
    if (
        selected["status"] != "selected_on_validation_only"
        or evidence["fresh_confirmation_evaluated"] is not False
    ):
        raise ValueError("a complete development-only family selection is required")
    selection_hash = file_sha256(selection_path)
    protocol_path = PROJECT.parents[1] / "docs/kolmogorov-ensemble-protocol.md"
    if (
        file_sha256(Path(__file__).with_name("scale_ensemble.py")) != TRAINER_SHA256
        or file_sha256(protocol_path) != PROTOCOL_SHA256
    ):
        raise ValueError("prospective ensemble trainer/protocol changed; use a new version")
    engineering = engineering_design is not None
    if engineering:
        if engineering_design != {"optimizer_batch_size": 8, "ensemble_sizes": [4, 8]}:
            raise ValueError("only the explicit eight-example engineering fixture is supported")
        count, sizes, profile = 8, (4, 8), "post_ensemble_engineering_run_v1"
    else:
        count, sizes, profile = 16, (4, 8, 16), "post_ensemble_v1"
        if selected["seeds"] != [142, 143, 144] or selected["b_definition"] != "full_complex_p0_b1":
            raise ValueError("production ensemble requires the frozen three-source B selection")
    selection_runs = [Path(row["run"]) for row in evidence["source_manifests"]]
    with TemporaryDirectory(prefix="phycoflow-ensemble-selection-") as temporary:
        verified = freeze_validation_selection(selection_runs, temporary, selected["b_definition"])
    if verified != evidence:
        raise ValueError("selection differs from the complete verified development matrix")
    cfg = json.loads((run / "resolved_config.json").read_text())["config"]
    donor_cfg = json.loads((selection_runs[0] / "resolved_config.json").read_text())["config"]
    if {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}} != {
        k: v for k, v in donor_cfg.items() if k not in {"seed", "cpu_storage"}
    }:
        raise ValueError("ensemble source must share the selected scientific configuration")
    if not engineering and (
        cfg["seed"] not in (142, 143, 144, 145, 146)
        or any(
            cfg[key] != value
            for key, value in {
                "post_steps": 200,
                "post_lr": 1e-5,
                "batch_size": 4,
                "sampling_steps": 8,
                "evaluation_snapshots": 3,
                "evaluation_draws": 2,
            }.items()
        )
    ):
        raise ValueError("production ensemble source differs from declared budgets/sampling")
    matrix_path = run / "post_family_v1/matrix.json"
    matrix = json.loads(matrix_path.read_text())
    donor_matrix = json.loads((selection_runs[0] / "post_family_v1/matrix.json").read_text())
    if {k: v for k, v in matrix.items() if k not in {"source_hash", "config_hash"}} != {
        k: v for k, v in donor_matrix.items() if k not in {"source_hash", "config_hash"}
    }:
        raise ValueError("ensemble source must share the frozen family matrix")
    choices = {
        arm: selected["groups"][arm] for arm in ("B", "ABC") if selected["groups"][arm] is not None
    }
    destination = run / profile
    if not choices:
        record = {
            "status": "withheld_no_eligible_B_or_ABC",
            "selection_sha256": selection_hash,
            "engineering_only": engineering,
            "fresh_confirmation_evaluated": False,
        }
        path = destination / "withheld.json"
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError("withheld ensemble decision changed")
        if not path.exists():
            write_json(path, record)
        return record
    grid = candidate_grid(selected["b_definition"])
    anchor_names = ["Base/best.pt"] + [
        str(Path(grid[name]["checkpoint"]).with_name(which))
        for name in ("Data", *(row["candidate"] for row in choices.values()))
        for which in ("best.pt", "last.pt")
    ]
    _, anchors, _ = verified_validation_rows([run], anchor_names)
    weights = {"Data": 0, **{arm: row["weight"] for arm, row in choices.items()}}
    children = {
        "Data": {
            "arm": "Data",
            "ensemble_size": count,
            "checkpoint": f"{profile}/group{count}/Data/best.pt",
        }
    }
    for arm in choices:
        for size in sizes:
            children[f"{arm}_g{size}"] = {
                "arm": arm,
                "ensemble_size": size,
                "checkpoint": f"{profile}/group{size}/{arm}_w{weights[arm]:g}/best.pt",
            }
    paths = {
        Path(__file__),
        protocol_path,
        *(
            Path(__file__).with_name(name)
            for name in set(matrix["source_files"])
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
    package = PROJECT / "src/phycoflow_reconstruction"
    paths.update((package / "coherence").rglob("*.py"))
    paths.update(
        package / name
        for name in (
            "contracts.py",
            "data/normalization.py",
            "data/observations.py",
            "models/generative/diffusion_pde.py",
        )
    )
    source_files = {str(path): file_sha256(path) for path in sorted(paths)}
    calibration_path = run / "post_family_v1/coherence/calibration.json"
    identity = {
        "status": "fixed_before_ensemble_updates",
        "selection_path": str(selection_path),
        "selection_sha256": selection_hash,
        "selection_seeds": selected["seeds"],
        "seed": cfg["seed"],
        "engineering_only": engineering,
        "optimizer_batch_size": count,
        "ensemble_sizes": list(sizes),
        "steps": cfg["post_steps"],
        "examples_per_child": count * cfg["post_steps"],
        "weights": weights,
        "selected_candidates": choices,
        "children": children,
        "anchors": anchors,
        "source_hash": file_sha256(run / "Base/best.pt"),
        "matrix_sha256": file_sha256(matrix_path),
        "resolved_config_sha256": file_sha256(run / "resolved_config.json"),
        "donor_calibration_sha256": file_sha256(calibration_path),
        "donor_protocol_sha256": file_sha256(run / "post_family_v1/coherence/protocol.json"),
        "source_files": source_files,
        "primary_checkpoint": "last.pt",
        "secondary_checkpoint": "best.pt",
        "fresh_confirmation_evaluated": False,
    }
    manifest = destination / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("ensemble manifest changed; preserve existing sensitivity evidence")
    data = data_from_config({**cfg, "cpu_storage": True} if cpu_storage else cfg)
    if not engineering and data.n != 256:
        raise ValueError("production ensemble is the declared 256-grid reconstruction case")
    experiment = ScaleExperiment(cfg, data, run)
    if not manifest.exists():
        write_json(manifest, identity)
    records = {}
    for name, child in children.items():
        if file_sha256(selection_path) != selection_hash or any(
            file_sha256(Path(path)) != digest for path, digest in source_files.items()
        ):
            raise ValueError(
                "shared selection or ensemble implementation changed during sensitivity"
            )
        post = EnsembleExperiment(
            experiment,
            family_profile="post_family_v1/coherence",
            ensemble_size=child["ensemble_size"],
            optimizer_batch_size=count,
            weights=weights,
            profile=f"{profile}/group{child['ensemble_size']}",
        )
        result = post.train_child(child["arm"], max_updates=max_updates)
        records[name] = result
        print(json.dumps({"ensemble_candidate": name, **result}), flush=True)
        if result.get("complete") is False:
            return records
        _verify_training_history(post, child["arm"], result)
        del post
    if evaluate_validation:
        checkpoints = anchor_names + [
            str(Path(row["checkpoint"]).with_name(which))
            for row in children.values()
            for which in ("best.pt", "last.pt")
        ]
        del experiment, data
        evaluate_controls(
            run, checkpoints, split="validation", smoothing=False, cpu_storage=cpu_storage
        )
        rows, provenance, cells = verified_structure_rows(
            [run], {name: False for name in checkpoints}
        )
        record = {
            "manifest_sha256": file_sha256(manifest),
            "checkpoints": checkpoints,
            "rows": rows,
            "provenance": provenance,
            "expected_cells": sorted(cells),
            "engineering_only": engineering,
            "fresh_confirmation_evaluated": False,
            "interpretation": "Development-only ensemble sensitivity, not weight selection or a claim gate",
        }
        path = destination / "validation.json"
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(record)):
            raise ValueError("preserve changed ensemble validation evidence")
        if not path.exists():
            write_json(path, record)
    return records


if __name__ == "__main__":
    import argparse

    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--selection-path", type=Path, required=True)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--cpu-storage", action="store_true")
    parser.add_argument("--evaluate-validation", action="store_true")
    torch.set_num_threads(4)
    run_ensemble_suite(**vars(parser.parse_args()))
