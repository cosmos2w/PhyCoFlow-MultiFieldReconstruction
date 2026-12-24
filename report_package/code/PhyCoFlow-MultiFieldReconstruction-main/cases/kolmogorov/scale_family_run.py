"""Fixed Stage-II candidate grid; selecting B remains a separate scientific decision."""

import argparse
import json
from pathlib import Path

import torch
from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_evaluate import evaluate
from scale_experiment import ScaleExperiment
from scale_family import FamilyExperiment
from scale_mechanism import mechanism_matrix
from scale_pde_balance import component_weights
from scale_streaming import data_from_config


def candidate_grid(b_definition):
    if b_definition not in mechanism_matrix():
        raise ValueError("an explicit declared B definition is required")
    profile = "post_family_v1"
    rows = {
        "Data": {
            "regime": "coherence",
            "arm": "Data",
            "beta": 1.0,
            "weight": 0,
            "profile": f"{profile}/coherence",
            "checkpoint": f"{profile}/coherence/Data/best.pt",
        }
    }
    for arm in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
        for weight in (0.01, 0.1, 1.0):
            name = f"{arm}_w{weight:g}"
            rows[f"coherence/{name}"] = {
                "regime": "coherence",
                "arm": arm,
                "beta": 1.0,
                "weight": weight,
                "profile": f"{profile}/coherence",
                "checkpoint": f"{profile}/coherence/{name}/best.pt",
            }
    for regime in ("assisted", "static"):
        for mode in ("raw", "balanced_equal", "balanced_primary10"):
            group = f"{regime}_{mode}"
            for weight in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
                name = f"PDE_w{weight:g}"
                rows[f"{group}/{name}"] = {
                    "regime": regime,
                    "arm": "PDE",
                    "beta": 1.0,
                    "balance_mode": mode,
                    "weight": weight,
                    "profile": f"{profile}/{group}",
                    "checkpoint": f"{profile}/{group}/{name}/best.pt",
                }
    return rows


def run_suite(
    run,
    b_definition,
    *,
    candidates=None,
    max_updates=None,
    cpu_storage=False,
    evaluate_validation=False,
):
    run = Path(run)
    grid = candidate_grid(b_definition)
    candidates = list(grid) if candidates is None else candidates
    if not candidates or len(set(candidates)) != len(candidates) or set(candidates) - set(grid):
        raise ValueError("request distinct declared candidates")
    resolved = json.loads((run / "resolved_config.json").read_text())
    cfg = resolved["config"]
    audit_path = Path(cfg["dataset"]).parent / "dns_audit.json"
    audit = json.loads(audit_path.read_text())
    protocol_path = PROJECT.parents[1] / "docs/kolmogorov-family-protocol.md"
    identity = {
        "source_hash": file_sha256(run / "Base/best.pt"),
        "config_hash": resolved["config_hash"],
        "b_definition": b_definition,
        "b_factors": mechanism_matrix()[b_definition],
        "candidates": grid,
        "protocol_sha256": file_sha256(protocol_path),
        "dns_audit_sha256": file_sha256(audit_path),
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "scale_family_run.py",
                "scale_family.py",
                "scale_pde_balance.py",
                "scale_posttrain.py",
                "scale_auxiliary.py",
                "scale_mechanism.py",
                "spectral_mechanism.py",
                "static_physics.py",
                "physics.py",
                "fast_topology.py",
                "scale_experiment.py",
                "scale_model.py",
                "scale_data.py",
                "scale_streaming.py",
            )
        },
        "checkpoint_selection": "validation MSE including step zero; preserve fixed final step",
        "strategy_budget": {"coherence": 21, "assisted": 21, "static": 21},
    }
    destination = run / "post_family_v1"
    manifest = destination / "matrix.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("family manifest changed; preserve the previous experiment")
    write_json(manifest, identity)
    data = data_from_config({**cfg, "cpu_storage": True} if cpu_storage else cfg)
    experiment = ScaleExperiment(cfg, data, run)
    settings = {
        "steps": cfg["post_steps"],
        "validate_every": cfg["post_validate_every"],
        "lr": cfg["post_lr"],
        "calibration_batches": cfg["calibration_batches"],
        "coherence_grid": cfg["coherence_grid"],
        "vorticity_scale": audit["vorticity_train_rms"],
        "matrix_sha256": file_sha256(manifest),
    }
    records = {}
    component_calibrations = {}
    for candidate in candidates:
        row = grid[candidate]
        weights = None
        child_settings = dict(settings)
        if row["regime"] != "coherence":
            regime = row["regime"]
            if regime not in component_calibrations:
                raw = FamilyExperiment(
                    experiment,
                    settings,
                    regime=regime,
                    profile=f"post_family_v1/component_calibration/{regime}",
                )
                raw.calibration()
                path = raw.output / "calibration.json"
                component_calibrations[regime] = (json.loads(path.read_text()), file_sha256(path))
                del raw
            calibration, digest = component_calibrations[regime]
            weights = component_weights(calibration, regime, row["balance_mode"])
            child_settings.update(
                pde_balance_mode=row["balance_mode"], component_calibration_sha256=digest
            )
        post = FamilyExperiment(
            experiment,
            child_settings,
            regime=row["regime"],
            beta=row["beta"],
            profile=row["profile"],
            factors=identity["b_factors"] if row["regime"] == "coherence" else None,
            component_weights=weights,
        )
        result = post.train_child(row["arm"], row["weight"], max_updates=max_updates)
        records[candidate] = result
        print(json.dumps({"candidate": candidate, **result}), flush=True)
        if result.get("complete") is False:
            return records
    if evaluate_validation:
        checkpoints = [
            str(Path(grid[name]["checkpoint"]).with_name(which))
            for name in candidates
            for which in ("best.pt", "last.pt")
        ]
        del post, experiment, data
        rows = evaluate(run, checkpoints, split="validation", cpu_storage=cpu_storage)
        write_json(
            destination / "validation_requested.json",
            {
                "checkpoints": checkpoints,
                "rows": rows,
                "full_matrix_training_complete": all(
                    (run / Path(row["checkpoint"]).with_name("complete.json")).exists()
                    for row in grid.values()
                ),
                "scientific_goal_complete": False,
            },
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--b-definition", required=True)
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--cpu-storage", action="store_true")
    parser.add_argument("--evaluate-validation", action="store_true")
    torch.set_num_threads(4)
    run_suite(**vars(parser.parse_args()))
