"""Separate fixed-coefficient deletions from a frozen, calibrated ABC recipe."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_family import FamilyExperiment


class DeletionExperiment(FamilyExperiment):
    """Reuse the endpoint trainer; never recalibrate after deleting a family."""

    def __init__(self, experiment, *, family_profile, abc_weight, profile):
        if isinstance(abc_weight, bool) or not math.isfinite(abc_weight) or abc_weight <= 0:
            raise ValueError("positive finite ABC weight required")
        run = experiment.output.resolve()
        donor = (run / family_profile).resolve()
        destination = (run / profile).resolve()
        if (
            not donor.is_relative_to(run)
            or not destination.is_relative_to(run)
            or destination == run
            or destination == donor
            or destination.is_relative_to(donor)
            or donor.is_relative_to(destination)
        ):
            raise ValueError("distinct non-overlapping profiles inside the source run required")
        paths = [donor / "protocol.json", donor / "calibration.json"]
        self.donor_hashes = {path: file_sha256(path) for path in paths}
        protocol, calibration = [json.loads(path.read_text()) for path in paths]
        donor_post_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        source_hash = file_sha256(run / "Base/best.pt")
        if (
            protocol["config_hash"] != experiment.config_hash
            or protocol["source_hash"] != source_hash
            or calibration["source_hash"] != source_hash
            or calibration["post_hash"] != donor_post_hash
            or protocol["settings"]["family_regime"] != "coherence"
        ):
            raise ValueError("donor calibration/source/protocol mismatch")
        settings = protocol["settings"]
        expected_sources = {
            "scale_family.py",
            "scale_posttrain.py",
            "scale_auxiliary.py",
            "scale_mechanism.py",
            "spectral_mechanism.py",
            "static_physics.py",
            "physics.py",
        }
        if set(settings["implementation_hashes"]) != expected_sources or any(
            file_sha256(Path(__file__).with_name(name)) != digest
            for name, digest in settings["implementation_hashes"].items()
        ):
            raise ValueError("donor family implementation changed")
        if set(calibration["scales"]) != {"A", "B", "C"} or any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0
            for v in calibration["scales"].values()
        ):
            raise ValueError("positive finite frozen A/B/C calibration required")
        if not calibration["training_trajectory_ids"] or not set(
            calibration["training_trajectory_ids"]
        ).issubset(experiment.data.splits["train"]):
            raise ValueError("donor calibration must use training trajectories only")
        self.abc_weight, self.donor_calibration = abc_weight, calibration
        settings = {
            **settings,
            "fixed_coefficient_deletion": {
                "abc_weight": abc_weight,
                "family_profile": str(donor.relative_to(run)),
                "donor_hashes": {str(p): digest for p, digest in self.donor_hashes.items()},
                "implementation_sha256": file_sha256(Path(__file__)),
                "rule": "subset weight = ABC weight * number of retained families / 3",
                "primary_checkpoint": "last.pt",
                "calibration": "reuse unchanged donor scales; no subset recalibration",
            },
        }
        super().__init__(
            experiment,
            settings,
            regime="coherence",
            factors=settings["spectral_factors"],
            profile=str(destination.relative_to(run)),
        )

    def _verify_donor(self):
        if any(file_sha256(path) != digest for path, digest in self.donor_hashes.items()):
            raise ValueError("frozen donor calibration/protocol changed")
        if file_sha256(self.source) != self.source_hash:
            raise ValueError("frozen deletion source changed")

    def calibration(self):
        self._verify_donor()
        record = {
            **self.donor_calibration,
            "post_hash": self.post_hash,
            "donor_calibration_sha256": next(
                digest
                for path, digest in self.donor_hashes.items()
                if path.name == "calibration.json"
            ),
            "policy": "copied original training-only calibration; no subset recalibration",
        }
        path = self.output / "calibration.json"
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError("copied deletion calibration changed")
        if not path.exists():
            write_json(path, record)
        return dict(record["scales"])

    def train_child(self, arm, weight=None, *, max_updates=None):
        if arm not in {"Data", "A", "B", "C", "AB", "AC", "BC", "ABC"}:
            raise ValueError("a distinct ordered subset of A/B/C or Data is required")
        expected_weight = (
            0
            if arm == "Data"
            else self.abc_weight
            if arm == "ABC"
            else self.abc_weight * len(arm) / 3
        )
        if weight is not None and weight != expected_weight:
            raise ValueError("weight would change the fixed per-family coefficients")
        self._verify_donor()
        self.calibration()
        return super().train_child(arm, expected_weight, max_updates=max_updates)


def run_deletions(
    run, selection_path, *, max_updates=None, cpu_storage=False, evaluate_validation=False
):
    """Revalidate the complete development selection, then train only its six deletions."""
    from scale_evaluate import evaluate
    from scale_experiment import ScaleExperiment
    from scale_family_report import freeze_validation_selection, verified_validation_rows
    from scale_family_run import candidate_grid
    from scale_streaming import data_from_config

    run, selection_path = Path(run).resolve(), Path(selection_path).resolve()
    selection_hash = file_sha256(selection_path)
    evidence = json.loads(selection_path.read_text())
    selected = evidence["selection"]
    if (
        selected["status"] != "selected_on_validation_only"
        or evidence["fresh_confirmation_evaluated"] is not False
    ):
        raise ValueError("a complete development-only family selection is required")
    selection_runs = [Path(item["run"]) for item in evidence["source_manifests"]]
    with TemporaryDirectory(prefix="phycoflow-deletion-selection-") as temporary:
        verified = freeze_validation_selection(selection_runs, temporary, selected["b_definition"])
    if verified != evidence:
        raise ValueError("selection differs from the complete verified development matrix")
    abc = selected["groups"]["ABC"]
    if abc is None:
        raise ValueError("no eligible selected ABC; fixed-coefficient diagnostic is withheld")
    cfg = json.loads((run / "resolved_config.json").read_text())["config"]
    donor_cfg = json.loads((selection_runs[0] / "resolved_config.json").read_text())["config"]
    if {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}} != {
        k: v for k, v in donor_cfg.items() if k not in {"seed", "cpu_storage"}
    }:
        raise ValueError("deletion source must share the selected scientific configuration")
    matrix_path = run / "post_family_v1/matrix.json"
    matrix = json.loads(matrix_path.read_text())
    original_matrix = json.loads((selection_runs[0] / "post_family_v1/matrix.json").read_text())
    if {k: v for k, v in matrix.items() if k not in {"source_hash", "config_hash"}} != {
        k: v for k, v in original_matrix.items() if k not in {"source_hash", "config_hash"}
    }:
        raise ValueError("deletion source must share the frozen family matrix")
    grid = candidate_grid(selected["b_definition"])
    anchor_names = ["Base/best.pt"] + [
        str(Path(grid[name]["checkpoint"]).with_name(which))
        for name in ("Data", abc["candidate"])
        for which in ("best.pt", "last.pt")
    ]
    _, anchors, _ = verified_validation_rows([run], anchor_names)
    subsets = ("A", "B", "C", "AB", "AC", "BC")
    profile = "post_family_deletion_v1"
    children = {
        arm: {
            "weight": abc["weight"] * len(arm) / 3,
            "checkpoint": f"{profile}/{arm}_w{abc['weight'] * len(arm) / 3:g}/best.pt",
        }
        for arm in subsets
    }
    calibration_path = run / "post_family_v1/coherence/calibration.json"
    donor_protocol = run / "post_family_v1/coherence/protocol.json"
    scales = json.loads(calibration_path.read_text())["scales"]
    identity = {
        "status": "fixed_before_deletion_updates",
        "selection_path": str(selection_path),
        "selection_sha256": selection_hash,
        "selection_seeds": selected["seeds"],
        "seed": cfg["seed"],
        "abc_candidate": abc["candidate"],
        "abc_weight": abc["weight"],
        "b_definition": selected["b_definition"],
        "source_hash": file_sha256(run / "Base/best.pt"),
        "resolved_config_sha256": file_sha256(run / "resolved_config.json"),
        "matrix_sha256": file_sha256(matrix_path),
        "donor_calibration_sha256": file_sha256(calibration_path),
        "donor_protocol_sha256": file_sha256(donor_protocol),
        "implementation_sha256": file_sha256(Path(__file__)),
        "protocol_sha256": file_sha256(
            PROJECT.parents[1] / "docs/kolmogorov-family-deletion-protocol.md"
        ),
        "raw_family_coefficients": {k: abc["weight"] * v / 3 for k, v in scales.items()},
        "children": children,
        "anchors": anchors,
        "primary_checkpoint": "last.pt",
        "secondary_checkpoint": "best.pt",
        "fresh_confirmation_evaluated": False,
    }
    destination = run / profile
    manifest = destination / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("deletion manifest changed; preserve existing controls")
    data = data_from_config({**cfg, "cpu_storage": True} if cpu_storage else cfg)
    experiment = ScaleExperiment(cfg, data, run)
    post = DeletionExperiment(
        experiment,
        family_profile="post_family_v1/coherence",
        abc_weight=abc["weight"],
        profile=profile,
    )
    post.calibration()
    if not manifest.exists():
        write_json(manifest, identity)
    records = {}
    for arm in subsets:
        if file_sha256(selection_path) != selection_hash:
            raise ValueError("shared selection changed during deletion controls")
        result = post.train_child(arm, max_updates=max_updates)
        records[arm] = result
        print(json.dumps({"fixed_coefficient_deletion": arm, **result}), flush=True)
        if result.get("complete") is False:
            return records
    if evaluate_validation:
        checkpoints = anchor_names + [
            str(Path(row["checkpoint"]).with_name(which))
            for row in children.values()
            for which in ("best.pt", "last.pt")
        ]
        del post, experiment, data
        rows = evaluate(run, checkpoints, split="validation", cpu_storage=cpu_storage)
        write_json(
            destination / "validation.json",
            {
                "manifest_sha256": file_sha256(manifest),
                "checkpoints": checkpoints,
                "rows": rows,
                "fresh_confirmation_evaluated": False,
                "interpretation": "Development-only fixed-coefficient controls; not a necessity claim",
            },
        )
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
    run_deletions(**vars(parser.parse_args()))
