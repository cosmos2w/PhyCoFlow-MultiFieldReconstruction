"""Source-preserving matched search using the existing canonical optimizer API."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.evaluation import evaluate_checkpoint
from cases.canonical_extension.post import CanonicalPost
from cases.canonical_extension.training import write_json
from cases.canonical_filtered.experiment import FilteredExperiment
from cases.filtered_matched.plan import FAMILIES, build_search


class MatchedSearch:
    def __init__(self, experiment, settings, plan, *, profile="filtered_matched_v1"):
        if plan != build_search(inactive_families=plan["inactive_families"]):
            raise ValueError("Search plan differs from the prospective design")
        if experiment.data.case != "brusselator" or not isinstance(experiment, FilteredExperiment):
            raise ValueError("Matched search requires the filtered Brusselator source")
        if any(
            settings[k] != value
            for k, value in [("steps", 300), ("validate_every", 50), ("checkpoint_every", 50)]
        ):
            raise ValueError("Post settings differ from the fixed search budget")
        if not experiment.data.engineering_only and settings["calibration_batches"] != 8:
            raise ValueError("Production calibration requires eight fixed batches")
        if not profile or Path(profile).is_absolute() or ".." in Path(profile).parts:
            raise ValueError("Require a relative search profile inside the source")
        self.experiment, self.plan = experiment, json.loads(json.dumps(plan))
        self.output = experiment.output / profile
        self.candidates = {r["id"]: r for r in self.plan["candidates"]}
        self.posts = {}
        self.design_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        for lr in sorted({r["lr"] for r in plan["candidates"]}):
            effective = {
                **settings,
                "lr": lr,
                "matched_design_hash": self.design_hash,
                "matched_execution_sha256": file_sha256(Path(__file__)),
            }
            self.posts[lr] = CanonicalPost(experiment, effective, profile=f"{profile}/lr{lr:g}")
        self.source_hash = next(iter(self.posts.values())).source_hash
        identity = {
            "plan": self.plan,
            "design_hash": self.design_hash,
            "source_sha256": self.source_hash,
            "post_hashes": {str(lr): post.post_hash for lr, post in self.posts.items()},
        }
        path = self.output / "design.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("Existing search identity changed")
        if not path.exists():
            write_json(path, identity)

    def train_candidate(self, candidate_id, *, max_updates=None):
        self.verify_ready()
        candidate = self.candidates[candidate_id]
        return self.posts[candidate["lr"]].train_child(
            candidate["arm"], candidate["weight"], max_updates=max_updates
        )

    def evaluate_candidate(self, candidate_id):
        self.verify_ready()
        candidate = self.candidates[candidate_id]
        label = (
            "Data" if candidate["arm"] == "Data" else f"{candidate['arm']}_w{candidate['weight']:g}"
        )
        child = self.posts[candidate["lr"]].output / label
        path = child / "complete.json"
        if not path.exists():
            raise ValueError("Evaluation requires a completed candidate budget")
        complete = json.loads(path.read_text())
        if complete.get("complete") is not True or complete["steps"] != candidate["steps"]:
            raise ValueError("Evaluation requires a completed candidate budget")
        checkpoint = str((child / "best.pt").relative_to(self.experiment.output))
        return evaluate_checkpoint(
            self.experiment,
            checkpoint,
            self.output / "validation" / (candidate_id + ".json"),
            split="validation",
            draws=2,
            batch_size=4,
        )

    def _gate_identity(self):
        if file_sha256(self.experiment.output / "Base/best.pt") != self.source_hash:
            raise ValueError("Activity gate frozen source changed")
        calibrations = {}
        for lr, post in self.posts.items():
            path = post.output / "calibration.json"
            if not path.exists():
                raise RuntimeError("Complete the activity gate calibration for every learning rate")
            record = (
                post.calibration()
            )  # Existing cache only; authenticates its checksum and post hash.
            inactive = [n for n in FAMILIES if n in record["inactive_families"]]
            if (
                inactive != self.plan["inactive_families"]
                or "PDE" in record["inactive_families"]
                or record["source_sha256"] != self.source_hash
                or len(record["records"]) != post.settings["calibration_batches"]
            ):
                raise ValueError(
                    "Activity gate differs from planned family availability or calibration cohort"
                )
            training_ids = {
                self.experiment.data.readers["train"].trajectory_ids[i]
                for i in self.experiment.data.splits["train"]
            }
            if any(
                len(row["sample_ids"]) != self.experiment.cfg["batch_size"]
                or any(
                    identifier.rsplit(":", 1)[0] not in training_ids
                    for identifier in row["sample_ids"]
                )
                or set(row["norms"]) != {"Data", "PDE", "A", "B", "C"}
                or any(not math.isfinite(v) or v < 0 for v in row["norms"].values())
                for row in record["records"]
            ):
                raise ValueError("Invalid training-only calibration cohort or norms")
            rms = {
                name: math.sqrt(
                    math.fsum(r["norms"][name] ** 2 for r in record["records"])
                    / len(record["records"])
                )
                for name in ("Data", "PDE", "A", "B", "C")
            }
            if rms["Data"] <= 1e-12 or any(
                not math.isclose(value, record["rms_norms"][name], rel_tol=1e-12, abs_tol=1e-25)
                for name, value in rms.items()
            ):
                raise ValueError("Invalid calibration RMS arithmetic")
            for name in ("PDE", "A", "B", "C"):
                scale = min(1e12, max(1e-12, rms["Data"] / max(rms[name], 1e-12)))
                if name not in record["inactive_families"] and not math.isclose(
                    scale, record["scales"][name], rel_tol=1e-12
                ):
                    raise ValueError("Invalid calibration scaling")
                if (rms[name] <= 1e-12) != (name in record["inactive_families"]):
                    raise ValueError("Calibration availability differs from norms")
            calibrations[str(lr)] = file_sha256(path)
        return {
            "complete": True,
            "source_sha256": self.source_hash,
            "design_hash": self.design_hash,
            "inactive_families": self.plan["inactive_families"],
            "device": str(self.experiment.data.device),
            "calibrations": calibrations,
        }

    def verify_ready(self):
        path = self.output / "activity_gate.json"
        checksum = self.output / "activity_gate.sha256.json"
        if not path.exists():
            raise RuntimeError("Complete the activity gate before any candidate optimization")
        if not checksum.exists() or json.loads(checksum.read_text())["sha256"] != file_sha256(path):
            raise ValueError("Activity gate checksum changed")
        record = json.loads(path.read_text())
        if record != self._gate_identity():
            raise ValueError("Activity gate identity changed")
        return record

    def prepare(self):
        if (self.output / "activity_gate.json").exists():
            return self.verify_ready()
        started = perf_counter()
        for post in self.posts.values():
            post.calibration()
        gate = self._gate_identity()
        path = self.output / "activity_gate.json"
        write_json(path, gate)
        write_json(self.output / "activity_gate.sha256.json", {"sha256": file_sha256(path)})
        write_json(
            self.output / "calibration_timing.json",
            {
                "complete": True,
                "seconds": perf_counter() - started,
                "scope": "Calibration preparation in this invocation; includes loading and cache verification",
                "learning_rates": len(self.posts),
            },
        )
        return gate
