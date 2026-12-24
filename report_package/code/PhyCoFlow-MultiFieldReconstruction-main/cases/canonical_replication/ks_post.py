"""Per-source fixed recipes; the cohort controller owns cross-source authorization."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.evaluation import evaluate_checkpoint
from cases.canonical_extension.post import CanonicalPost
from cases.canonical_extension.training import write_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fixed_recipes():
    rows = [
        (arm, 2e-5, 0.01 if arm == "B_SF" else 1.0)
        for arm in ("A", "A+B_SF", "A+B_SF+C", "A+C", "B_SF", "B_SF+C", "C")
    ]
    rows += [("Data", 1.6e-4, 0.0), ("PDE", 1.6e-4, 1.0), ("Data", 2e-5, 0.0)]
    return [
        {
            "id": f"{arm}_lr{lr:g}_w{weight:g}",
            "strategy": arm if arm in {"Data", "PDE"} else "coherence",
            "arm": arm,
            "lr": lr,
            "weight": weight,
            "steps": 300,
            "validation_steps": list(range(0, 301, 50)),
        }
        for arm, lr, weight in rows
    ]


class FixedRecipes:
    """Reuse the frozen optimizer, schedule and definitions without strategy search."""

    def __init__(self, experiment, settings, *, profile="replication_post_v1"):
        if experiment.data.case != "ks" or "residual_adapter" not in experiment.cfg:
            raise ValueError("fixed recipes require a residual KS source")
        if not profile or Path(profile).is_absolute() or ".." in Path(profile).parts:
            raise ValueError("relative source-contained profile required")
        if any(
            settings[k] != v
            for k, v in {"steps": 300, "validate_every": 50, "checkpoint_every": 50}.items()
        ):
            raise ValueError("fixed recipe budgets cannot change")
        if not experiment.data.engineering_only:
            path = (
                Path(__file__).resolve().parents[4]
                / "docs/canonical-extension-source-v1/post_settings.json"
            )
            if (
                file_sha256(path)
                != "7d713e172d8a5446588ab495f18931523b1cc4b1f74993f276923ee3c903dae6"
                or settings != json.loads(path.read_text())
            ):
                raise ValueError("production post settings differ from the selected source study")
            if experiment.cfg["seed"] not in (143, 144, 145, 146):
                raise ValueError("source142 cannot enter the replication cohort")
        self.experiment, self.output = experiment, experiment.output / profile
        self.candidates = {r["id"]: r for r in fixed_recipes()}
        self.design_hash = digest(fixed_recipes())
        self.posts = {}
        for lr in sorted({r["lr"] for r in self.candidates.values()}):
            effective = {
                **settings,
                "lr": lr,
                "replication_design_hash": self.design_hash,
                "replication_execution_sha256": file_sha256(Path(__file__)),
            }
            self.posts[lr] = CanonicalPost(experiment, effective, profile=f"{profile}/lr{lr:g}")
        self.source_hash = next(iter(self.posts.values())).source_hash
        identity = {
            "recipes": list(self.candidates.values()),
            "design_hash": self.design_hash,
            "source_sha256": self.source_hash,
            "config_hash": experiment.config_hash,
            "source_seed": experiment.cfg["seed"],
            "engineering_only": experiment.data.engineering_only,
            "post_hashes": {str(lr): post.post_hash for lr, post in self.posts.items()},
        }
        path = self.output / "design.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("fixed recipe design changed")
        if not path.exists():
            write_json(path, identity)

    def _activity_identity(self):
        if file_sha256(self.experiment.output / "Base/best.pt") != self.source_hash:
            raise ValueError("activity source changed")
        calibrations, inactive = {}, None
        data = self.experiment.data
        for lr, post in self.posts.items():
            path = post.output / "calibration.json"
            if not path.exists():
                raise RuntimeError("complete the activity gate calibration for both rates")
            record = post.calibration()  # Existing authenticated cache only.
            names = ("PDE", "A", "B_SF", "B_SF_lag", "B_SF_band", "C")
            if (
                record["source_sha256"] != self.source_hash
                or record["split"] != "train"
                or record["scale_bounds"] != [1e-12, 1e12]
                or len(record["records"]) != post.settings["calibration_batches"]
            ):
                raise ValueError("training-only calibration identity changed")
            for i, row in enumerate(record["records"]):
                indices = np.random.default_rng(700000 + i).choice(
                    data.splits["train"], self.experiment.cfg["batch_size"], replace=False
                )
                expected_ids = [data.readers["train"].trajectory_ids[j] + ":all" for j in indices]
                if (
                    row["sample_ids"] != expected_ids
                    or set(row["norms"]) != {"Data", *names}
                    or set(row["raw_losses"]) != set(names)
                    or any(not math.isfinite(v) or v < 0 for v in row["norms"].values())
                    or row["norms"]["Data"] <= 1e-12
                    or any(not math.isfinite(v) for v in row["raw_losses"].values())
                ):
                    raise ValueError("calibration gradients or training batches changed")
            rms = {
                n: math.sqrt(
                    sum(r["norms"][n] ** 2 for r in record["records"]) / len(record["records"])
                )
                for n in ("Data", *names)
            }
            current = [n for n in names if rms[n] <= 1e-12]
            raw = {n: rms["Data"] / rms[n] for n in names if n not in current}
            scales = {n: min(1e12, max(1e-12, v)) for n, v in raw.items()}
            if (
                record["rms_norms"] != rms
                or record["inactive_families"] != current
                or record["raw_scales"] != raw
                or record["scales"] != scales
            ):
                raise ValueError("calibration activity or scaling differs from raw gradients")
            if inactive is None:
                inactive = current
            if inactive != current:
                raise ValueError("family activity differs between fixed-rate calibrations")
            calibrations[str(lr)] = {
                "path": str(path),
                "sha256": file_sha256(path),
                "post_hash": post.post_hash,
            }
        availability = {}
        for recipe in self.candidates.values():
            missing = [n for n in recipe["arm"].split("+") if n in inactive]
            availability[recipe["id"]] = {"available": not missing, "inactive_terms": missing}
        proceed = "PDE" not in inactive and not {"A", "B_SF", "C"} <= set(inactive)
        return {
            "complete": True,
            "source_seed": self.experiment.cfg["seed"],
            "source_sha256": self.source_hash,
            "config_hash": self.experiment.config_hash,
            "design_hash": self.design_hash,
            "engineering_only": data.engineering_only,
            "calibrations": calibrations,
            "inactive_families": inactive,
            "availability": availability,
            "proceed": proceed,
            "confirmation_claim": False,
        }

    def prepare(self):
        if (self.output / "activity_gate.json").exists():
            return self.verify_activity()
        started = perf_counter()
        for post in self.posts.values():
            post.calibration()
        gate = self._activity_identity()
        path = self.output / "activity_gate.json"
        write_json(path, gate)
        write_json(path.with_suffix(".sha256.json"), {"sha256": file_sha256(path)})
        write_json(
            self.output / "calibration_timing.json",
            {
                "seconds": perf_counter() - started,
                "scope": "both fixed rates, source-specific training calibration in this invocation",
                "engineering_only": self.experiment.data.engineering_only,
            },
        )
        return gate

    def verify_activity(self):
        path = self.output / "activity_gate.json"
        if not path.exists():
            raise RuntimeError("complete the activity gate before candidate optimization")
        if json.loads(path.with_suffix(".sha256.json").read_text())["sha256"] != file_sha256(path):
            raise ValueError("activity gate checksum changed")
        gate = json.loads(path.read_text())
        if gate != self._activity_identity():
            raise ValueError("activity gate identity changed")
        return gate

    def verify_ready(self):
        gate = self.verify_activity()
        if not gate["proceed"]:
            raise ValueError("activity gate requires review: PDE or all coherence inactive")
        return gate

    def train_candidate(self, candidate_id, *, max_updates=None):
        gate = self.verify_ready()
        candidate = self.candidates[candidate_id]
        if not gate["availability"][candidate_id]["available"]:
            raise ValueError("fixed recipe unavailable; retain it without optimization")
        return self.posts[candidate["lr"]].train_child(
            candidate["arm"], candidate["weight"], max_updates=max_updates
        )

    def evaluate_candidate(self, candidate_id):
        gate = self.verify_ready()
        candidate = self.candidates[candidate_id]
        if not gate["availability"][candidate_id]["available"]:
            raise ValueError("fixed recipe unavailable; no evaluation checkpoint")
        label = (
            "Data" if candidate["arm"] == "Data" else f"{candidate['arm']}_w{candidate['weight']:g}"
        )
        child = self.posts[candidate["lr"]].output / label
        if not (child / "complete.json").exists():
            raise ValueError("evaluation requires a completed fixed recipe")
        complete = json.loads((child / "complete.json").read_text())
        if complete.get("complete") is not True or complete["steps"] != 300:
            raise ValueError("evaluation requires a completed fixed recipe budget")
        return evaluate_checkpoint(
            self.experiment,
            str((child / "best.pt").relative_to(self.experiment.output)),
            self.output / "validation" / f"{candidate_id}.json",
            split="validation",
            draws=2,
            batch_size=4,
        )
