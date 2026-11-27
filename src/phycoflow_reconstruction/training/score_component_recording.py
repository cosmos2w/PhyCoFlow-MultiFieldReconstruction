"""Optional detached A/R/S action records, independent of saved epoch columns."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .journals import recover_journal


class ScoreComponentRecorder:
    """Append observational components without migrating a resumed run's logs."""

    def __init__(self, run_dir, *, start_step, steps_per_epoch):
        self.path = Path(run_dir) / "logs/score_components.jsonl"
        self.definitions_path = self.path.with_name("score_component_recording_definitions.json")
        self.steps_per_epoch = steps_per_epoch
        self.cursor = start_step
        self.definitions = None
        if self.definitions_path.exists():
            self.definitions = json.loads(self.definitions_path.read_text())
            if self.definitions["steps_per_epoch"] != steps_per_epoch:
                raise ValueError("score-component reporting clock changed")
            recover_journal(self.path, start_step)
            cursors = [json.loads(line)["step"] for line in self.path.read_text().splitlines() if line.strip()] if self.path.exists() else []
            expected = list(range(self.definitions["start_step"] + 1, start_step + 1))
            if cursors != expected:
                raise ValueError("score-component action history is incomplete at checkpoint cursor")
        elif self.path.exists():
            raise ValueError("score-component history is missing its ordered definitions")

    def record(self, result, *, step):
        if step != self.cursor + 1:
            raise ValueError("score-component append cursor must follow accepted model updates")
        tensors, names, meanings = [], [], []
        for family_name, family in sorted(result.diagnostics.get("families", {}).items()):
            outer = float(family.get("weight", 1.)) * float(family.get("calibration_scale", 1.))
            outer /= float(family.get("family_inclusion_probability", 1.))
            for component, parts in sorted(family.get("score_breakdown", {}).items()):
                for quantity in ("attraction", "separation", "score"):
                    value = parts[quantity]
                    value = value.detach() if isinstance(value, torch.Tensor) else torch.tensor(value)
                    for scale_name, factor in (("family_units", 1.), ("weighted_contribution", outer)):
                        names.append(f"{component}/{quantity}/{scale_name}")
                        tensors.append(value.reshape(()) * factor)
                        meanings.append(f"Sampled pre-action {quantity}; frozen within-family weights included; "
                            + ("before outer family scaling" if factor == 1. and scale_name == "family_units" else "outer family weight, calibration and inclusion included"))
        if not tensors:
            raise ValueError("component capture was enabled but produced no A/R/S records")
        values = torch.stack(tensors).to(device="cpu", dtype=torch.float64).tolist()
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError("nonfinite detached score component")
        columns = [dict(name=name, dtype="float64", units="frozen represented-distance units", meaning=meaning)
                   for name, meaning in zip(names, meanings, strict=True)]
        if self.definitions is None:
            self.definitions = dict(schema="score_component_recording_v1", start_step=self.cursor,
                steps_per_epoch=self.steps_per_epoch, columns=columns,
                accumulation_order=names, semantics="observational A/R/S; S=A-R; not a scalar ConFIG objective")
            self.definitions_path.write_text(json.dumps(self.definitions, indent=2) + "\n")
        elif self.definitions["columns"] != columns:
            old = [item["name"] for item in self.definitions["columns"]]
            added = [name for name in names if name not in old]
            missing = [name for name in old if name not in names]
            saved = {column["name"]: column for column in self.definitions["columns"]}
            incoming = {column["name"]: column for column in columns}
            changed = {name: {key: {"saved": saved[name].get(key), "incoming": incoming[name].get(key)}
                             for key in sorted(set(saved[name]) | set(incoming[name]))
                             if saved[name].get(key) != incoming[name].get(key)}
                       for name in names if name in saved and saved[name] != incoming[name]}
            reordered = {"saved": old, "incoming": names} if old != names and not added and not missing else None
            raise ValueError(f"component definitions incompatible: added={added}, missing={missing}, "
                f"reordered={reordered}, semantic_changes={changed}")
        row = dict(step=step, epoch=step/self.steps_per_epoch,
                   values=dict(zip(names, values, strict=True)))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.cursor = step
