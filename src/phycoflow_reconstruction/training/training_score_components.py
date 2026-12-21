"""Optional detached A/R/S action records, independent of saved epoch columns."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .history_plotting import style_loss_axis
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
        tensors, names, meanings, units = [], [], [], []
        explicit_mixture = False

        def append(name, value, unit, meaning):
            value = value.detach() if isinstance(value, torch.Tensor) else torch.tensor(value, dtype=torch.float64)
            names.append(name)
            tensors.append(value.reshape(()))
            units.append(unit)
            meanings.append(meaning)

        for family_name, family in sorted(result.diagnostics.get("families", {}).items()):
            outer = float(family.get("weight", 1.)) * float(family.get("calibration_scale", 1.))
            outer /= float(family.get("family_inclusion_probability", 1.))
            for component, parts in sorted(family.get("score_breakdown", {}).items()):
                for quantity in ("attraction", "separation", "score"):
                    value = parts[quantity]
                    value = value.detach() if isinstance(value, torch.Tensor) else torch.tensor(value)
                    for scale_name, factor in (("family_units", 1.), ("weighted_contribution", outer)):
                        within = ("declared epoch-resolved within-family weights included"
                                  if family.get("shape_mixture") is not None
                                  else "frozen within-family weights included")
                        append(f"{component}/{quantity}/{scale_name}", value * factor,
                               "frozen represented-distance units",
                               f"Sampled pre-action {quantity}; {within}; "
                               + ("before outer family scaling" if scale_name == "family_units"
                                  else "outer family weight, calibration and inclusion included"))
            mixture = family.get("shape_mixture")
            if mixture is not None:
                explicit_mixture = True
                for component, parts in sorted(family.get("raw_score_breakdown", {}).items()):
                    location = component.endswith("position")
                    for quantity in ("attraction", "separation", "score"):
                        append(f"{component}/{quantity}/raw_observer_units", parts[quantity],
                               "regional occupancy distance" if location else "PH leaf-scale-normalized distance",
                               f"Sampled pre-action {quantity}; "
                               + ("query weights included; before TRAIN location unit, mixture, physical family weights and prefit factors."
                                  if location else "query weights, fitted PH scales and finite/essential blend included; before mixture, physical family weights and prefit factors."))
                        if location:
                            append(f"{component}/{quantity}/normalized_observer_units",
                                   parts[quantity] / float(mixture["location_unit"]),
                                   "TRAIN-unit-normalized regional occupancy distance",
                                   f"Raw positional {quantity} divided once by frozen TRAIN location unit; before mixture, physical family weights and prefit factors.")
                for key in ("ph_coefficient", "location_coefficient", "effective_location_coefficient",
                            "reporting_epoch", "ramp_fraction", "location_unit"):
                    value = mixture[key]
                    if value is None:
                        continue
                    unit = ("reporting_epochs" if key == "reporting_epoch" else
                            "regional occupancy distance" if key == "location_unit" else "dimensionless")
                    meaning = {
                        "ph_coefficient": "Frozen PH coefficient inside the Shape row.",
                        "location_coefficient": "Frozen final normalized-location coefficient inside the Shape row.",
                        "effective_location_coefficient": "Pre-action normalized-location coefficient after the deterministic epoch ramp.",
                        "reporting_epoch": "Cumulative pre-action age from accepted actions divided by the saved reporting clock.",
                        "ramp_fraction": "Pre-action smoothstep fraction of the completed Shape introduction schedule.",
                        "location_unit": "Frozen TRAIN positional distance normalization unit.",
                    }[key]
                    append(f"shape_mixture/{key}", value, unit, meaning)
        if not tensors:
            raise ValueError("component capture was enabled but produced no A/R/S records")
        # Records may include CPU metadata and CUDA score tensors. Transfer the
        # already detached values in one batch on their existing score device.
        device = next((value.device for value in tensors if value.device.type != "cpu"), tensors[0].device)
        values = torch.stack([value.to(device=device, dtype=torch.float64) for value in tensors]).cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError("nonfinite detached score component")
        columns = [{"name": name, "dtype": "float64", "units": unit, "meaning": meaning}
                   for name, unit, meaning in zip(names, units, meanings, strict=True)]
        if self.definitions is None:
            self.definitions = {"schema": "score_component_recording_v2" if explicit_mixture else "score_component_recording_v1", "start_step": self.cursor,
                "steps_per_epoch": self.steps_per_epoch, "columns": columns,
                "accumulation_order": names, "semantics": "observational A/R/S; S=A-R; not a scalar ConFIG objective"}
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
        row = {"step": step, "epoch": step/self.steps_per_epoch,
                   "values": dict(zip(names, values, strict=True))}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.cursor = step


def render_score_component_history(run_dir, *, pyplot):
    """Refresh Shape A/R/S curves exclusively from the saved action journal."""
    from collections import defaultdict

    path = Path(run_dir) / "logs/score_components.jsonl"
    if not path.exists():
        return
    sums, counts = defaultdict(float), defaultdict(int)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            epoch = math.ceil(row["epoch"])
            totals = defaultdict(float)
            for name, value in row["values"].items():
                parts = name.split("/")
                if len(parts) != 3 or parts[2] != "weighted_contribution" or not parts[0].startswith("shape."):
                    continue
                component = "Location" if parts[0].endswith(".position") else "PH" if ".ph." in parts[0] else None
                if component is not None:
                    totals[component, parts[1]] += value
            for (component, quantity), value in totals.items():
                key = (component, quantity, epoch)
                sums[key] += value
                counts[key] += 1
    components = [name for name in ("PH", "Location") if any(key[0] == name for key in sums)]
    if not components:
        return
    figure, axes = pyplot.subplots(len(components), 1, figsize=(9, 3.2*len(components)), squeeze=False)
    for component, axis in zip(components, axes[:, 0], strict=True):
        for quantity, color in (("attraction", "#2563A6"), ("separation", "#D97706"), ("score", "#16827C")):
            epochs = sorted(key[2] for key in sums if key[:2] == (component, quantity))
            axis.plot(epochs, [sums[component, quantity, e]/counts[component, quantity, e] for e in epochs],
                      label={"attraction": "A: direct attraction", "separation": "R: positive separation", "score": "S: fair A - R"}[quantity], color=color)
        axis.set(title=f"{component}: sampled weighted contribution", xlabel="Reporting epoch (last may be partial)",
                 ylabel="Declared family contribution units")
        style_loss_axis(axis)
        axis.legend(fontsize=8)
    figure.suptitle("Sampled pre-action Shape components; no scalar ConFIG objective", fontsize=11)
    figure.tight_layout()
    destination = path.with_name("score_component_history.png")
    temporary = destination.with_name(".score_component_history.png.tmp")
    figure.savefig(temporary, format="png", dpi=150)
    figure.savefig(destination.with_suffix(".pdf"))
    temporary.replace(destination)
    pyplot.close(figure)
