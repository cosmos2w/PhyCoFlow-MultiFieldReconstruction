"""TRAIN/SOURCE-referenced dispersion retention for two rollout members."""

import json
from pathlib import Path

import torch

from ..coherence.physical_risk import physical_field_mse
from .run_store import file_sha256
from .scalable_fitting import _digest


def load_dispersion_reference(settings, provenance, query_indices, device):
    path = Path(settings["path"])
    if file_sha256(path) != settings["sha256"]:
        raise ValueError("member dispersion reference SHA-256 differs")
    record = json.loads(path.read_text())
    for key in ("source_checkpoint_sha256", "normalizer_sha256", "support_sha256", "field_order"):
        if record[key] != provenance[key]:
            raise ValueError(f"member dispersion reference differs in {key}")
    if (record["split"] != "train" or record["members"] != 2
            or record["query_indices_sha256"] != _digest(query_indices.cpu())):
        raise ValueError("member dispersion reference requires the matched TRAIN J2 query support")
    values = record["source_dispersion_model_units_squared"]
    if set(values) != set(provenance["field_order"]):
        raise ValueError("member dispersion reference field names differ")
    reference = torch.tensor([values[name] for name in provenance["field_order"]],
                             device=device, dtype=torch.float64)
    if not bool(torch.isfinite(reference).all() and (reference > 0).all()):
        raise ValueError("member dispersion references must be finite and positive")
    return reference


def member_dispersion_penalty(members, masses, reference, *, fraction, weight):
    """Return area-weighted J2 dispersion ratios and the weighted mean floor deficit."""
    first, second = members
    dispersion = 0.25 * physical_field_mse(first.double(), second.double(), masses).mean(0)
    ratios = dispersion / reference
    return weight * (fraction - ratios).relu().mean(), ratios
