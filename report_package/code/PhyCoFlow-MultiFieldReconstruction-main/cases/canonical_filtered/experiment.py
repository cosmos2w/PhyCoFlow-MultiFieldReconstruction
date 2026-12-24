"""Authenticated filtered-source import, distinct from the archived raw trial."""

import copy
import hashlib
import json
from pathlib import Path

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import CanonicalExperiment, save_state, write_json
from cases.canonical_filtered.endpoint import filtered_endpoint


def definition(grid):
    project = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__),
        Path(__file__).with_name("endpoint.py"),
        project / "cases/kolmogorov/scale_metrics.py",
    ]
    return {
        "name": "periodic_grid_filter_then_exact_sensors",
        "grid": grid,
        "files": {str(path): file_sha256(path) for path in files},
    }


class FilteredExperiment(CanonicalExperiment):
    def __init__(self, cfg, data, output):
        origin = cfg.get("filtered_source")
        if data.case != "brusselator" or not isinstance(origin, dict):
            raise ValueError("an authenticated Brusselator filtered source is required")
        if origin["endpoint"] != definition(origin["endpoint"]["grid"]):
            raise ValueError("filtered endpoint implementation changed")
        super().__init__(cfg, data, output)

    def reconstruct(self, model, batch, *, seed=2027):
        prediction = super().reconstruct(model, batch, seed=seed)
        return filtered_endpoint(
            model, batch, prediction, grid=self.cfg["filtered_source"]["endpoint"]["grid"]
        )


def import_filtered_alignment(source, output, *, grid=32):
    """Import completed Data alignment as a zero-update filtered initialization."""
    n = source.data.logical_shape[-1]
    if (
        source.data.case != "brusselator"
        or type(grid) is not int
        or grid < 2
        or grid % 2
        or grid > n
    ):
        raise ValueError("Brusselator requires an even filter grid within native resolution")
    output = Path(output).resolve()
    original = source.output.resolve()
    if output == original or output in original.parents or original in output.parents:
        raise ValueError("filtered source requires a separate output tree")
    checkpoint = original / "alignment_v1/Data/best.pt"
    completion = checkpoint.with_name("complete.json")
    protocol_path = original / "alignment_v1/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    record = json.loads(completion.read_text())
    post_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    source_hash = file_sha256(original / "Base/best.pt")
    digest = file_sha256(checkpoint)
    if (
        record.get("complete") is not True
        or record["arm"] != "Data"
        or record["steps"] != protocol["settings"]["steps"]
        or record["post_hash"] != post_hash
        or protocol["config_hash"] != source.config_hash
        or protocol["source_sha256"] != source_hash
        or record["source_sha256"] != source_hash
        or record["best_sha256"] != digest
    ):
        raise ValueError("completed alignment identity changed")
    state = torch.load(checkpoint, map_location=source.data.device, weights_only=False)
    if (
        state["config_hash"] != source.config_hash
        or state["post_hash"] != post_hash
        or state["step"] != record["selected_step"]
        or state["source_sha256"] != source_hash
    ):
        raise ValueError("selected alignment checkpoint identity changed")
    model = source.make_model()
    model.load_state_dict(state["model_state"])
    origin = {
        "source_checkpoint": str(checkpoint),
        "source_sha256": digest,
        "source_config_hash": source.config_hash,
        "completion_sha256": file_sha256(completion),
        "protocol_sha256": file_sha256(protocol_path),
        "spent_alignment_updates": record["steps"],
        "selected_alignment_step": record["selected_step"],
        "sampling_steps": source.cfg["sampling_steps"],
        "endpoint": definition(grid),
    }
    cfg = {**copy.deepcopy(source.cfg), "filtered_source": origin}
    experiment = FilteredExperiment(cfg, source.data, output)
    directory = output / "Base"
    complete_path = directory / "complete.json"
    imported_path = directory / "best.pt"
    if complete_path.exists():
        previous = json.loads(complete_path.read_text())
        if (
            previous.get("complete") is not True
            or previous["config_hash"] != experiment.config_hash
            or previous["origin_kind"] != "authenticated_filtered_alignment_import"
            or previous["origin"] != origin
            or previous["steps"] != 0
            or previous["selected_step"] != 0
            or previous["best_sha256"] != file_sha256(imported_path)
        ):
            raise ValueError("imported filtered-source identity changed")
        return experiment
    directory.mkdir()
    save_state(
        imported_path,
        {
            "model_state": model.state_dict(),
            "config_hash": experiment.config_hash,
            "step": 0,
            "parent_sha256": digest,
            "origin": origin,
        },
    )
    write_json(
        complete_path,
        {
            "complete": True,
            "origin_kind": "authenticated_filtered_alignment_import",
            "config_hash": experiment.config_hash,
            "source_code_hash": experiment.source_code_hash,
            "origin": origin,
            "steps": 0,
            "selected_step": 0,
            "noop": True,
            "seconds": 0.0,
            "best_sha256": file_sha256(imported_path),
            "policy": "Zero-update import; source acquisition and alignment costs remain in origin.",
        },
    )
    return experiment
