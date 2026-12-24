"""Explicit weight import for a new inference contract; no source training is implied."""

import copy
import json
from pathlib import Path

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import CanonicalExperiment, save_state, write_json


def import_base(source, output, *, sampling_steps):
    """Preserve a completed source and bind imported weights to a separate sampler run."""
    if (
        type(sampling_steps) is not int
        or not 2 <= sampling_steps <= source.cfg["model"]["training_timesteps"]
    ):
        raise ValueError("sampler steps must be an integer between 2 and training timesteps")
    output = Path(output).resolve()
    source_root = source.output.resolve()
    if output == source_root or source_root in output.parents or output in source_root.parents:
        raise ValueError("sampler import needs a separate output tree")
    checkpoint = source.output / "Base/best.pt"
    completion = source.output / "Base/complete.json"
    parent = json.loads(completion.read_text())
    digest = file_sha256(checkpoint)
    if (
        not parent["complete"]
        or parent["best_sha256"] != digest
        or parent["config_hash"] != source.config_hash
    ):
        raise ValueError("source checkpoint identity changed")
    model = source.load_model(checkpoint)
    origin = {
        "origin_kind": "authenticated_weight_import",
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": digest,
        "source_config_hash": source.config_hash,
        "source_complete_sha256": file_sha256(completion),
        "source_selected_step": parent["selected_step"],
        "original_sampling_steps": source.cfg["sampling_steps"],
        "sampling_steps": sampling_steps,
        "import_implementation_sha256": file_sha256(Path(__file__)),
    }
    cfg = {**copy.deepcopy(source.cfg), "sampling_steps": sampling_steps, "sampler_import": origin}
    experiment = CanonicalExperiment(cfg, source.data, output)
    directory = experiment.output / "Base"
    imported_path = directory / "best.pt"
    complete_path = directory / "complete.json"
    if complete_path.exists():
        record = json.loads(complete_path.read_text())
        if (
            record.get("complete") is not True
            or record["config_hash"] != experiment.config_hash
            or record["origin"] != origin
            or record["origin_kind"] != "authenticated_weight_import"
            or record["steps"] != 0
            or record["selected_step"] != 0
            or record["best_sha256"] != file_sha256(imported_path)
        ):
            raise ValueError("imported checkpoint identity changed")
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
            "origin_kind": "authenticated_weight_import",
            "config_hash": experiment.config_hash,
            "source_code_hash": experiment.source_code_hash,
            "origin": origin,
            "parent_sha256": digest,
            "steps": 0,
            "selected_step": 0,
            "noop": True,
            "seconds": 0.0,
            "best_sha256": file_sha256(imported_path),
            "policy": "Imported Base is a zero-update initialization, not a newly trained source phase.",
        },
    )
    return experiment
