"""Fixed raw alignment followed by an authenticated, trainable filtered endpoint."""

import json
from pathlib import Path
from time import perf_counter

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.post import CanonicalPost
from cases.canonical_extension.supplement_evaluation import evaluate_supplement
from cases.canonical_extension.training import write_json
from cases.canonical_filtered.experiment import import_filtered_alignment
from cases.canonical_sampler.experiment import import_base


def run_source(
    source,
    output,
    *,
    post_settings,
    grid,
    common_grids,
    frames,
    sampling_steps,
    archived_checkpoint=None,
):
    """Finish one declared acquisition and preserve four paired source controls."""
    if archived_checkpoint is not None:
        path = source.output / archived_checkpoint
        control = json.loads(path.with_name("complete.json").read_text())
        if control.get("complete") is not True or control["best_sha256"] != file_sha256(path):
            raise ValueError("completed authenticated archived control required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    raw = import_base(source, output / "raw", sampling_steps=sampling_steps)
    post = CanonicalPost(raw, post_settings, profile="alignment_v1")
    cuda = source.data.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        if (raw.output / "alignment_v1/Data/resume.pt").exists():
            raise ValueError("existing optimization requires separate resume review")
        pilot = post.train_child("Data", 0, max_updates=1)
        torch.cuda.synchronize()
        state = torch.load(
            raw.output / "alignment_v1/Data/resume.pt", map_location="cpu", weights_only=False
        )
        peak = torch.cuda.max_memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        gate = {
            "pilot": pilot,
            "step": state["step"],
            "peak_allocated_bytes": peak,
            "total_device_bytes": total,
            "headroom_bytes": 14 * 1024**3,
            "optimizer_checkpoint_sha256": file_sha256(raw.output / "alignment_v1/Data/resume.pt"),
        }
        write_json(output / "pilot.json", gate)
        if (
            pilot != {"complete": False, "step": 1}
            or state["step"] != 1
            or not state["optimizer_state"]["state"]
            or peak > total - 14 * 1024**3
        ):
            raise ValueError("owned first update must retain optimizer state and 14 GiB headroom")
        del state
    training_started = perf_counter()
    result = post.train_child("Data", 0)
    if not result["complete"] or result["steps"] != post_settings["steps"]:
        raise ValueError("full fixed alignment budget required")
    if cuda:
        torch.cuda.synchronize()
    training_invocation_seconds = perf_counter() - training_started
    filtered = import_filtered_alignment(raw, output / "filtered", grid=grid)
    evaluations = {}
    controls = [
        ("Frozen8", raw, "Base/best.pt", "raw", None),
        ("Frozen8+Filter", raw, "Base/best.pt", "smooth", grid),
        ("Aligned8", raw, "alignment_v1/Data/best.pt", "raw", None),
        ("Filtered8", filtered, "Base/best.pt", "raw", None),
    ]
    if archived_checkpoint is not None:
        controls += [
            ("ArchivedData", source, archived_checkpoint, "raw", None),
            ("ArchivedData+Filter", source, archived_checkpoint, "smooth", grid),
        ]
    for label, exp, checkpoint, mode, filter_grid in controls:
        path = output / "validation" / f"{label}.json"
        if cuda:
            torch.cuda.synchronize()
        tick = perf_counter()
        evaluate_supplement(
            exp,
            checkpoint,
            path,
            split="validation",
            mode=mode,
            grid=filter_grid,
            common_grids=common_grids,
            draws=2,
            batch_size=4,
            frames=frames,
        )
        if cuda:
            torch.cuda.synchronize()
        evaluations[label] = {
            "path": str(path),
            "sha256": file_sha256(path),
            "evaluation_invocation_seconds": perf_counter() - tick,
        }
    record = {
        "complete": True,
        "source_seed": source.cfg["seed"],
        "training": result,
        "evaluations": evaluations,
        "training_invocation_seconds_after_pilot": training_invocation_seconds,
        "total_invocation_seconds": perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "filtered_config_hash": filtered.config_hash,
        "filtered_import_sha256": file_sha256(filtered.output / "Base/complete.json"),
        "confirmation_claim": False,
    }
    write_json(output / "source_status.json", record)
    return record
