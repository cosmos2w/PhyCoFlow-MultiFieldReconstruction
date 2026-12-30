"""Partition normal pytest collection without maintaining a test allowlist."""

import hashlib
import json
from pathlib import Path

# Keep modules together for fixture lifetime. Balance the slow training and
# fresh-process modules using Actions timings from runs 52192350528 and 52389288863.
_GROUPS = {
    "training-1": ("topology_posttraining", "spatial_observation"),
    "training-2": ("scalable_post_training_integration", "voronoi_cnn"),
    "training-3": ("exhaustive_scale_fork", "latent_fm_process_resume", "adaptive_campaign",
                   "diffusion_reconstruct"),
    "training-4": ("topology_subset", "direct_resume_process", "posttraining_runtime_horizon",
                   "coherence_contracts"),
}
_HISTORY = {"conditional_state_source_compatibility", "empirical_teacher", "scalable_queries"}
SHARDS = ("history", *_GROUPS)


def matrix(full: bool, parameters: bool) -> list[str]:
    if full:
        return ["config", *SHARDS]
    return ["config"] if parameters else []


def shard_for(path: Path) -> str:
    name = path.stem.removeprefix("test_")
    if name.startswith(("car_", "round")) or name in _HISTORY:
        return "history"
    for shard, names in _GROUPS.items():
        if name in names:
            return shard
    # New modules always run. Do not use Python's per-process hash seed.
    digest = hashlib.sha256(path.name.encode()).digest()
    return tuple(_GROUPS)[int.from_bytes(digest[:4], "big") % len(_GROUPS)]


def pytest_addoption(parser):
    parser.addoption("--cpu-shard", choices=SHARDS, required=True)


def pytest_collection_modifyitems(config, items):
    shard = config.getoption("--cpu-shard")
    selected, other = [], []
    for item in items:
        (selected if shard_for(item.path) == shard else other).append(item)
    config.hook.pytest_deselected(items=other)
    items[:] = selected


if __name__ == "__main__":
    import sys

    print("shards=" + json.dumps(matrix(sys.argv[1] == "true", sys.argv[2] == "true")))
