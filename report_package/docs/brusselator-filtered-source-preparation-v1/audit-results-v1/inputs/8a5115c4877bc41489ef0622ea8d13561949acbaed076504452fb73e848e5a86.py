"""Verified Stage-II validation evidence; fresh-confirmation inference is separate."""

import hashlib
import json
import math
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import torch
from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_family_run import candidate_grid
from scale_family_selection import select_validation_candidates
from scale_mechanism import mechanism_matrix


def verified_validation_rows(runs, names):
    """Read existing evaluations, requiring the current operator and declared samples."""
    runs, names = [Path(p).resolve() for p in runs], list(names)
    if not runs or len(set(runs)) != len(runs) or not names or len(set(names)) != len(names):
        raise ValueError("distinct nonempty runs and checkpoint names are required")
    operator_hash = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(name).read_bytes()
            for name in (
                "scale_evaluate.py",
                "scale_metrics.py",
                "physical_metrics.py",
                "physics.py",
                "scale_data.py",
                "scale_streaming.py",
                "scale_model.py",
            )
        )
    ).hexdigest()
    rows, provenance, all_cells, seeds = [], [], set(), set()
    for run in runs:
        resolved = json.loads((run / "resolved_config.json").read_text())
        cfg = resolved["config"]
        if cfg["seed"] in seeds:
            raise ValueError("source seeds must be distinct")
        seeds.add(cfg["seed"])
        with h5py.File(PROJECT / cfg["dataset"], "r") as handle:
            trajectories = list(map(int, handle["splits/validation"][:]))
            frames = np.linspace(
                1, handle["fields"].shape[1] - 2, cfg["evaluation_snapshots"]
            ).astype(int)
        cells = set(
            product([cfg["seed"]], trajectories, map(int, frames), range(cfg["evaluation_draws"]))
        )
        if not cells:
            raise ValueError("nonempty validation split and sampling grid are required")
        all_cells.update(cells)
        for name in names:
            path = run / name
            if not (path.parent / "complete.json").exists():
                raise ValueError(f"incomplete checkpoint: {path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["config_hash"] != resolved["config_hash"]:
                raise ValueError("checkpoint configuration mismatch")
            step = state["step"]
            if not isinstance(step, int) or isinstance(step, bool) or step < 0:
                raise ValueError("invalid checkpoint step")
            if name.startswith("post_family_v1/"):
                completion = json.loads((path.parent / "complete.json").read_text())
                protocol = json.loads((path.parent.parent / "protocol.json").read_text())
                post_hash = hashlib.sha256(
                    json.dumps(protocol, sort_keys=True).encode()
                ).hexdigest()
                source_hash = file_sha256(run / "Base/best.pt")
                if (
                    completion["post_hash"] != post_hash
                    or completion["source_hash"] != source_hash
                    or state["source_hash"] != source_hash
                    or protocol["source_hash"] != source_hash
                    or protocol["config_hash"] != resolved["config_hash"]
                    or protocol["settings"]["matrix_sha256"]
                    != file_sha256(run / "post_family_v1/matrix.json")
                ):
                    raise ValueError("child completion/source/protocol mismatch")
                expected_step = (
                    completion["selected_step"] if path.name == "best.pt" else completion["steps"]
                )
                if step != expected_step or completion["steps"] != cfg["post_steps"]:
                    raise ValueError("child completion step mismatch")
            del state
            identity = {
                "checkpoint_sha256": file_sha256(path),
                "config_hash": resolved["config_hash"],
                "source_hash": operator_hash,
                "split": "validation",
                "steps": cfg["sampling_steps"],
                "snapshots": cfg["evaluation_snapshots"],
                "draws": cfg["evaluation_draws"],
                "legacy": False,
            }
            cache = (
                run
                / "static_evaluation"
                / (
                    f"{name.replace('/', '_')}_validation_s{identity['steps']}"
                    f"_f{identity['snapshots']}_d{identity['draws']}.json"
                )
            )
            record = json.loads(cache.read_text())
            if record["identity"] != identity:
                raise ValueError(f"evaluation identity mismatch: {cache}")
            block = record["rows"]
            observed = {(r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in block}
            if observed != cells or len(block) != len(cells) or {r["arm"] for r in block} != {name}:
                raise ValueError(f"incomplete or mismatched validation samples: {cache}")
            metadata = {
                "arm",
                "seed",
                "trajectory",
                "frame",
                "draw",
                "selected_step",
                "native_grid",
            }
            for row in block:
                if row["selected_step"] != step:
                    raise ValueError("evaluation checkpoint step mismatch")
                metrics = {key: value for key, value in row.items() if key not in metadata}
                if not {"normalized_mse", "vorticity_relative_l2"} <= metrics.keys() or any(
                    not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
                    for v in metrics.values()
                ):
                    raise ValueError("missing or nonfinite validation metrics")
            rows.extend(block)
            provenance.append(
                {
                    "run": str(run),
                    "checkpoint": name,
                    "checkpoint_sha256": identity["checkpoint_sha256"],
                    "evaluation": str(cache),
                    "evaluation_sha256": file_sha256(cache),
                    "operator_sha256": operator_hash,
                }
            )
    return rows, provenance, all_cells


def freeze_validation_selection(runs, output, b_definition):
    """Freeze complete best/final evidence and shared choices; never read test caches."""
    runs, output = [Path(p).resolve() for p in runs], Path(output)
    grid = candidate_grid(b_definition)
    manifests, common, common_cfg = [], None, None
    for run in runs:
        path = run / "post_family_v1/matrix.json"
        manifest = json.loads(path.read_text())
        resolved = json.loads((run / "resolved_config.json").read_text())
        cfg = resolved["config"]
        if (
            manifest["b_definition"] != b_definition
            or manifest["b_factors"] != mechanism_matrix()[b_definition]
            or manifest["candidates"] != grid
            or manifest["config_hash"] != resolved["config_hash"]
            or manifest["source_hash"] != file_sha256(run / "Base/best.pt")
            or manifest["protocol_sha256"]
            != file_sha256(PROJECT.parents[1] / "docs/kolmogorov-family-protocol.md")
            or manifest["dns_audit_sha256"]
            != file_sha256((PROJECT / cfg["dataset"]).parent / "dns_audit.json")
        ):
            raise ValueError("family source/grid/protocol manifest mismatch")
        if not manifest["source_files"] or any(
            file_sha256(Path(__file__).with_name(name)) != digest
            for name, digest in manifest["source_files"].items()
        ):
            raise ValueError("family implementation manifest mismatch")
        comparable = {k: v for k, v in manifest.items() if k not in {"source_hash", "config_hash"}}
        comparable_cfg = {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}}
        if common is not None and (comparable != common or comparable_cfg != common_cfg):
            raise ValueError("source cohorts do not share the same scientific protocol")
        common, common_cfg = comparable, comparable_cfg
        manifests.append(
            {
                "run": str(run),
                "matrix_sha256": file_sha256(path),
                "resolved_config_sha256": file_sha256(run / "resolved_config.json"),
            }
        )
    best = [entry["checkpoint"] for entry in grid.values()]
    final = [str(Path(name).with_name("last.pt")) for name in best]
    rows, provenance, cells = verified_validation_rows(runs, ["Base/best.pt", *best, *final])
    selected = select_validation_candidates(
        [r for r in rows if r["arm"] in best], b_definition, cells
    )
    result = {
        "selection": selected,
        "source_manifests": manifests,
        "provenance": provenance,
        "analysis_sources": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "scale_family_report.py",
                "scale_family_selection.py",
                "analyze_canonical.py",
            )
        },
        "scientific_goal_complete": False,
        "fresh_confirmation_evaluated": False,
        "interpretation": "Development-only selection; no test superiority or equivalence inferred.",
    }
    destination = output / "selection.json"
    if destination.exists() and json.loads(destination.read_text()) != result:
        raise ValueError("frozen selection changed; preserve the previous evidence")
    write_json(destination, result)
    write_json(output / "validation_rows.json", rows)
    return result
