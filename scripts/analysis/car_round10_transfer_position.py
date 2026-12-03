#!/usr/bin/env python3
"""Score fixed TRAIN800/J4 position from completed, matched transfer banks.

The immutable SOURCE feature/score cache is shared by endpoints. No model
inference, refitting, persistence evaluation, or parameter VJP occurs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np
import torch

from phycoflow_reconstruction.coherence.families.topology.geometry import (
    build_physical_cell_overlap_map,
    rasterize_fields,
)
from phycoflow_reconstruction.coherence.query_sampling import SharedQuerySampler
from phycoflow_reconstruction.coherence.shape_compute import LazyPooledShape
from scripts.analysis.car_round8_position_readout import feature_triplet, historical_ph
from scripts.posttraining import car_round10_transfer as transfer
from scripts.posttraining.assess_car_round7 import (
    checked,
    digest,
    load,
    read_row,
    ref,
    verify_bank,
    verify_selected_reference,
    write,
)

KINDS = ("self", "mutual")
MATCH_TENSORS = ("truth_model", "coordinates_model", "coordinates_raw", "native_masses",
                 "obs_indices", "obs_values", "obs_fields", "normalizer_offset", "normalizer_scale")


def row_identity(row):
    """Bind the same fields that matched_rows compares, including tensor layout."""
    h = hashlib.sha256()
    metadata = {key: row[key] for key in ("sample_id", "sample_index", "member_seeds")}
    h.update(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    for key in MATCH_TENSORS:
        value = row[key].detach().cpu().contiguous()
        h.update(json.dumps([key, str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


class _CachedPosition:
    def __init__(self, position):
        self.distance = position.distance

    @staticmethod
    def features(value, queries):
        return value


class _CachedShape:
    """Let the existing fair-triplet routine operate on already frozen features."""
    def __init__(self, position):
        self.position = _CachedPosition(position)

    @staticmethod
    def _filtration_bank(value, queries):
        return value


def cached_triplet(shape, members, target, queries, kind_weights):
    if len(members) != 4:
        raise ValueError("four independent cached member features required")
    return feature_triplet(_CachedShape(shape.position), members, None, queries, kind_weights,
                           target_features=target)


def feature(shape, fields, queries):
    return shape.position.features(shape._filtration_bank(fields, queries), queries).detach().cpu()


def pack_components(ph, selected, native, unit):
    result = {}
    for kind in KINDS:
        position = np.asarray(selected[kind], dtype=np.float64)
        native_position = np.asarray(native[kind], dtype=np.float64)
        ph_value = np.asarray(ph[kind], dtype=np.float64)
        arrays = (position, native_position, ph_value)
        if any(a.shape != (3,) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("finite PH/location A/R/S triplets required")
        if any(not np.isclose(a[0] - a[1], a[2], rtol=1e-6, atol=1e-8) for a in arrays):
            raise ValueError("PH/location A/R/S does not reconstruct")
        normalized = position / unit
        result[kind] = {
            "ph_ARS": ph_value.tolist(),
            "location_ARS": position.tolist(),
            "location_unit_matched_ARS": normalized.tolist(),
            "combined_ARS": (0.5 * (ph_value + normalized)).tolist(),
            "native_location_ARS": native_position.tolist(),
            "native_location_unit_matched_ARS": (native_position / unit).tolist(),
        }
    return result


def load_frozen_observer(plan, spec, panel, source):
    fit = load(checked(plan["position_fit"]))
    if (fit.get("schema") != "car_round8_train_position_fit_v1" or fit.get("status") != "completed"
            or fit.get("test_locked") is not True or fit.get("members") != 4
            or fit.get("sample_ids") != panel["sample_ids"]):
        raise ValueError("matching frozen TRAIN800/J4 positional fit required")
    for name, expected in (("panel", spec["panel"]), ("source_native_receipt", spec["source_native_receipt"]),
                           ("source_selected_receipt", plan["source_selected"]),
                           ("core", spec["core"]), ("prefit", spec["prefit"])):
        if fit["inputs"][name] != expected:
            raise ValueError(f"positional fit binding differs: {name}")
        checked(expected)
    family_manifest = load(checked(spec["core_manifest"]))
    if fit["inputs"]["topology_artifact"]["sha256"] != family_manifest["coherence_family_state_sha256s"]["topology"]:
        raise ValueError("positional topology and assessment family differ")
    core = torch.load(checked(fit["artifact"]), map_location="cpu", weights_only=True)
    shape = LazyPooledShape.from_state_dict(core["shape_artifact"])
    if shape.position is None or not math.isclose(shape.position.unit, float(fit["location_unit"]), rel_tol=1e-12):
        raise ValueError("frozen positional observation or unit differs")
    topology = torch.load(checked(fit["inputs"]["topology_artifact"]), map_location="cpu", weights_only=True)
    if (topology["units"] != "model_units"
            or float(topology["config"]["filtration"]["smoothing_sigma"]) != 0.
            or topology["config"]["geometry"]["periodic"] or shape.periodic):
        raise ValueError("frozen positional raster requires model units, zero smoothing and nonperiodic geometry")
    raster_state = topology["state_dict"]
    if not torch.allclose(raster_state["grid_coordinates"].double(), shape.position.state["coordinates"].double()):
        raise ValueError("frozen positional and topology raster coordinates differ")
    contract = load(checked(spec["assessment_contract"]))
    sampler = SharedQuerySampler(source["field_order"], seed=int(contract["shape_query_seed"]), epsilon=1.)
    batches = []
    for _ in range(8):
        batches.append(sampler.draw())
        sampler.finish()
    queries = shape.compile_queries(tuple(batches))
    kind_weights = {kind: float(topology["config"]["components"][kind]["weight"]) for kind in KINDS}
    if any(not math.isfinite(x) or x < 0 for x in kind_weights.values()):
        raise ValueError("finite nonnegative physical Shape weights required")
    return fit, shape, raster_state, batches, queries, kind_weights


def sparse_raster(fields, state, shape):
    return rasterize_fields(fields, state["neighbor_indices"],
                            state["neighbor_weights"].to(fields), shape.position.grid_shape)


def native_raster(fields, mapping):
    return rasterize_fields(fields, mapping.neighbor_indices,
                            mapping.neighbor_weights.to(fields), mapping.grid_shape)


def native_mapping(row, shape):
    coordinates = row["coordinates_raw"]
    mapping = build_physical_cell_overlap_map(coordinates, torch.arange(len(coordinates)),
                                               grid_shape=shape.position.grid_shape)
    if not torch.allclose(mapping.grid_coordinates.double(), shape.position.state["coordinates"].double()):
        raise ValueError("native physical raster differs from frozen positional raster")
    return mapping


def cache_binding(plan, spec, source, fit, batches, kind_weights):
    code_paths = {
        "cache_and_adapter": Path(__file__),
        "position_readout": ROOT / "scripts/analysis/car_round8_position_readout.py",
        "shape": ROOT / "src/phycoflow_reconstruction/coherence/shape_compute.py",
        "position": ROOT / "src/phycoflow_reconstruction/coherence/positional_shape.py",
        "geometry": ROOT / "src/phycoflow_reconstruction/coherence/families/topology/geometry.py",
        "query_sampling": ROOT / "src/phycoflow_reconstruction/coherence/query_sampling.py",
    }
    return {
        "panel": spec["panel"], "source_native": spec["source_native_receipt"],
        "source_selected": plan["source_selected"], "source_baseline": plan["source_baseline"],
        "position_fit": plan["position_fit"], "position_artifact": fit["artifact"],
        "topology_artifact": fit["inputs"]["topology_artifact"],
        "assessment_contract": spec["assessment_contract"], "core": spec["core"],
        "field_order": source["field_order"], "physical_mask": spec["physical_mask"],
        "query_batches": json.loads(json.dumps([asdict(batch) for batch in batches])),
        "kind_weights": kind_weights, "computation_sha256": {name: digest(path) for name, path in code_paths.items()},
    }


def build_source_cache(cache, binding, panel, source, baseline, source_native_path,
                       source_selected_path, source_selected, shape, state, queries, weights):
    cache.mkdir(parents=True, exist_ok=False)
    began, cpu = time.perf_counter(), time.process_time()
    query = torch.as_tensor(panel["query_indices"], dtype=torch.long)
    rows, mapping, fixed_coordinates = [], None, None
    with torch.no_grad():
        for index, sid in enumerate(panel["sample_ids"]):
            native = read_row(source_native_path, source, index)
            selected = read_row(source_selected_path, source_selected, index)
            verify_selected_reference(native, selected, query)
            if mapping is None:
                mapping = native_mapping(native, shape)
                fixed_coordinates = native["coordinates_raw"].clone()
            elif not torch.equal(native["coordinates_raw"], fixed_coordinates):
                raise ValueError("SOURCE native geometry varies across the fixed panel")
            baseline_path = Path(binding["source_baseline"]["path"]).parent / f"{index:04d}.pt"
            if digest(baseline_path) != baseline["files_sha256"][index]:
                raise ValueError(f"SOURCE baseline row changed: {baseline_path}")
            baseline_row = torch.load(baseline_path, map_location="cpu", weights_only=True)
            if baseline_row["sample_id"] != sid:
                raise ValueError("SOURCE baseline condition differs")
            target_selected = feature(shape, sparse_raster(selected["truth_model"], state, shape), queries)
            target_native = feature(shape, native_raster(native["truth_model"], mapping), queries)
            members_selected = torch.stack([feature(shape, sparse_raster(x, state, shape), queries)
                                            for x in selected["members_model"]])
            members_native = torch.stack([feature(shape, native_raster(x, mapping), queries)
                                          for x in native["members_model"]])
            selected_values = cached_triplet(shape, members_selected, target_selected, queries, weights)
            native_values = cached_triplet(shape, members_native, target_native, queries, weights)
            row = {"sample_id": sid, "selected_target": target_selected, "native_target": target_native,
                   "selected_members": members_selected, "native_members": members_native,
                   "matched_identity": {"selected": row_identity(selected), "native": row_identity(native)},
                   "source_scores": pack_components(historical_ph(baseline_row["scores"]),
                                                    selected_values, native_values, shape.position.unit)}
            path = cache / f"{index:04d}.pt"
            torch.save(row, path)
            rows.append(digest(path))
    manifest = {"schema": "car_round10_transfer_source_position_cache_v1", "status": "completed",
                "split": "train", "members": 4, "sample_ids": panel["sample_ids"], "binding": binding,
                "location_unit": shape.position.unit, "files_sha256": rows, "test_locked": True,
                "definition": "Frozen SOURCE target/member features and selected/native location A/R/S; SOURCE PH comes from immutable baseline rows.",
                "timing": {"wall_seconds": time.perf_counter() - began, "cpu_seconds": time.process_time() - cpu}}
    write(cache / "manifest.json", manifest)
    return manifest


def open_source_cache(cache, binding, panel, shape):
    path = cache / "manifest.json"
    if not path.is_file():
        raise ValueError("incomplete SOURCE position cache; preserve and inspect its partial rows")
    manifest = load(path)
    if (manifest.get("schema") != "car_round10_transfer_source_position_cache_v1"
            or manifest.get("status") != "completed" or manifest.get("split") != "train"
            or manifest.get("test_locked") is not True or manifest.get("members") != 4
            or manifest.get("sample_ids") != panel["sample_ids"] or manifest.get("binding") != binding
            or manifest.get("location_unit") != shape.position.unit
            or len(manifest.get("files_sha256", [])) != len(panel["sample_ids"])):
        raise ValueError("SOURCE position cache scientific binding differs")
    return manifest


def cached_row(cache, manifest, index, sid):
    path = cache / f"{index:04d}.pt"
    if digest(path) != manifest["files_sha256"][index]:
        raise ValueError(f"SOURCE position cache row changed: {path}")
    row = torch.load(path, map_location="cpu", weights_only=True)
    if row["sample_id"] != sid or len(row["selected_members"]) != 4 or len(row["native_members"]) != 4:
        raise ValueError("SOURCE position cache member or condition identity differs")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("positive CPU thread count required")
    if os.environ.get("CAR_ROUND10_LEASE_TOKEN"):
        raise ValueError("release the GPU lease before CPU-only position scoring")
    torch.set_num_threads(args.threads)
    started, cpu = time.perf_counter(), time.process_time()
    attempt = args.attempt.resolve(strict=True)
    output = attempt / "position_readout.json"
    if output.exists():
        raise FileExistsError(output)
    plan, spec, panel, source = transfer.context(attempt)
    campaign = Path(spec["campaign_root"]).resolve(strict=True)
    cache = args.source_cache.resolve()
    if not cache.is_relative_to(campaign / "cache") or cache == campaign / "cache":
        raise ValueError("SOURCE position cache must belong to the DATA2 Round 10 campaign cache")
    generation = load(attempt / "generation_result.json")
    assessment_path = attempt / "result/assessment.json"
    assessment = load(assessment_path)
    completed = load(attempt / "transfer_result.json")
    if (generation.get("status") != "completed" or generation.get("plan") != ref(attempt / "plan.json")
            or completed.get("status") != "completed" or completed.get("plan") != ref(attempt / "plan.json")
            or completed.get("assessment") != ref(assessment_path) or assessment.get("status") != "completed"
            or assessment.get("test_locked") is not True or assessment.get("split") != "train"
            or assessment.get("members") != 4 or assessment.get("sample_ids") != panel["sample_ids"]
            or assessment.get("field_order") != source["field_order"] or assessment.get("spec") != plan["spec"]
            or assessment.get("physical_mask") != spec["physical_mask"]
            or assessment.get("source_native") != spec["source_native_receipt"]
            or assessment.get("source_selected") != plan["source_selected"]
            or assessment.get("source_baseline") != plan["source_baseline"]):
        raise ValueError("completed matched TRAIN transfer assessment and bank bindings required")
    bank_paths, bank_receipts = {}, {}
    for support in ("native", "selected"):
        bank_paths[support], bank_receipts[support] = verify_bank(
            checked(generation["banks"][support]), spec, panel, source, support)
        if assessment["child_" + support] != generation["banks"][support]:
            raise ValueError(f"assessment {support} bank differs from generation")
        if (bank_receipts[support]["checkpoint_sha256"] != plan["checkpoint"]["sha256"]
                or bank_receipts[support]["run_config_sha256"] != spec["run_config"]["sha256"]):
            raise ValueError(f"{support} checkpoint or configuration differs")
    source_native_path = checked(spec["source_native_receipt"])
    source_selected_path, source_selected = verify_bank(checked(plan["source_selected"]), spec, panel, source, "selected")
    if source_selected["checkpoint_sha256"] != spec["source_checkpoint"]["sha256"]:
        raise ValueError("SOURCE selected bank is not the original SOURCE")
    baseline = load(checked(plan["source_baseline"]))
    if (baseline.get("schema") != "car_round7_source_baseline_v1" or baseline.get("status") != "completed"
            or baseline.get("test_locked") is not True or baseline.get("members") != 4
            or baseline.get("sample_ids") != panel["sample_ids"]
            or baseline.get("source_native") != spec["source_native_receipt"]
            or baseline.get("source_selected") != plan["source_selected"]
            or baseline.get("binding") != transfer.engine.baseline_binding(spec)
            or len(baseline.get("files_sha256", [])) != len(panel["sample_ids"])):
        raise ValueError("immutable matched SOURCE baseline required")
    fit, shape, state, batches, queries, weights = load_frozen_observer(plan, spec, panel, source)
    binding = cache_binding(plan, spec, source, fit, batches, weights)
    built_cache = not cache.exists()
    if built_cache:
        manifest = build_source_cache(cache, binding, panel, source, baseline, source_native_path,
                                      source_selected_path, source_selected, shape, state, queries, weights)
    else:
        manifest = open_source_cache(cache, binding, panel, shape)
    query = torch.as_tensor(panel["query_indices"], dtype=torch.long)
    records, mapping = [], None
    with torch.no_grad():
        for index, sid in enumerate(panel["sample_ids"]):
            base = cached_row(cache, manifest, index, sid)
            native = read_row(bank_paths["native"], bank_receipts["native"], index)
            selected = read_row(bank_paths["selected"], bank_receipts["selected"], index)
            verify_selected_reference(native, selected, query)
            if any(row_identity(row) != base["matched_identity"][support]
                   for support, row in (("native", native), ("selected", selected))):
                raise ValueError(f"candidate/reference row identity differs: {sid}")
            if mapping is None:
                mapping = native_mapping(native, shape)
            sparse_members = [sparse_raster(x, state, shape) for x in selected["members_model"]]
            native_members = [native_raster(x, mapping) for x in native["members_model"]]
            selected_values = feature_triplet(shape, sparse_members, None, queries, weights,
                                              target_features=base["selected_target"])
            native_values = feature_triplet(shape, native_members, None, queries, weights,
                                            target_features=base["native_target"])
            source_ph = historical_ph(assessment["per_condition_scores"]["SOURCE"][index])
            if any(not np.allclose(source_ph[kind], base["source_scores"][kind]["ph_ARS"], rtol=1e-6, atol=1e-8)
                   for kind in KINDS):
                raise ValueError(f"assessment SOURCE PH differs from immutable baseline: {sid}")
            candidate_ph = historical_ph(assessment["per_condition_scores"]["candidate"][index])
            candidate = pack_components(candidate_ph, selected_values, native_values, shape.position.unit)
            records.append({"sample_id": sid, "models": {"SOURCE": base["source_scores"], "candidate": candidate}})
    result = {"schema": "car_round10_transfer_position_v1", "status": "completed", "label": plan["label"],
              "epoch": plan["epoch"], "split": "train", "members": 4, "sample_ids": panel["sample_ids"],
              "location_unit": shape.position.unit, "kind_weights": weights, "records": records,
              "query_batches": binding["query_batches"],
              "queries": [{"category": q[0], "fields": q[1], "signs": q[2], "line": q[3], "weight": q[4]} for q in queries],
              "definition": "A/R/S with J4 unordered-pair denominator J*(J-1); selected PH and half(PH+location/unit), plus raw and normalized selected/native location.",
              "inputs": {"plan": ref(attempt / "plan.json"), "assessment": ref(assessment_path),
                         "source_cache": ref(cache / "manifest.json"), "position_fit": plan["position_fit"],
                         "script": ref(Path(__file__))},
              "source_cache_created": built_cache, "additional_inference": False,
              "additional_persistence_calls": 0, "test_locked": True,
              "timing": {"wall_seconds": time.perf_counter() - started,
                         "cpu_seconds": time.process_time() - cpu, "threads": args.threads}}
    write(output, result)
    print(output, flush=True)


if __name__ == "__main__":
    main()
