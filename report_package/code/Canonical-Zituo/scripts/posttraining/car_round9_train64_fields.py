#!/usr/bin/env python3
"""Fixed TRAIN64 native-node field probe from the historical online input law.

The first TRAIN800 reference batch, its padded observations and J2 RFF
coefficients are reused for every model. Each call covers every native node,
using small condition batches. No SSS, VALIDATION or TEST scoring is performed,
and predictions are not exported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch
import yaml

from phycoflow_reconstruction.coherence.physical_risk import (
    physical_ensemble_risk,
    physical_field_mse,
)
from phycoflow_reconstruction.data.sensor_protocols import build_observation_batch
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.common import sensor_protocol_from_config
from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
from phycoflow_reconstruction.training.post_training import _conditional_draw_seed, _without_target
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.rollout import differentiable_reconstruction
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.source import load_source_model, source_hashes
from scripts.qualification.car_round7_executor import configure_backend


def native_batch(selected, dataset, sample_indices, cfg, device):
    """Keep the compact producer's actual padded online observation bytes."""
    samples = [dataset[int(index)] for index in sample_indices]
    manifest = {}
    for i, sample_id in enumerate(selected.sample_ids):
        valid = selected.obs_valid_mask[i].cpu()
        manifest[sample_id] = list(zip(selected.obs_indices[i].cpu()[valid].tolist(),
            selected.obs_field_ids[i].cpu()[valid].tolist(), strict=True))
    rebuilt = build_observation_batch(samples, sensor_protocol_from_config(cfg),
                                      query_points=None, manifest_indices=manifest).to(device)
    if rebuilt.sample_ids != selected.sample_ids:
        raise ValueError("native rebuild changed condition order")
    for i in range(len(selected.sample_ids)):
        old, new = selected.obs_valid_mask[i], rebuilt.obs_valid_mask[i]
        if int(old.sum()) != int(new.sum()):
            raise ValueError("native rebuild changed observation count")
        for name in ("obs_indices", "obs_field_ids", "obs_coords", "obs_values"):
            if not torch.equal(getattr(selected, name)[i][old], getattr(rebuilt, name)[i][new]):
                raise ValueError("native rebuild changed valid observation " + name)
    n = dataset.physical_weights.numel()
    expected = torch.arange(n, device=device)[None].expand(len(samples), -1)
    if (not bool(rebuilt.query_valid_mask.all()) or
            not torch.equal(rebuilt.metadata["query_indices"], expected)):
        raise ValueError("expected the ordered full native mask and coordinates")
    metadata = dict(rebuilt.metadata)
    metadata["protocol"] = selected.metadata["protocol"]
    result = replace(selected, query_coords=rebuilt.query_coords,
        query_valid_mask=rebuilt.query_valid_mask, target_fields=rebuilt.target_fields, metadata=metadata)
    result.validate()
    selected_ids = selected.metadata["query_indices"]
    field_ids = selected_ids.unsqueeze(-1).expand(-1, -1, selected.target_fields.shape[-1])
    coord_ids = selected_ids.unsqueeze(-1).expand(-1, -1, selected.query_coords.shape[-1])
    if (not torch.equal(torch.gather(result.target_fields, 1, field_ids), selected.target_fields)
            or not torch.equal(torch.gather(result.query_coords, 1, coord_ids), selected.query_coords)):
        raise ValueError("selected coordinates or target values differ from native support")
    return result


def make_generator(device, seed, member, first_state):
    generator = torch.Generator(device=device)
    if member == 0:
        generator.set_state(first_state)
    else:
        generator.manual_seed(_conditional_draw_seed(seed, member))
    return generator


def condition_slice(batch, start, stop):
    """Slice conditions only, retaining each original padded observation row."""
    count = len(batch.sample_ids)
    def sliced(value):
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == count:
            return value[start:stop]
        if isinstance(value, dict):
            return {key:sliced(item) for key,item in value.items()}
        return value
    return replace(batch, obs_coords=batch.obs_coords[start:stop], obs_values=batch.obs_values[start:stop],
        obs_field_ids=batch.obs_field_ids[start:stop], obs_valid_mask=batch.obs_valid_mask[start:stop],
        obs_indices=batch.obs_indices[start:stop], query_coords=batch.query_coords[start:stop],
        query_valid_mask=batch.query_valid_mask[start:stop], target_fields=batch.target_fields[start:stop],
        sample_ids=batch.sample_ids[start:stop], logical_shapes=batch.logical_shapes[start:stop],
        metadata=sliced(batch.metadata))


@torch.no_grad()
def fixed_rff_weights(model, selected, seed, first_state):
    """Reproduce and verify the exact full-B64 prior coefficients, separately for J2."""
    device = selected.query_coords.device
    result = []
    for member in range(2):
        generator = make_generator(device, seed, member, first_state)
        weights = torch.randn(len(selected.sample_ids), model.num_fields, model.prior.n_features,
            device=device, dtype=selected.query_coords.dtype, generator=generator)
        generator = make_generator(device, seed, member, first_state)
        actual = model.sample_source(_without_target(selected), generator=generator)
        reproduced = torch.einsum("bnf,bcf->bnc", model.prior._features(selected.query_coords), weights)
        torch.testing.assert_close(reproduced, actual, rtol=1e-6, atol=1e-7)
        result.append(weights)
    return result


@torch.no_grad()
def evaluate(model, batch, dataset, cfg, seed, first_state, weights, *, condition_batch_size,
             prediction_path=None):
    device = batch.query_coords.device
    n, j, count = dataset.physical_weights.numel(), 2, len(batch.sample_ids)
    members, original_prior = [], model._sample_prior
    try:
        for member in range(j):
            pieces = []
            for start in range(0, count, condition_batch_size):
                stop = min(count, start+condition_batch_size)
                subset = condition_slice(batch, start, stop)
                current_weights = weights[member][start:stop]
                def fixed_prior(self, coordinates, generator, current_weights=current_weights):
                    return torch.einsum("bnf,bcf->bnc", self.prior._features(coordinates), current_weights)
                model._sample_prior = MethodType(fixed_prior, model)
                generator = make_generator(device, seed, member, first_state)
                prediction = differentiable_reconstruction(model, _without_target(subset),
                    steps=int(cfg["rollout"]["steps"]), solver=cfg["rollout"]["solver"], generator=generator,
                    observation_config=dict(cfg["observation_consistency"]))
                if prediction.shape[1] != n:
                    raise ValueError("native call did not cover the entire physical grid")
                pieces.append(prediction)
            members.append(torch.cat(pieces, dim=0))
    finally:
        model._sample_prior = original_prior
    members = torch.stack(members, dim=1)
    truth = batch.target_fields
    if prediction_path is not None:
        # Optional persistence reuses these same endpoints; it adds no draws,
        # model calls or metric pass to the historical probe.
        with Path(prediction_path).open("xb") as stream:
            torch.save({"schema": "native_j2_training_law_prediction_bank_v1",
                        "sample_ids": list(batch.sample_ids), "members": members.cpu(),
                        "reference": truth.cpu(), "physical_weights": dataset.physical_weights.cpu(),
                        "field_order": list(dataset.field_names), "units": "model_normalized_field_units"}, stream)
    mass = torch.as_tensor(dataset.physical_weights, dtype=members.dtype, device=device)
    member_mse = physical_ensemble_risk(members, truth, mass, metric="member_mse")
    mean_mse = physical_field_mse(members.mean(1), truth, mass)
    unbiased_variance = physical_field_mse(members[:, 0], members[:, 1], mass) / 2
    if not torch.allclose(member_mse, mean_mse + 0.5 * unbiased_variance, rtol=2e-5, atol=1e-8):
        raise ValueError("J2 member/mean/variance identity failed")
    count, _, fields = members.shape[0], members.shape[2], members.shape[3]
    obs_count = torch.zeros((count, fields), device=device, dtype=torch.int64)
    sensor_sum = torch.zeros((count, fields), device=device, dtype=members.dtype)
    for row in range(count):
        valid = batch.obs_valid_mask[row]
        ids, field = batch.obs_indices[row][valid], batch.obs_field_ids[row][valid]
        residual = members[row, :, ids, field] - batch.obs_values[row][valid, 0][None]
        sensor_sum[row].scatter_add_(0, field, residual.square().mean(0))
        obs_count[row].scatter_add_(0, field, torch.ones_like(field, dtype=torch.int64))
    scale_squared = dataset.normalizer.scale.to(device=device, dtype=members.dtype).square()
    pooled_counts = obs_count.sum(0)
    pooled_sensor = sensor_sum.sum(0) / pooled_counts.clamp_min(1)
    return {"member_mse_model_units": member_mse.cpu().double().tolist(),
        "mean_output_mse_model_units": mean_mse.cpu().double().tolist(),
        "unbiased_member_variance_model_units": unbiased_variance.cpu().double().tolist(),
        "member_mse_dataset_units_squared": (member_mse * scale_squared).cpu().double().tolist(),
        "mean_output_mse_dataset_units_squared": (mean_mse * scale_squared).cpu().double().tolist(),
        "unbiased_member_variance_dataset_units_squared": (unbiased_variance * scale_squared).cpu().double().tolist(),
        "sensor_error_sum_model_units": sensor_sum.cpu().double().tolist(),
        "sensor_counts": obs_count.cpu().tolist(),
        "pooled_sensor_mse_model_units": [float(pooled_sensor[i]) if pooled_counts[i] else None for i in range(fields)],
        "pooled_sensor_mse_dataset_units_squared": [float(pooled_sensor[i]*scale_squared[i]) if pooled_counts[i] else None for i in range(fields)],
        "max_member_identity_abs_error": float((member_mse-mean_mse-0.5*unbiased_variance).abs().max())}


def compare(source, candidate):
    src = torch.tensor(source["member_mse_model_units"], dtype=torch.float64).mean(0)
    child = torch.tensor(candidate["member_mse_model_units"], dtype=torch.float64).mean(0)
    if bool((src <= 0).any()):
        raise ValueError("same-law SOURCE field risk must be positive")
    return {"source_pooled_member_mse_model_units": src.tolist(),
        "child_pooled_member_mse_model_units": child.tolist(), "child_over_source": (child/src).tolist(),
        "child_minus_1p10_source": (child-1.1*src).tolist(),
        "source_pooled_member_mse_dataset_units_squared": torch.tensor(source["member_mse_dataset_units_squared"], dtype=torch.float64).mean(0).tolist(),
        "child_pooled_member_mse_dataset_units_squared": torch.tensor(candidate["member_mse_dataset_units_squared"], dtype=torch.float64).mean(0).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--source-baseline", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=torch.device, required=True)
    p.add_argument("--condition-batch-size", type=int, default=4)
    args = p.parse_args()
    if (not os.environ.get("CAR_ROUND9_LEASE_TOKEN") or args.device.type != "cuda"
            or not 0 < args.condition_batch_size <= 8 or (args.source_baseline and not args.checkpoint)):
        p.error("preparation lease, CUDA, condition batch size <=8 and checkpoint for reused baseline required")
    cfg_path = args.run / "resolved_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    backend = configure_backend(cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    receipt = {"schema":"car_round9_train64_field_probe_v1", "status":"failed", "test_locked":True,
        "device":str(args.device), "device_name":torch.cuda.get_device_name(args.device),
        "lease_token":os.environ["CAR_ROUND9_LEASE_TOKEN"], "config_sha256":digest(cfg_path), "backend":backend}
    source = dataset = None
    try:
        torch.set_num_threads(4)
        reference = cfg["optimization"]["multitask"]["fidelity_budget"]["reference_artifact"]
        reference_path = Path(reference["path"])
        if digest(reference_path) != reference["sha256"]:
            raise ValueError("TRAIN law reference bytes changed")
        reference_data = json.loads(reference_path.read_text())
        panel = reference_data["risk_reference_panel"]
        for key in ("observations", "rollout", "observation_consistency"):
            if cfg[key] != reference_data["binding"][key]:
                raise ValueError("TRAIN law differs from frozen reference: " + key)
        if panel["sample_count"] != 800 or panel["members"] != 2:
            raise ValueError("original TRAIN800/J2 law required")
        manifest_path = Path(panel["draw_manifest"]["path"])
        if digest(manifest_path) != panel["draw_manifest"]["sha256"]:
            raise ValueError("TRAIN reference draw manifest changed")
        with manifest_path.open() as stream:
            original = json.loads(stream.readline())
        ids, indices = panel["sample_ids"][:64], panel["sample_indices"][:64]
        if original["sample_ids"] != ids or original["count"] != 64:
            raise ValueError("first TRAIN64 differs from reference manifest")
        seed = int(original["rollout_seed"])
        model, dataset, metadata = load_source_model(cfg, args.device)
        post_training_mode(model, cfg)
        model.rollout_context_cache = cfg["optimization"].get("rollout_execution", {}).get("context_cache", "none")
        if model.capabilities.structured_grid_required or cfg["model"].get("prior") != "rff":
            raise ValueError("expected the actual RFF query provider")
        if metadata["materialized_view_sha256"] != reference_data["binding"]["materialized_view_sha256"]:
            raise ValueError("materialized SOURCE differs from reference")
        if list(dataset.field_names) != panel["field_order"] or bool((dataset.physical_weights <= 0).any()):
            raise ValueError("field order or declared positive-mass native mask differs")
        source = build_training_batch_source(dataset, [indices], cfg, query_points=4096,
                                              device=args.device, start_step=original["query_step"])
        selected = next(iter(source))
        if list(selected.sample_ids) != ids or _digest(selected.metadata["query_indices"]) != original["selected_sha256"]:
            raise ValueError("original TRAIN64 or selected geometry differs")
        state = torch.Generator(device=args.device).manual_seed(seed).get_state()
        state_sha = hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
        if state_sha != original["first_member_generator_state_sha256"]:
            raise ValueError("first member generator state differs from reference manifest")
        weights = fixed_rff_weights(model, selected, seed, state)
        prior_sha = _digest(model.prior.state_dict())
        complete = native_batch(selected, dataset, indices, cfg, args.device)
        obs_sha = _digest([selected.obs_indices, selected.obs_field_ids, selected.obs_coords,
                           selected.obs_values, selected.obs_valid_mask])
        binding = {"reference_sha256":reference["sha256"], "manifest_sha256":panel["draw_manifest"]["sha256"],
            "source_checkpoint_sha256":source_hashes(cfg)["checkpoint"], "sample_ids":ids,
            "observation_sha256":obs_sha, "selected_sha256":original["selected_sha256"],
            "first_member_generator_state_sha256":state_sha, "second_member_seed":_conditional_draw_seed(seed, 1),
            "native_points":dataset.physical_weights.numel(), "condition_batch_size":args.condition_batch_size,
            "prior_state_sha256":prior_sha, "rff_coefficients_sha256":_digest(weights),
            "field_order":list(dataset.field_names), "normalizer_sha256":dataset.normalizer.digest()}
        receipt.update(binding=binding, observation_law=panel["observation_law"], members=2,
            semantics="Full-native calls in condition batches; physical masses and identical original B64 RFF coefficients with the same padded online observations for SOURCE and child.",
            model_units="squared normalized field units", dataset_units="original dataset units are unspecified")
        if args.source_baseline:
            baseline = json.loads(args.source_baseline.read_text())
            if baseline.get("status") != "completed" or baseline["binding"] != binding:
                raise ValueError("same-law SOURCE baseline does not match")
            source_result = baseline["SOURCE"]
            receipt["source_baseline_sha256"] = digest(args.source_baseline)
        else:
            source_result = evaluate(model, complete, dataset, cfg, seed, state, weights, condition_batch_size=args.condition_batch_size)
        receipt["SOURCE"] = source_result
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            if checkpoint["global_step"] % 12:
                raise ValueError("checkpoint is not at a complete reporting epoch")
            model.load_state_dict(checkpoint["model"], strict=True)
            load_training_aux_state(model, checkpoint)
            if _digest(model.prior.state_dict()) != prior_sha:
                raise ValueError("child changed the saved RFF prior state")
            child = evaluate(model, complete, dataset, cfg, seed, state, weights, condition_batch_size=args.condition_batch_size)
            receipt.update(child=child, checkpoint_sha256=digest(args.checkpoint),
                reporting_epoch=int(checkpoint["global_step"])//12,
                comparison=compare(source_result, child))
        torch.cuda.synchronize(args.device)
        receipt.update(status="completed", peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if source is not None:
            source.close()
        if dataset is not None:
            dataset.close()
        receipt["wall_seconds"] = time.monotonic()-began
        atomic_json(args.output / "result.json", receipt)
    print(args.output / "result.json", flush=True)


if __name__ == "__main__":
    main()
