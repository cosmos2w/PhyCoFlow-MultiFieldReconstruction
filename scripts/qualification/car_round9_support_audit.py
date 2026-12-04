#!/usr/bin/env python3
"""Compare a paired online TRAIN member on S, S-union-C and native support.

The same padded observations, explicit member RNG state, RFF prior realization,
coordinates, masks, solver and cotangent are used within each comparison.
This is a one-condition operator/gradient diagnostic, not a population score.
Run only inside the Round 9 preparation lease.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch
import yaml

from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.fidelity_quadrature import complement_indices
from phycoflow_reconstruction.training.post_training import (
    _conditional_draw_seed,
    _slice_batch,
    _without_target,
)
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.rollout import (
    differentiable_reconstruction,
    subset_query_batch,
)
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.source import (
    load_source_model,
    set_trainable_scope,
    source_hashes,
)
from scripts.qualification.car_round7_executor import configure_backend
from scripts.qualification.car_round7_support_fixture import support_batch


def comparison(reference, current, reference_repeat, current_repeat):
    reference, current = reference.double(), current.double()
    reference_repeat, current_repeat = reference_repeat.double(), current_repeat.double()
    delta = current-reference
    floor = torch.maximum((reference-reference_repeat).abs(), (current-current_repeat).abs())
    tolerance = 5 * floor + 1e-6 + 1e-5 * torch.maximum(reference.abs(), current.abs())
    norm = reference.norm()
    return {"max_abs": float(delta.abs().max()), "l2_abs": float(delta.norm()),
            "relative_l2": float(delta.norm()/norm) if norm > 0 else None,
            "repeat_floor_l2": float(floor.norm()),
            "within_repeatability_tolerance": bool((delta.abs() <= tolerance).all()),
            "tolerance": "5*max(elementwise repeat differences)+1e-6+1e-5*max(abs(values))"}


def rng_for(member, state, seed, device):
    generator = torch.Generator(device=device)
    if member == 0:
        generator.set_state(state)
    else:
        generator.manual_seed(_conditional_draw_seed(seed, member))
    return generator


def endpoint(model, batch, selected_positions, state, seed, member, cfg, params, cotangent=None):
    device = batch.query_coords.device
    generator = rng_for(member, state, seed, device)
    with torch.no_grad():
        prior = model.sample_source(_without_target(batch), generator=generator)[:, selected_positions].detach().cpu()
    generator = rng_for(member, state, seed, device)
    prediction = differentiable_reconstruction(model, _without_target(batch),
        steps=int(cfg["rollout"]["steps"]), solver=cfg["rollout"]["solver"], generator=generator,
        observation_config=dict(cfg["observation_consistency"]))[:, selected_positions]
    if cotangent is None:
        return prediction.detach(), prior, None
    gradient = torch.autograd.grad((prediction * cotangent).sum(), params, allow_unused=True)
    flattened = torch.cat([(torch.zeros_like(parameter) if value is None else value).detach().reshape(-1).cpu()
                           for parameter, value in zip(params, gradient, strict=True)])
    return prediction.detach().cpu(), prior, flattened


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed Round 8 BaseShape run")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Its immutable age-100 endpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    args = parser.parse_args()
    if not os.environ.get("CAR_ROUND9_LEASE_TOKEN") or args.device.type != "cuda":
        parser.error("a Round 9 preparation lease and runtime CUDA device are required")
    cfg_path = args.run / "resolved_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    backend = configure_backend(cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    receipt = {"schema": "car_round9_support_audit_v1", "status": "failed", "test_locked": True,
        "scope": "One first-TRAIN64 online-observation condition; J2 support and selected-coordinate parameter VJP, no training",
        "device": str(args.device), "device_name": torch.cuda.get_device_name(args.device),
        "lease_token": os.environ["CAR_ROUND9_LEASE_TOKEN"], "backend": backend,
        "config_sha256": digest(cfg_path), "child_checkpoint_sha256": digest(args.checkpoint)}
    dataset = source = None
    try:
        torch.set_num_threads(4)
        model, dataset, metadata = load_source_model(cfg, args.device)
        post_training_mode(model, cfg)
        set_trainable_scope(model, cfg["trainable"])
        model.rollout_checkpointing = True
        model.rollout_context_cache = cfg["optimization"].get("rollout_execution", {}).get("context_cache", "none")
        if model.capabilities.structured_grid_required or cfg["model"].get("prior") != "rff":
            raise ValueError("this fixture requires the actual query model and RFF prior")
        names, params = zip(*[(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad])
        reference = cfg["coherence"]["scalable_anchored_coherence"]["common_core"]
        panel_path = Path(reference["source_panel_path"])
        if digest(panel_path) != reference["source_panel_sha256"]:
            raise ValueError("TRAIN SOURCE panel changed")
        panel = torch.load(panel_path, map_location="cpu", weights_only=True)
        if (len(panel["sample_ids"]) != 800 or panel["source_weight_view_sha256"] != metadata["materialized_view_sha256"]
                or panel["parameter_buffer_sha256"] != _digest(model.state_dict())):
            raise ValueError("materialized SOURCE or TRAIN800 mismatch")
        source = build_training_batch_source(dataset, [panel["sample_indices"][:64]], cfg,
            query_points=4096, device=args.device, start_step=0)
        original = _slice_batch(next(iter(source)), 1)
        if list(original.sample_ids) != panel["sample_ids"][:1]:
            raise ValueError("first declared TRAIN64 condition changed")
        seed = int(cfg["runtime"]["seed"]) + 1_000_003
        generator = torch.Generator(device=args.device).manual_seed(seed)
        selected = subset_query_batch(original, int(cfg["coherence"]["compute_budget"]["point_count"]),
                                      generator=generator)
        state = generator.get_state().clone()
        indices = selected.metadata["query_indices"].cpu()[0]
        n = dataset.physical_weights.numel()
        settings = cfg["optimization"]["multitask"]["fidelity_budget"]["rotating_complement"]
        if len(indices) != 4096 or settings["points"] != 512:
            raise ValueError("expected the existing Q4096 plus C512 law")
        complement = complement_indices(indices[None], n, 512, seed=settings["seed"], absolute_step=0)[0]
        sample = dataset[int(panel["sample_indices"][0])]
        union = support_batch(selected, sample, torch.cat([indices, complement]), cfg, args.device)
        native = support_batch(selected, sample, torch.arange(n), cfg, args.device)
        selected_positions = torch.arange(len(indices), device=args.device)
        native_positions = indices.to(args.device)
        if (not torch.equal(selected.target_fields, union.target_fields[:, selected_positions])
                or not torch.equal(selected.target_fields, native.target_fields[:, native_positions])):
            raise ValueError("reference values differ across support")
        mass = torch.as_tensor(dataset.physical_weights, device=args.device, dtype=selected.target_fields.dtype)
        weights = mass[indices.to(args.device)] / mass.sum()
        receipt.update(sample_id=selected.sample_ids[0], train64_sample_ids=panel["sample_ids"][:64],
            observation_protocol="original first online TRAIN batch including exact padding and mask",
            observation_sha256={key: _digest(getattr(selected, key)) for key in
                ("obs_indices", "obs_field_ids", "obs_coords", "obs_values", "obs_valid_mask")},
            selected_indices_sha256=_digest(indices), complement_indices_sha256=_digest(complement),
            initial_generator_state_sha256=hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest(),
            seed=seed, second_member_seed=_conditional_draw_seed(seed, 1),
            selected_sites=len(indices), complement_sites=len(complement), native_sites=n,
            physical_mass_sum=float(mass.sum()), selected_mass_fraction=float(weights.sum()),
            field_order=list(dataset.field_names), source_identity=source_hashes(cfg),
            trainable_parameter_names_sha256=_digest(names), results={})
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if int(checkpoint["global_step"]) != 1200:
            raise ValueError("expected the retained 100-epoch/1200-action child")
        for label in ("SOURCE", "MemberMSE_BaseShape_epoch100"):
            if label != "SOURCE":
                model.load_state_dict(checkpoint["model"], strict=True)
            torch.cuda.reset_peak_memory_stats(args.device)
            members = []
            for member in range(2):
                initial, _, _ = endpoint(model, selected, selected_positions, state, seed, member, cfg, params)
                # Freeze the physical-risk cotangent from this member's selected
                # endpoint; applying exactly that tensor isolates the model VJP.
                cotangent = (2 * (initial-selected.target_fields) * weights[None, :, None] /
                             selected.target_fields.shape[-1]).detach()
                outcomes = {}
                for name, batch, positions in (("selected", selected, selected_positions),
                        ("selected_union_complement", union, selected_positions),
                        ("native", native, native_positions)):
                    first = endpoint(model, batch, positions, state, seed, member, cfg, params, cotangent)
                    second = endpoint(model, batch, positions, state, seed, member, cfg, params, cotangent)
                    outcomes[name] = (first, second)
                base, base_repeat = outcomes["selected"]
                result = {"member": member, "cotangent_definition": "2*(selected member-truth)*physical selected mass/native total mass/field count",
                          "cotangent_sha256": _digest(cotangent), "comparisons": {}}
                for name in ("selected_union_complement", "native"):
                    current, current_repeat = outcomes[name]
                    result["comparisons"][name] = {
                        "prior_at_selected": comparison(base[1], current[1], base_repeat[1], current_repeat[1]),
                        "value_at_selected": comparison(base[0], current[0], base_repeat[0], current_repeat[0]),
                        "physically_weighted_parameter_vjp": comparison(base[2], current[2], base_repeat[2], current_repeat[2])}
                members.append(result)
            torch.cuda.synchronize(args.device)
            receipt["results"][label] = {"members": members,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)}
        receipt["status"] = "completed"
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if source is not None:
            source.close()
        if dataset is not None:
            dataset.close()
        receipt["wall_seconds"] = time.monotonic()-start
        atomic_json(args.output / "receipt.json", receipt)
    print(args.output / "receipt.json", flush=True)


if __name__ == "__main__":
    main()
