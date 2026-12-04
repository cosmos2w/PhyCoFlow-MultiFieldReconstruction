#!/usr/bin/env python3
"""One disposable SOURCE and age-100 AdamW action with matched finite replays.

Reuses the frozen TRAIN64, online observation builder, endpoint boundary,
coherence samplers and field quadrature. Same-draw and independent-draw
before/after measurements have their own exact gradients. The model, optimizer,
sampler, PI and RNG snapshots are restored; no trajectory is advanced.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch
import yaml

from phycoflow_reconstruction.coherence.adaptive_fitting import validate_bank_target_binding
from phycoflow_reconstruction.coherence.compose import three_family_order
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.fidelity_budget import _budget_from_state
from phycoflow_reconstruction.training.fidelity_quadrature import rotating_field_risks
from phycoflow_reconstruction.training.gradient_balance import _assign_flat_gradient
from phycoflow_reconstruction.training.gradients import stable_clip_grad_norm_
from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
from phycoflow_reconstruction.training.multitask import EndpointBoundary, OuterAggregator
from phycoflow_reconstruction.training.post_training import (
    _coherence_objective,
    _scheduled_model_lr,
)
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
from phycoflow_reconstruction.training.source import set_trainable_scope, source_hashes
from phycoflow_reconstruction.training.update_budget import post_training_steps_per_epoch
from scripts.qualification.car_round5_panel_replay import independent_query, load_context
from scripts.qualification.car_round7_executor import configure_backend


def production_runtime(config, model, dataset, initial):
    """Reconstruct the saved runtime with the production trainer's settings."""
    settings = config["coherence"]["scalable_anchored_coherence"]
    allocation = settings.get("allocation", {})
    artifacts = initial.artifacts
    provenance = artifacts["provenance"]
    runtime = ScalableRuntime(artifacts, initial.families,
        steps_per_epoch=post_training_steps_per_epoch(config, len(dataset)),
        expected_provenance=provenance, seed=int(config["runtime"].get("seed", 42)) + 800048,
        scoring_mode="conditional" if model.capabilities.generative else "deterministic",
        allocation_mode=allocation.get("mode"), uniform_epochs=int(allocation.get("uniform_epochs", 0)),
        condition_query_groups=int(settings.get("condition_query_groups", 1)),
        scale_objective=settings.get("scale_objective", "composite"),
        scale_joint_kappa=settings.get("scale_joint_kappa", 1.0))
    declaration = settings["common_prefit"]
    path = Path(declaration["path"])
    if digest(path) != declaration["sha256"]:
        raise ValueError("common prefit artifact hash mismatch")
    prefit = json.loads(path.read_text())
    binding = prefit.get("binding", {})
    for key in ("source_checkpoint_sha256", "normalizer_sha256", "support_sha256", "field_order", "sample_ids"):
        if binding.get(key) != provenance.get(key):
            raise ValueError(f"common prefit binding differs: {key}")
    validate_bank_target_binding(binding, runtime.bank)
    runtime.calibration.load_prefit(prefit)
    return runtime


def observe(model, batch, dataset, runtime, config, *, seed, step, family_order, scales, parameters, gradients):
    """Use the production endpoint and risk path under the currently bound query."""
    device = batch.query_coords.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    boundary = EndpointBoundary() if gradients else None
    losses, endpoint = {}, {}
    with torch.set_grad_enabled(gradients):
        _, _ = _coherence_objective(model, batch, runtime.families,
            {name: None for name in runtime.families}, config, step=step,
            generator=torch.Generator(device=device).manual_seed(seed),
            family_scales=scales, family_losses=losses, endpoint_context=endpoint,
            scalable_runtime=runtime, scalable_probe=False, endpoint_boundary=boundary)
        if len(endpoint["members"]) != 2:
            raise ValueError("the real Round 8 J2 contract is required")
        risks, complement = rotating_field_risks(model, endpoint, dataset,
            config, absolute_step=step, rollout_seed=seed, device=device, endpoint_boundary=boundary)
        risk = risks.mean(0)
        calibrated = {name: losses[name] * scales[name] * float(getattr(runtime.families[name], "family_weight", 1.0))
                      for name in family_order}
        result = {"family_values": {name: float(calibrated[name].detach()) for name in family_order},
            "field_risk": risk.detach().cpu().double().tolist(),
            "sample_ids": list(endpoint["coupling_selected_batch"].sample_ids),
            "observation_sha256": _digest([batch.obs_indices, batch.obs_field_ids, batch.obs_coords,
                                          batch.obs_values, batch.obs_valid_mask]),
            "selected_sha256": _digest(endpoint["query_indices"]),
            "complement_sha256": _digest(complement),
            "member_generator_sha256": endpoint["rollout_generator_state_sha256"],
            "query_sha256": _digest(asdict(runtime.batch))}
        snapshot = {"members": torch.stack(endpoint["members"], dim=1).detach().cpu(),
                    "truth": endpoint["target"].detach().cpu(),
                    "masses": endpoint["measure"]["generated_weights"].detach().cpu()}
        if gradients:
            family_rows = boundary.rows([calibrated[name] for name in family_order], parameters,
                                        chunk_size=2).detach().cpu()
            field_rows = boundary.rows(list(risk.unbind()), parameters, chunk_size=1,
                                       include_complement=True).detach().cpu()
        else:
            family_rows = field_rows = None
    return result, family_rows, field_rows, snapshot


def summarize(before, after, family_rows, field_rows, displacement, family_order, first, last):
    for key in ("sample_ids", "observation_sha256", "selected_sha256", "complement_sha256",
                "member_generator_sha256", "query_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"before/after {key} changed")
    delta = displacement.double()
    family_prediction = family_rows.double() @ delta
    field_prediction = field_rows.double() @ delta
    if not torch.equal(first["truth"], last["truth"]) or not torch.equal(first["masses"], last["masses"]):
        raise ValueError("physical endpoint truth or masses changed")
    x, change = first["members"].double(), (last["members"]-first["members"]).double()
    mean, common_change = x.mean(1), change.mean(1)
    spread, centered_change = x-mean[:, None], change-common_change[:, None]
    weights = first["masses"].double()[..., None]
    mean_error = mean-first["truth"].double()
    mean_denominator = (weights*mean_error.square()).sum((0, 1))
    spread_denominator = (weights[:, None]*spread.square()).sum((0, 1, 2))
    mean_projection = (weights*common_change*mean_error).sum((0, 1)) / mean_denominator.clamp_min(1e-30)
    spread_projection = (weights[:, None]*centered_change*spread).sum((0, 1, 2)) / spread_denominator.clamp_min(1e-30)
    return {"before": before, "after": after,
        "family_first_order_delta": dict(zip(family_order, family_prediction.tolist())),
        "family_finite_delta": {name: after["family_values"][name]-before["family_values"][name]
                                for name in family_order},
        "field_first_order_delta": field_prediction.tolist(),
        "field_finite_delta": [b-a for a,b in zip(before["field_risk"], after["field_risk"], strict=True)],
        "endpoint_finite_change": {"mean_error_projection_fraction": mean_projection.tolist(),
            "spread_projection_fraction": spread_projection.tolist(),
            "definition": "physical selected-mass projection of actual endpoint change onto prior mean-minus-truth and centered spread; finite response, not a new objective"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    args = parser.parse_args()
    reserved_epochs = float(os.environ.get("CAR_ROUND9_EPOCH_RESERVATION", "0"))
    if (not os.environ.get("CAR_ROUND9_LEASE_TOKEN") or args.device.type != "cuda"
            or not math.isfinite(reserved_epochs) or reserved_epochs < 1):
        parser.error("Round 9 preparation lease with >=1 reserved epoch exposure and CUDA required")
    cfg_path = args.run / "resolved_config.yaml"
    backend = configure_backend(yaml.safe_load(cfg_path.read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    receipt = {"schema": "car_round9_adam_replay_v1", "status": "failed", "test_locked": True,
        "scope": "one B64 matched TRAIN action each at SOURCE and BaseShape100; separate independent observations, members, descriptor and complement draws; no model training",
        "lease_token": os.environ["CAR_ROUND9_LEASE_TOKEN"], "config_sha256": digest(cfg_path),
        "checkpoint_sha256": digest(args.checkpoint), "device": str(args.device),
        "device_name": torch.cuda.get_device_name(args.device), "backend": backend}
    dataset = None
    sources = []
    try:
        torch.set_num_threads(4)
        cfg, model, dataset, panel, initial_runtime, scales = load_context(cfg_path, args.device)
        post_training_mode(model, cfg)
        set_trainable_scope(model, cfg["trainable"])
        runtime = production_runtime(cfg, model, dataset, initial_runtime)
        receipt["runtime_identity"] = {"steps_per_epoch": runtime.steps_per_epoch,
            "scoring_mode": runtime.scoring_mode, "allocation_mode": runtime.allocation_mode,
            "uniform_epochs": runtime.uniform_epochs, "condition_query_groups": runtime.condition_query_groups,
            "scale_objective": runtime.scale_objective, "scale_joint_kappa": runtime.scale_joint_kappa,
            "artifact_sha256": runtime.artifacts["sha256"],
            "adaptive_bank_sha256": runtime.bank["sha256"] if runtime.bank is not None else None}
        if cfg["optimization"]["multitask"]["family_scalarization"]["method"] != "none":
            raise ValueError("separate calibrated family rows required")
        if cfg["optimization"]["multitask"]["fidelity_budget"]["metric"] != "physical_member_mse_model_units":
            raise ValueError("saved member-MSE field contract required")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["global_step"] != 1200 or checkpoint["external_policy"]["completed_updates"] != 1200:
            raise ValueError("expected retained age-100 checkpoint")
        source_checkpoint_path = args.run / "checkpoints/epoch_000.pt"
        source_checkpoint = torch.load(source_checkpoint_path, map_location="cpu", weights_only=False)
        if (source_checkpoint["global_step"] != 0
                or source_checkpoint["external_policy"]["completed_updates"] != 0
                or _digest(source_checkpoint["model"]) != panel["parameter_buffer_sha256"]):
            raise ValueError("epoch-zero checkpoint is not the immutable materialized SOURCE")
        budget = _budget_from_state(checkpoint["external_policy"]["reference"])
        if (tuple(budget.field_names) != tuple(dataset.field_names) or checkpoint["family_scales"] != scales
                or source_checkpoint["family_scales"] != scales
                or source_checkpoint["external_policy"]["reference"] != checkpoint["external_policy"]["reference"]):
            raise ValueError("saved field order or family scales changed")
        parameters = [p for p in model.parameters() if p.requires_grad]
        names = [name for name,p in model.named_parameters() if p.requires_grad]
        expected_names = json.loads((args.run / "artifacts/trainable_parameters.json").read_text())["names"]
        if names != expected_names:
            raise ValueError("trainable parameter ordering changed")
        family_order = three_family_order(runtime.families)
        if _digest(model.state_dict()) != _digest(source_checkpoint["model"]):
            raise ValueError("loaded SOURCE differs from the epoch-zero checkpoint")
        batches = []
        for start_step in (0, 1):
            source = build_training_batch_source(dataset, [panel["sample_indices"][:64]], cfg,
                query_points=4096, device=args.device, start_step=start_step)
            sources.append(source)
            batch = next(iter(source))
            if list(batch.sample_ids) != panel["sample_ids"][:64]:
                raise ValueError("predeclared TRAIN64 identities differ")
            batches.append(batch)
        opt = cfg["optimization"]
        receipt.update(field_order=list(dataset.field_names), sample_ids=panel["sample_ids"][:64],
            source_identity=source_hashes(cfg), source_epoch0_checkpoint_sha256=digest(source_checkpoint_path),
            family_order=list(family_order), results={},
            interpretation="Local first-order parameter products versus finite AdamW changes; not a learned trajectory or held-out result.")
        for name in ("SOURCE", "MemberMSE_BaseShape_epoch100"):
            mature = name != "SOURCE"
            state = checkpoint if mature else source_checkpoint
            model.load_state_dict(state["model"], strict=True)
            load_training_aux_state(model, state)
            runtime.load_state_dict(deepcopy(state["scalable_runtime"]))
            step = 1200 if mature else 0
            if runtime.step != step:
                raise ValueError("saved descriptor sampler age differs")
            snapshot_model = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            snapshot_aux = (deepcopy(model.training_aux_state_dict())
                            if callable(getattr(model, "training_aux_state_dict", None)) else None)
            snapshot_runtime = deepcopy(runtime.state_dict())
            cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state(args.device).clone()
            pi_state = deepcopy(state["external_policy"])
            multipliers = torch.tensor(pi_state["multipliers"], dtype=torch.float64, device=args.device)
            optimizer = torch.optim.AdamW(parameters, lr=float(opt["lr"]),
                weight_decay=float(opt.get("weight_decay", 0.0)), betas=tuple(opt.get("adam_betas", (0.9, 0.999))))
            optimizer.load_state_dict(deepcopy(state["optimizer"]))
            learning_rate = _scheduled_model_lr(opt, step, 12)
            for group in optimizer.param_groups:
                group["lr"] = float(opt["lr"] if learning_rate is None else learning_rate)
            optimizer_before = deepcopy(optimizer.state_dict())
            runtime.begin_step(step)
            original_query = runtime.batch
            independent = independent_query(runtime, step + 91293)
            seeds = (int(cfg["runtime"]["seed"]) + 1_000_003 + step,
                     int(cfg["runtime"]["seed"]) + 9_000_019 + step)
            steps = (step, step + 90_001)
            before, family_rows, field_rows, snapshots_before = [], [], [], []
            for index, query in enumerate((original_query, independent)):
                runtime.batch = query
                value, family, field, snapshot = observe(model, batches[index], dataset, runtime, cfg, seed=seeds[index],
                    step=steps[index], family_order=family_order, scales=scales, parameters=parameters, gradients=True)
                before.append(value); family_rows.append(family); field_rows.append(field); snapshots_before.append(snapshot)
            for key in ("observation_sha256", "complement_sha256", "member_generator_sha256", "query_sha256"):
                if before[0][key] == before[1][key]:
                    raise ValueError("independent diagnostic did not change " + key)
            aggregator = OuterAggregator({"method": "torchjd_config"})
            matrix = family_rows[0].to(args.device, dtype=torch.float64)
            direction, _ = aggregator(matrix)
            direction = direction / budget.objective_scale
            factors = multipliers / torch.as_tensor(budget.denominators, dtype=torch.float64, device=args.device)
            direction = direction + factors @ field_rows[0].to(args.device, dtype=torch.float64)
            prior = torch.cat([parameter.detach().reshape(-1).cpu() for parameter in parameters])
            _assign_flat_gradient(parameters, direction)
            clip = stable_clip_grad_norm_(parameters, float(opt["grad_clip"]))
            optimizer.step()
            posterior = torch.cat([parameter.detach().reshape(-1).cpu() for parameter in parameters])
            displacement = posterior-prior
            after, snapshots_after = [], []
            for index, query in enumerate((original_query, independent)):
                runtime.batch = query
                value, _, _, snapshot = observe(model, batches[index], dataset, runtime, cfg, seed=seeds[index],
                    step=steps[index], family_order=family_order, scales=scales, parameters=parameters, gradients=False)
                after.append(value); snapshots_after.append(snapshot)
            result = {"learning_rate": optimizer.param_groups[0]["lr"],
                "initial_multipliers": multipliers.cpu().tolist(), "clip_input_norm": float(clip),
                "displacement_norm": float(displacement.double().norm()),
                "same_draw": summarize(before[0], after[0], family_rows[0], field_rows[0], displacement, family_order, snapshots_before[0], snapshots_after[0]),
                "independent_draw": summarize(before[1], after[1], family_rows[1], field_rows[1], displacement, family_order, snapshots_before[1], snapshots_after[1])}
            # Restore the disposable working objects explicitly and check their
            # identities, including optimizer state and RNG, before returning.
            runtime.batch = original_query
            runtime.finish_step(False)
            runtime.load_state_dict(snapshot_runtime)
            model.load_state_dict(snapshot_model, strict=True)
            if snapshot_aux is not None:
                model.load_training_aux_state_dict(snapshot_aux)
            optimizer.load_state_dict(optimizer_before)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, args.device)
            result["restoration"] = {"model": _digest(model.state_dict()) == _digest(snapshot_model),
                "sampler": _digest(runtime.state_dict()) == _digest(snapshot_runtime),
                "optimizer": _digest(optimizer.state_dict()) == _digest(optimizer_before),
                "cpu_rng": torch.equal(torch.get_rng_state(), cpu_rng),
                "cuda_rng": torch.equal(torch.cuda.get_rng_state(args.device), cuda_rng),
                "pi_state": "copied and never advanced"}
            if not all(v is True for k,v in result["restoration"].items() if k != "pi_state"):
                raise ValueError("disposable replay restoration failed")
            receipt["results"][name] = result
        receipt["status"] = "completed"
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for source in sources:
            source.close()
        if dataset is not None:
            dataset.close()
        receipt["wall_seconds"] = time.monotonic()-start
        atomic_json(args.output / "receipt.json", receipt)
    print(args.output / "receipt.json", flush=True)


if __name__ == "__main__":
    main()
