#!/usr/bin/env python3
"""Matched TRAIN800/J2 native member-risk banks under the original input law."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import torch
import yaml

from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.source import load_source_model, source_hashes
from scripts.posttraining import car_round9_train64_fields as engine


def concatenate(results):
    """Pool the saved condition rows, retaining the real final batch of 32."""
    per_condition = ("member_mse_model_units", "mean_output_mse_model_units", "unbiased_member_variance_model_units",
                     "member_mse_dataset_units_squared", "mean_output_mse_dataset_units_squared",
                     "unbiased_member_variance_dataset_units_squared", "sensor_error_sum_model_units", "sensor_counts")
    combined = {key: [row for batch in results for row in batch[key]] for key in per_condition}
    combined["max_member_identity_abs_error"] = max(item["max_member_identity_abs_error"] for item in results)
    if len(combined["member_mse_model_units"]) != 800:
        raise ValueError("the complete declared TRAIN800 panel is required")
    return combined


def run(args):
    if not os.environ.get("CAR_ROUND10_LEASE_TOKEN") or args.device.type != "cuda":
        raise ValueError("TRAIN800 generation requires the enclosing Round 10 GPU lease")
    if not 0 < args.condition_batch_size <= 8:
        raise ValueError("use the qualified native condition-batch cap of at most eight")
    cfg_path = args.config if args.config else args.run / "resolved_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    backend = engine.configure_backend(cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.time()
    receipt = {"schema": "car_round10_train800_field_probe_v1", "status": "failed", "test_locked": True,
        "config_sha256": digest(cfg_path), "lease_token": os.environ["CAR_ROUND10_LEASE_TOKEN"],
        "start_unix": began, "backend": backend, "device": str(args.device), "batches": []}
    dataset = None
    try:
        torch.set_num_threads(4)
        declaration = cfg["optimization"]["multitask"]["fidelity_budget"]["reference_artifact"]
        if digest(Path(declaration["path"])) != declaration["sha256"]:
            raise ValueError("frozen TRAIN reference changed")
        reference = json.loads(Path(declaration["path"]).read_text())
        panel = reference["risk_reference_panel"]
        manifest_path = Path(panel["draw_manifest"]["path"])
        if digest(manifest_path) != panel["draw_manifest"]["sha256"]:
            raise ValueError("TRAIN draw manifest changed")
        draws = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
        if panel["sample_count"] != 800 or panel["members"] != 2 or [row["count"] for row in draws] != [64]*12 + [32]:
            raise ValueError("original thirteen-batch TRAIN800/J2 panel required")
        for key in ("observations", "rollout", "observation_consistency"):
            if cfg[key] != reference["binding"][key]:
                raise ValueError("frozen training observation/member law changed: " + key)
        model, dataset, metadata = load_source_model(cfg, args.device)
        post_training_mode(model, cfg)
        model.rollout_context_cache = cfg["optimization"].get("rollout_execution", {}).get("context_cache", "none")
        if model.capabilities.structured_grid_required or cfg["model"].get("prior") != "rff":
            raise ValueError("this existing native adapter is qualified for the RFF provider")
        if (metadata["materialized_view_sha256"] != reference["binding"]["materialized_view_sha256"]
                or list(dataset.field_names) != panel["field_order"]
                or bool((dataset.physical_weights <= 0).any())):
            raise ValueError("SOURCE, field metadata or positive native physical mask differs")
        prior_identity = _digest(model.prior.state_dict())
        checkpoint = None
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            if checkpoint["global_step"] % 12 or checkpoint.get("source_hashes", {}).get("checkpoint") != source_hashes(cfg)["checkpoint"]:
                raise ValueError("checkpoint age or original SOURCE differs")
            model.load_state_dict(checkpoint["model"], strict=True)
            load_training_aux_state(model, checkpoint)
            if _digest(model.prior.state_dict()) != prior_identity:
                raise ValueError("child changed the frozen RFF prior")
            receipt.update(checkpoint_sha256=digest(args.checkpoint), reporting_epoch=checkpoint["global_step"]//12)
        baseline = json.loads(args.source_baseline.read_text()) if args.source_baseline else None
        binding = {"reference_sha256": declaration["sha256"], "manifest_sha256": panel["draw_manifest"]["sha256"],
            "source_checkpoint_sha256": source_hashes(cfg)["checkpoint"], "sample_ids": panel["sample_ids"],
            "field_order": list(dataset.field_names), "normalizer_sha256": dataset.normalizer.digest(),
            "native_points": dataset.physical_weights.numel(), "condition_batch_size": args.condition_batch_size}
        if baseline and (baseline.get("status") != "completed" or baseline.get("binding") != binding):
            raise ValueError("cached TRAIN800 SOURCE uses a different panel or law")
        receipt.update(binding=binding, members=2, observation_law=panel["observation_law"],
            semantics="Native physical member MSE; exact original padded observations and independent J2 RFF coefficients; one persisted bank per batch and endpoint.")
        results, cursor = [], 0
        for batch_index, draw in enumerate(draws):
            count = draw["count"]
            ids = panel["sample_ids"][cursor:cursor+count]
            indices = panel["sample_indices"][cursor:cursor+count]
            if draw["sample_ids"] != ids:
                raise ValueError("TRAIN condition order differs from the original manifest")
            source = build_training_batch_source(dataset, [indices], cfg, query_points=4096,
                device=args.device, start_step=draw["query_step"])
            try:
                selected = next(iter(source))
            finally:
                source.close()
            if list(selected.sample_ids) != ids or _digest(selected.metadata["query_indices"]) != draw["selected_sha256"]:
                raise ValueError("original selected support or condition identity differs")
            seed = int(draw["rollout_seed"])
            state = torch.Generator(device=args.device).manual_seed(seed).get_state()
            if hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest() != draw["first_member_generator_state_sha256"]:
                raise ValueError("original member stream differs")
            weights = engine.fixed_rff_weights(model, selected, seed, state)
            complete = engine.native_batch(selected, dataset, indices, cfg, args.device)
            bank_path = args.output / f"batch_{batch_index:02d}_predictions.pt"
            metrics = engine.evaluate(model, complete, dataset, cfg, seed, state, weights,
                condition_batch_size=args.condition_batch_size, prediction_path=bank_path)
            results.append(metrics)
            receipt["batches"].append({"batch": batch_index, "count": count, "sample_ids": ids,
                "observation_sha256": _digest([selected.obs_indices, selected.obs_field_ids, selected.obs_coords,
                                           selected.obs_values, selected.obs_valid_mask]),
                "rff_coefficients_sha256": _digest(weights), "selected_sha256": draw["selected_sha256"],
                "prediction_bank": {"path": str(bank_path.resolve()), "sha256": digest(bank_path)}})
            cursor += count
            del complete, selected, weights
        pooled = concatenate(results)
        if baseline:
            for old, new in zip(baseline["batches"], receipt["batches"], strict=True):
                for key in ("batch", "count", "sample_ids", "observation_sha256", "rff_coefficients_sha256", "selected_sha256"):
                    if old[key] != new[key]:
                        raise ValueError("cached SOURCE batch coupling differs: " + key)
        if args.checkpoint:
            receipt["child"] = pooled
            if baseline:
                receipt.update(SOURCE=baseline["SOURCE"], source_baseline_sha256=digest(args.source_baseline),
                               comparison=engine.compare(baseline["SOURCE"], pooled))
        else:
            receipt.update(SOURCE=pooled, reporting_epoch=0)
        torch.cuda.synchronize(args.device)
        receipt.update(status="completed", peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if dataset is not None:
            dataset.close()
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-began)
        atomic_json(args.output / "result.json", receipt)
    print(args.output / "result.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cfg = parser.add_mutually_exclusive_group(required=True)
    cfg.add_argument("--run", type=Path)
    cfg.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--condition-batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.source_baseline and not args.checkpoint:
        parser.error("SOURCE reuse requires a child checkpoint")
    run(args)


if __name__ == "__main__":
    main()
