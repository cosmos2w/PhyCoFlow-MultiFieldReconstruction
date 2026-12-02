"""Cached, training-observation-law SOURCE calibration for a point model."""
from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import torch

from ..data.physical_measure import batch_measure_context
from ..data.training_batches import build_training_batch_source
from .coherence_sampling import _family_context, _preserved_rng
from .fidelity_budget import FidelityBudget
from .fidelity_quadrature import rotating_field_risks
from .post_training import _query_digest, _without_target
from .retention import post_training_mode
from .rollout import differentiable_reconstruction, subset_query_batch
from .run_store import file_sha256
from .scalable_runtime import ScalableRuntime


def calibrate_cached_point_source(model, dataset, families, config, family_scales, device,
                                  runtime, source_panel_path, output_path):
    """Fit C0 and selected/complement risk on one matched TRAIN condition panel.

    The fitting panel's fixed T256 observations are deliberately not reused:
    these endpoints use the training observation-count distribution. Each
    selected endpoint is generated once and supplies both C0 and field risk;
    the rotating complement is a distinct query support for those observations.
    """
    began = perf_counter()
    source_panel_path, output_path = Path(source_panel_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    panel = torch.load(source_panel_path, map_location="cpu", weights_only=True)
    fidelity = config["optimization"]["multitask"]["fidelity_budget"]
    compute = config["coherence"]["compute_budget"]
    if (model.capabilities.generative or model.capabilities.structured_grid_required
            or panel.get("schema") != "car_source_panel_v1"
            or panel.get("members_count") != 1
            or panel.get("provenance") != runtime.artifacts["provenance"]
            or fidelity.get("metric") != "physical_member_mse_model_units"
            or fidelity.get("reference_law") != "training_selected_complement_v1"
            or not fidelity.get("rotating_complement")
            or len(panel.get("sample_indices", ())) != math.ceil(.1 * len(dataset))
            or panel.get("sample_ids") != panel["provenance"]["sample_ids"]):
        raise ValueError("matched genuine J1 TRAIN SOURCE panel and training field law required")
    batch_size = int(compute["batch_size"])
    indices = panel["sample_indices"]
    batches = [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]
    with _preserved_rng(device):
        source = build_training_batch_source(dataset, batches, config,
                                             query_points=int(compute["point_count"]),
                                             device=device, start_step=0)
    seed = int(fidelity.get("calibration_seed", 700103))
    records, ids, queries = [], [], []
    risk_sum, coherence_sum, samples = None, 0., 0
    try:
        post_training_mode(model, config)
        with _preserved_rng(device), torch.no_grad():
            for index, complete in enumerate(source):
                generator = torch.Generator(device=device).manual_seed(seed + 1_000_003 + index)
                selected = subset_query_batch(complete, int(compute["point_count"]), generator=generator)
                offset = index * batch_size
                size = len(selected.sample_ids)
                if (list(selected.sample_ids) != panel["sample_ids"][offset:offset + size]
                        or not torch.equal(selected.metadata["query_indices"].cpu(),
                                           panel["query_indices"][offset:offset + size])
                        or not torch.equal(selected.target_fields.cpu(),
                                           panel["reference"][offset:offset + size])):
                    raise ValueError("training-law conditions, reference or fixed support differ from fit panel")
                rollout_generator_state = generator.get_state().clone()
                prediction = differentiable_reconstruction(
                    model, _without_target(selected), steps=int(config["rollout"]["steps"]),
                    solver=config["rollout"]["solver"], generator=generator,
                    observation_config=dict(config["observation_consistency"]))
                endpoint = {"prediction": prediction, "members": (prediction,),
                    "target": selected.target_fields, "mask": selected.query_valid_mask,
                    "measure": batch_measure_context(selected), "coupling_selected_batch": selected,
                    "query_indices": selected.metadata["query_indices"],
                    "rollout_generator_state": rollout_generator_state}
                risk, complement = rotating_field_risks(
                    model, endpoint, dataset, config, absolute_step=index,
                    rollout_seed=seed + 1_000_003 + index, device=device, capture_endpoints=True)
                risk_sum = risk.double().sum(0) if risk_sum is None else risk_sum + risk.double().sum(0)
                observer = ScalableRuntime(runtime.artifacts, families,
                    steps_per_epoch=runtime.steps_per_epoch,
                    expected_provenance=runtime.artifacts["provenance"],
                    seed=seed + index, scoring_mode="deterministic", core_only=True)
                observer.begin_step(0)
                context = {"sample_ids": selected.sample_ids, "reference_ids": selected.sample_ids,
                           **batch_measure_context(selected)}
                batch_score = 0.
                for name, family in families.items():
                    family_context = _family_context(family, context, ())
                    family_context["conditional_draws"] = ()
                    score = observer.score_family(name, family, prediction, selected.target_fields,
                        coordinates=selected.query_coords, context=family_context)
                    batch_score += float(score.scalar_loss) * float(getattr(family, "family_weight", 1.)) * float(family_scales[name])
                coherence_sum += batch_score * size
                samples += size
                ids.extend(selected.sample_ids)
                queries.append(_query_digest(selected.metadata["query_indices"]))
                records.append({"sample_ids": list(selected.sample_ids),
                    "selected_indices": selected.metadata["query_indices"].cpu(),
                    "selected_prediction": prediction.cpu(), "selected_reference": selected.target_fields.cpu(),
                    "selected_masses": batch_measure_context(selected)["generated_weights"].cpu(),
                    "obs_indices": selected.obs_indices.cpu(), "obs_field_ids": selected.obs_field_ids.cpu(),
                    "obs_valid_mask": selected.obs_valid_mask.cpu(),
                    "complement_indices": complement.cpu(),
                    "complement_prediction": endpoint["complement_members"][0].cpu(),
                    "complement_reference": endpoint["complement_target"].cpu()})
    finally:
        source.close()
    if ids != panel["sample_ids"] or samples != len(indices) or not math.isfinite(coherence_sum):
        raise ValueError("SOURCE calibration did not cover the matched TRAIN panel")
    risk_values = (risk_sum / samples).tolist()
    reference = FidelityBudget.from_reference(dataset.field_names, risk_values, coherence_sum / samples,
        relative_increase=fidelity.get("relative_increase", .05),
        absolute_allowance=fidelity.get("absolute_allowance", 0.),
        denominator_floor=fidelity.get("denominator_floor", 1e-8),
        field_units_squared=fidelity.get("field_units_squared"))
    torch.save({"schema": "car_round12_j1_training_source_panel_v1", "sample_ids": ids,
                "source_fit_panel_sha256": file_sha256(source_panel_path),
                "source_checkpoint_sha256": panel["provenance"]["source_checkpoint_sha256"],
                "observation_law": config["observations"],
                "observation_consistency": config["observation_consistency"],
                "records": records}, output_path)
    risk_panel = {"sample_ids": ids, "sample_count": samples,
        "support": "selected_plus_rotating_complement", "units": "model_field_units_squared",
        "members": 1, "field_order": list(dataset.field_names), "source_member_mse": risk_values,
        "source_mean_risk": None, "reference_law": fidelity["reference_law"],
        "rotating_complement": dict(fidelity["rotating_complement"]),
        "observation_law": config["observations"], "cached_panel_sha256": file_sha256(output_path)}
    return reference, {"settings": dict(fidelity), "effective_draws": 1, "calibration_repeats": 1,
        "batches": len(batches), "risk_definition": fidelity["metric"],
        "calibration_seconds": perf_counter() - began, "risk_reference_panel": risk_panel,
        "coherence_reference_panel": {"sample_ids": ids, "sample_indices": indices,
            "query_sha256_by_batch": queries, "seed": seed, "sample_count": samples,
            "support": "coherence_scoring_support", "units": "configured_core_objective",
            "cached_panel_sha256": file_sha256(output_path)},
        "reference": reference.state_dict()}
