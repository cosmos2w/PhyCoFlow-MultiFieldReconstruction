"""Compare two Scale training actions from one fixed Latent FM SOURCE batch."""

import argparse
import json
import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

from phycoflow_reconstruction.coherence import build_enabled_families
from phycoflow_reconstruction.coherence.compose import three_family_order
from phycoflow_reconstruction.coherence.increment_scale import sampled_increment_scale
from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch, pair_index
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.spatial_support import fidelity_point_count
from phycoflow_reconstruction.data.physical_measure import attach_batch_measure
from phycoflow_reconstruction.data.sensor_protocols import build_observation_batch
from phycoflow_reconstruction.training.coherence_sampling import _conditional_draw_seed
from phycoflow_reconstruction.training.common import sensor_protocol_from_config
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, _budget_from_state
from phycoflow_reconstruction.training.gradient_balance import _flat_gradient
from phycoflow_reconstruction.training.increment_observer import prepare_increment_observer
from phycoflow_reconstruction.training.multitask import OuterAggregator
from phycoflow_reconstruction.training.post_training import (
    _coherence_objective,
    _physical_endpoint_risk,
    _scheduled_model_lr,
    set_trainable_scope,
)
from phycoflow_reconstruction.training.rollout import configure_rollout_execution
from phycoflow_reconstruction.training.run_store import file_sha256
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
from phycoflow_reconstruction.training.source import load_source_model, source_checkpoint_path
from phycoflow_reconstruction.training.update_budget import (
    post_training_steps_per_epoch,
    resolve_external_policy_settings,
)
from phycoflow_reconstruction.utils.reproducibility import seed_everything

FAMILY_LABELS = {
    "global_distribution": "sampled_state",
    "multiscale_spectrum": "sampled_scale",
    "topology": "sampled_shape",
}


class ObservedConFIG(OuterAggregator):
    """Keep the rows and direction from the production policy's one aggregation."""

    def _aggregate(self, gradients, *, row_norms=None, row_gram=None):
        direction, diagnostics = super()._aggregate(
            gradients, row_norms=row_norms, row_gram=row_gram,
        )
        self.rows = gradients.detach().cpu()
        self.direction = direction.detach().cpu()
        return direction, diagnostics


def _alignment(gradient, direction):
    product = float(torch.dot(gradient, direction))
    norm_product = float(gradient.norm() * direction.norm())
    return {"dot": product, "cosine": product / norm_product if norm_product else None}


def _parameter_vector(tensors):
    return torch.cat([tensor.detach().reshape(-1).cpu() for tensor in tensors]).double()


def _score(model, batch, dataset, families, config, runtime, observer, rollout_seed, scale_factors):
    family_losses, endpoint = {}, {}
    _coherence_objective(
        model, batch, families, None, config, step=0,
        generator=torch.Generator(device=batch.query_coords.device).manual_seed(rollout_seed),
        family_losses=family_losses, endpoint_context=endpoint,
        scalable_runtime=runtime, scalable_probe=False,
    )
    risks = _physical_endpoint_risk(endpoint, dataset).mean(dim=0)
    native_members = torch.stack(endpoint["native_members"])
    target = endpoint["rollout_complete_batch"].target_fields
    field_order = tuple(dataset.field_names)
    geometry, scales, _ = observer
    exact = sampled_increment_scale(
        native_members, target, full_target_query_batch(len(field_order)), geometry, scales,
        mode="conditional",
    )
    fields = sorted((field_order.index("U_1"), field_order.index("p")))
    velocity_pressure = pair_index(len(field_order), *fields)
    pair_scores = exact["leaves"]["pair"]
    other_pairs = [value for index, value in pair_scores.items() if index != velocity_pressure]
    exact_losses = {
        "exact_self_increment": exact["self"].mean(),
        "exact_mutual_increment": exact["mutual"].mean(),
        "exact_velocity_pressure_increment": pair_scores[velocity_pressure].mean(),
        "exact_other_nine_increment": torch.stack(other_pairs).mean(),
        "exact_balanced_increment": exact["score"].mean(),
    }
    ordered = {
        name: family_losses[name] * scale_factors[name]
        for name in three_family_order(families)
    }
    readout = {
        **{key: float(loss.detach()) for key, loss in exact_losses.items()},
        **{FAMILY_LABELS[key]: float(loss.detach()) for key, loss in ordered.items()},
        **{f"field_member_mse_{name}": float(risk.detach()) for name, risk in zip(field_order, risks)},
    }
    coupling = {
        "native_members_sha256": _digest(native_members),
        "member_seeds": [
            _conditional_draw_seed(rollout_seed, index) for index in range(len(native_members))
        ],
        "first_member_initial_state_sha256": endpoint["rollout_generator_state_sha256"],
        "selected_queries_sha256": _digest(endpoint["query_indices"]),
        "shared_query_batch": asdict(runtime.batch),
        "velocity_pressure_pair_sampled": any(
            draw.index == velocity_pressure for draw in runtime.batch.pair_queries
        ),
    }
    return ordered, exact_losses, risks, readout, coupling


def _probe_arm(model, batch, dataset, families, config, core, reference, observer, scale_factors):
    settings = config["coherence"]["scalable_anchored_coherence"]
    objective = settings["scale_objective"]
    optimization = config["optimization"]
    steps_per_epoch = post_training_steps_per_epoch(config, len(dataset))
    device = batch.query_coords.device
    seed = config["runtime"]["seed"]
    seed_everything(seed, config["runtime"].get("deterministic", True), strict_algorithms=config["runtime"].get("strict_algorithms", False))
    runtime = ScalableRuntime(
        core, families, steps_per_epoch=steps_per_epoch,
        expected_provenance=core["provenance"], seed=seed + 800_048, scoring_mode="conditional",
        scale_objective=objective, increment_observer=observer if objective == "increment" else None,
    )
    policy = ExternalPolicy(
        resolve_external_policy_settings(config, steps_per_epoch=steps_per_epoch),
        reference, device,
        model_lr_warmup_epochs=optimization.get("lr_warmup", {}).get("epochs"),
    )
    # Direct parameter VJPs use the same objectives and aggregation as the factored trainer.
    aggregation = optimization["multitask"]["coherence_aggregation"]
    aggregator = ObservedConFIG({**aggregation, "family_vjp": "separate"})
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    before_parameters = _parameter_vector(parameters)
    lr = _scheduled_model_lr(optimization, 0, steps_per_epoch)
    if lr is None:
        lr = float(optimization["lr"])
    optimizer = torch.optim.AdamW(
        parameters, lr=lr, weight_decay=float(optimization.get("weight_decay", 0.0)),
        betas=tuple(optimization.get("adam_betas", (0.9, 0.999))),
    )
    runtime.begin_step(0)
    rollout_seed = seed + 1_000_003
    losses, exact, risks, before, coupling = _score(
        model, batch, dataset, families, config, runtime, observer, rollout_seed, scale_factors,
    )
    # The exact mutual and balanced gradients follow by linearity on all ten pairs.
    direct_names = (
        "exact_self_increment", "exact_velocity_pressure_increment", "exact_other_nine_increment",
    )
    gradients = {
        name: _flat_gradient(exact[name], parameters).detach().cpu().double() for name in direct_names
    }
    gradients["exact_mutual_increment"] = (
        gradients["exact_velocity_pressure_increment"]
        + 9 * gradients["exact_other_nine_increment"]
    ) / 10
    gradients["exact_balanced_increment"] = (
        gradients["exact_self_increment"] + gradients["exact_mutual_increment"]
    ) / 2
    update = policy.update_with_coherence_aggregation(
        model, optimizer, losses, risks, optimization.get("grad_clip"), aggregator,
        paired_source_risks=risks.detach() if policy.paired_source_control else None,
    )
    if not update["update_accepted"]:
        raise RuntimeError(f"{objective} rejected the probe action")
    gradients.update({
        FAMILY_LABELS[name]: row for name, row in zip(losses, aggregator.rows, strict=True)
    })
    clipped_descent = -_parameter_vector(parameter.grad for parameter in parameters)
    directions = {
        "negative_sampled_scale_gradient": -gradients["sampled_scale"],
        "config_descent": -aggregator.direction / reference.objective_scale,
        "clipped_composite_descent": clipped_descent,
        "adamw_displacement": _parameter_vector(parameters) - before_parameters,
    }
    # Release the live graph before replaying the paired finite change.
    del losses, exact, risks
    runtime.blocks.clear()
    with torch.no_grad():
        _, _, _, after, replay = _score(
            model, batch, dataset, families, config, runtime, observer, rollout_seed, scale_factors,
        )
    if any(replay[key] != value for key, value in coupling.items() if key != "native_members_sha256"):
        raise RuntimeError("finite replay changed the selected queries or member streams")
    return {
        "coupling": coupling,
        "post_action_native_members_sha256": replay["native_members_sha256"],
        "learning_rate": lr,
        "before": before,
        "after": after,
        "finite_change": {name: after[name] - value for name, value in before.items()},
        "gradient_norms": {name: float(gradient.norm()) for name, gradient in gradients.items()},
        "direction_norms": {name: float(direction.norm()) for name, direction in directions.items()},
        "gradient_alignments": {
            "exact_self_with_exact_mutual": _alignment(
                gradients["exact_self_increment"], gradients["exact_mutual_increment"],
            ),
            "exact_velocity_pressure_with_other_nine": _alignment(
                gradients["exact_velocity_pressure_increment"], gradients["exact_other_nine_increment"],
            ),
            "sampled_scale_with_exact_balanced": _alignment(
                gradients["sampled_scale"], gradients["exact_balanced_increment"],
            ),
        },
        "against_descent_directions": {
            name: {key: _alignment(gradient, direction) for key, direction in directions.items()}
            for name, gradient in gradients.items()
        },
        "policy": update,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path, help="Run with fitted family and fidelity artifacts.")
    parser.add_argument("--observer", required=True, type=Path, help="Fitted native-grid increment calibration.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", required=True, type=torch.device)
    parser.add_argument("--batch-size", default=1, type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    increment = config["coherence"]["scalable_anchored_coherence"]
    if "increment_position" in increment:
        raise ValueError("the archived first-action probe only implements global increments")
    if config["dataset"].get("split") != "train" or config["model"]["name"] != "latent_fm":
        raise ValueError("probe requires the Latent FM TRAIN configuration")
    if increment.get("scale_objective") != "increment" or len(increment["increment_displacements"]) != 6:
        raise ValueError("probe requires the six-displacement native increment configuration")
    if not args.observer.is_file():
        raise FileNotFoundError("probe requires a pre-fitted TRAIN increment observer")
    fidelity_settings = config["optimization"]["multitask"]["fidelity_budget"]
    if (
        fidelity_settings["metric"] != "physical_member_mse_model_units"
        or fidelity_settings.get("rotating_complement") is not None
    ):
        raise ValueError("probe uses the archived selected-support member-MSE fidelity")
    config["optimization"]["batch_size"] = args.batch_size
    config["coherence"]["compute_budget"]["batch_size"] = args.batch_size

    seed = config["runtime"]["seed"]
    device = args.device
    seed_everything(seed, config["runtime"].get("deterministic", True), strict_algorithms=config["runtime"].get("strict_algorithms", False))
    if device.type == "cuda":
        fraction = os.environ.get("LATENTFM_GPU_MEMORY_FRACTION")
        if fraction is not None:
            torch.cuda.set_per_process_memory_fraction(float(fraction), device.index)
        torch.cuda.reset_peak_memory_stats(device)

    model, dataset, _ = load_source_model(config, device)
    set_trainable_scope(model, config["trainable"])
    model.eval()
    configure_rollout_execution(
        model, {**config["optimization"].get("rollout_execution", {}), "native_endpoint_reuse": True},
    )
    if not 1 <= args.batch_size <= len(dataset) or len(dataset.field_names) != 5:
        raise ValueError("probe requires a nonempty TRAIN batch from the five-field case")
    families = build_enabled_families(config["coherence"], dataset.data_spec, dataset.normalizer)
    artifacts = args.archive / "artifacts"
    for name, family in families.items():
        families[name] = family.to(device)
        family.load_state_artifact(
            torch.load(artifacts / f"{name}_family.pt", map_location=device, weights_only=True)
        )
    core = torch.load(artifacts / "scalable_coherence.pt", map_location="cpu", weights_only=True)
    source_hash = file_sha256(source_checkpoint_path(config))
    if core["provenance"]["source_checkpoint_sha256"] != source_hash:
        raise ValueError("archived core and live SOURCE identities differ")
    if core["provenance"]["normalizer_sha256"] != dataset.normalizer.digest():
        raise ValueError("archived core and live normalization identities differ")
    fidelity = json.loads((artifacts / "fidelity_budget_reference.json").read_text())
    reference = _budget_from_state(fidelity["reference"])
    calibration = json.loads((artifacts / "coherence_calibration.json").read_text())
    scale_factors = {
        name: calibration["resolved_scales"][name] * float(family.family_weight)
        for name, family in families.items()
    }
    observer = prepare_increment_observer(dataset, config, device, args.observer)
    rows = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + 17))[
        :args.batch_size
    ].tolist()
    try:
        batch = build_observation_batch(
            [dataset[row] for row in rows], sensor_protocol_from_config(config),
        )
        batch = attach_batch_measure(dataset, batch).to(device)
    finally:
        dataset.close()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    source_parameters = [parameter.detach().cpu().clone() for parameter in trainable]
    arms = {}
    for name, objective in (("historical_spectral", "composite"), ("native_increment", "increment")):
        arm_config = deepcopy(config)
        arm_config["coherence"]["scalable_anchored_coherence"]["scale_objective"] = objective
        with torch.no_grad():
            for parameter, source in zip(trainable, source_parameters, strict=True):
                parameter.copy_(source)
        model.zero_grad(set_to_none=True)
        arms[name] = _probe_arm(
            model, batch, dataset, families, arm_config, core, reference, observer, scale_factors,
        )
    if arms["historical_spectral"]["coupling"] != arms["native_increment"]["coupling"]:
        raise RuntimeError("the matched parent rollouts or sampled query batches differ")
    report = {
        "scope": "One fixed TRAIN batch and one fresh AdamW action per Scale definition",
        "sign_convention": "After minus before. A negative gradient dot displacement predicts local decrease.",
        "device": str(device),
        "sample_ids": list(batch.sample_ids),
        "dataset_rows": rows,
        "observations_sha256": _digest(
            [batch.obs_indices, batch.obs_coords, batch.obs_values, batch.obs_field_ids, batch.obs_valid_mask]
        ),
        "source_checkpoint_sha256": source_hash,
        "increment_observer_sha256": observer[2],
        "increment_displacements": increment["increment_displacements"],
        "historical_artifacts": str(artifacts.resolve()),
        "fidelity_objective_scale_shared": reference.objective_scale,
        "selected_fidelity_points": fidelity_point_count(config),
        "native_increment_points": batch.query_coords.shape[1],
        "arms": arms,
    }
    if device.type == "cuda":
        report.update(
            device_name=torch.cuda.get_device_name(device),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
