"""Separate-process saved-config, AdamW, scheduled PI and ordered-history fixture."""
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from phycoflow_reconstruction.coherence.shape_compute import resolve_shape_mixture
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, FidelityBudget
from phycoflow_reconstruction.training.monitoring import TrainingMonitor
from phycoflow_reconstruction.training.multitask import OuterAggregator
from phycoflow_reconstruction.training.post_training import _scheduled_model_lr

paired_static = "--paired-static" in sys.argv
arguments = [value for value in sys.argv[1:] if value != "--paired-static"]
root, mode = Path(arguments[0]), arguments[1]
boundary = int(arguments[2]) if len(arguments) > 2 else None
split_actions = int(arguments[3]) if len(arguments) > 3 else 5
offset = 0 if boundary is None else (boundary - 2) * 4
final_step = 16 if boundary is None else 12
(root / "logs").mkdir(parents=True, exist_ok=True)
config_path = root / "resolved_config.yaml"
if mode != "resume":
    schedule = ({"control_schedule": "lr_warmup_smoothstep"} if boundary is None else
                {"control_schedule": "epoch_smoothstep", "control_release_epochs": 100.0})
    if paired_static:
        schedule = {"control_reference": "paired_source"}
    mixture = ({} if boundary is None else {"shape_mixture": {
        "version": "ph_location_epoch_smoothstep_v1", "ph_coefficient": 1.0,
        "location_coefficient": 0.2, "ramp_epochs": 100.0,
    }})
    config_path.write_text(yaml.safe_dump({
        "optimization": {
            "lr": 0.003, "batch_size": 5,
            "lr_warmup": {"enabled": True, "start_lr": 0.0003,
                          "epochs": 2 if boundary is None else 50},
            "multitask": {
                "fidelity_budget": {"metric": "physical_member_mse_model_units"},
                "external_policy": {"method": "lagrangian", "lagrangian": {
                    **schedule,
                    "epoch_calibrated_pi": {"gamma": 3.0, "tau_epochs": 1.0,
                                            "horizon_epochs": 10.0, "steps_per_epoch": 4},
                }},
            },
        },
        "coherence": {"scalable_anchored_coherence": {"common_prefit": True, **mixture},
                      "families": {"state": {}, "scale": {}, "shape": {}}},
    }, sort_keys=False))
    random.seed(27)
    np.random.seed(27)
    torch.manual_seed(27)
config = load_config(config_path)
optimization = config["optimization"]
model = torch.nn.Linear(3, 3)
optimizer = torch.optim.AdamW(model.parameters(), lr=optimization["lr"])
reference = FidelityBudget.from_reference(["velocity", "tracer"], [1.0, 2.0], 1.3,
                                          relative_increase=0.1)
policy = ExternalPolicy(optimization["multitask"]["external_policy"], reference, "cpu",
                        model_lr_warmup_epochs=optimization["lr_warmup"]["epochs"])
policy.completed_updates = offset
state = None
start = 0
if mode == "resume":
    state = torch.load(root / "checkpoint.pt", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    policy.load_state_dict(state["policy"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    start = state["step"]
monitor = TrainingMonitor(root, start_step=start, final_step=final_step, configured_steps=final_step,
                          steps_per_epoch=4, description="scheduled_fixture", enabled=False,
                          resume_state=None if state is None else state["monitor"])
monitor._plot = lambda: None
end = split_actions if mode == "partial" else final_step
for step in range(start, end):
    optimizer.param_groups[0]["lr"] = _scheduled_model_lr(optimization, offset + step, 4)
    x = torch.randn(5, 3) + random.random() * 0.1 + float(np.random.random()) * 0.1
    output = model(x)
    families = {name: (output[:, i] - (i + 1) * 0.2).square().mean()
                for i, name in enumerate(("state", "scale", "shape"))}
    components = {}
    if boundary is not None:
        resolved = resolve_shape_mixture(config["coherence"]["scalable_anchored_coherence"]["shape_mixture"],
                                         step=policy.completed_updates, steps_per_epoch=4)
        # A tiny differentiable J2 represented-score fixture; its shifted cursor
        # exercises both schedules, not a claim of mature-model learning.
        ph_a = 0.5 * ((output[:, 2] - 0.6).square().mean() + (output[:, 0] - 0.6).square().mean())
        ph_r = 0.5 * (output[:, 2] - output[:, 0]).square().mean()
        location_a = 0.5 * ((output[:, 2] + 0.4).square().mean() + (output[:, 1] + 0.4).square().mean())
        location_r = 0.5 * (output[:, 2] - output[:, 1]).square().mean()
        ph, location = ph_a - ph_r, location_a - location_r
        weighted_ph = resolved["ph_coefficient"] * ph
        weighted_location = resolved["effective_location_coefficient"] * location
        families["shape"] = weighted_ph + weighted_location
        components = {
            "shape_ph_attraction": float(ph_a.detach()),
            "shape_ph_separation": float(ph_r.detach()),
            "shape_ph_score": float(ph.detach()),
            "shape_location_attraction": float(location_a.detach()),
            "shape_location_separation": float(location_r.detach()),
            "shape_location_score": float(location.detach()),
            "shape_ph_weighted_score": float(weighted_ph.detach()),
            "shape_location_weighted_score": float(weighted_location.detach()),
            "shape_effective_location_coefficient": resolved["effective_location_coefficient"],
        }
    risks = output[:, :2].square().mean(dim=0) + torch.tensor([0.6, 1.6])
    paired_risks = (0.2 * x[:, :2]).square().mean(dim=0) + torch.tensor([0.6, 1.6]) if paired_static else None
    result = policy.update_with_coherence_aggregation(
        model, optimizer, families, risks, None, OuterAggregator({"method": "torchjd_config"}),
        paired_source_risks=paired_risks,
    )
    if paired_static:
        components.update(field_paired_source_risk=result["field_paired_source_risk"],
                          field_paired_risk_drift=result["field_paired_risk_drift"])
    monitor.record({
        "step": step + 1, "coherence_loss": result["coherence_value"],
        "fidelity_estimator": {"risk": "member_mse"},
        **{key: result[key] for key in (
            "field_risk", "field_reference_risk", "field_upper_bound", "field_violation",
            "field_control_upper_bound", "field_control_violation", "field_measured_risk_drift",
            "fidelity_control_epoch", "fidelity_control_fraction")},
        **{f"coherence_family/{name}_loss": float(value.detach()) for name, value in families.items()},
        **components,
    })
torch.save({"step": end, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "policy": policy.state_dict(), "monitor": monitor.checkpoint_state(),
            "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
           root / "checkpoint.pt")
monitor.close()
