"""Separate-process saved-config, AdamW, scheduled PI and ordered-history fixture."""
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, FidelityBudget
from phycoflow_reconstruction.training.monitoring import TrainingMonitor
from phycoflow_reconstruction.training.multitask import OuterAggregator
from phycoflow_reconstruction.training.post_training import _scheduled_model_lr


root, mode = Path(sys.argv[1]), sys.argv[2]
(root / "logs").mkdir(parents=True, exist_ok=True)
config_path = root / "resolved_config.yaml"
if mode != "resume":
    config_path.write_text(yaml.safe_dump({
        "optimization": {
            "lr": 0.003, "batch_size": 5,
            "lr_warmup": {"enabled": True, "start_lr": 0.0003, "epochs": 2},
            "multitask": {
                "fidelity_budget": {"metric": "physical_member_mse_model_units"},
                "external_policy": {"method": "lagrangian", "lagrangian": {
                    "control_schedule": "lr_warmup_smoothstep",
                    "epoch_calibrated_pi": {"gamma": 3.0, "tau_epochs": 1.0,
                                            "horizon_epochs": 10.0, "steps_per_epoch": 4},
                }},
            },
        },
        "coherence": {"scalable_anchored_coherence": {"common_prefit": True},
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
monitor = TrainingMonitor(root, start_step=start, final_step=16, configured_steps=16,
                          steps_per_epoch=4, description="scheduled_fixture", enabled=False,
                          resume_state=None if state is None else state["monitor"])
monitor._plot = lambda: None
end = 5 if mode == "partial" else 16
for step in range(start, end):
    optimizer.param_groups[0]["lr"] = _scheduled_model_lr(optimization, step, 4)
    x = torch.randn(5, 3) + random.random() * 0.1 + float(np.random.random()) * 0.1
    output = model(x)
    families = {name: (output[:, i] - (i + 1) * 0.2).square().mean()
                for i, name in enumerate(("state", "scale", "shape"))}
    risks = output[:, :2].square().mean(dim=0) + torch.tensor([0.6, 1.6])
    result = policy.update_with_coherence_aggregation(
        model, optimizer, families, risks, None, OuterAggregator({"method": "torchjd_config"}))
    monitor.record({
        "step": step + 1, "coherence_loss": result["coherence_value"],
        "fidelity_estimator": {"risk": "member_mse"},
        **{key: result[key] for key in (
            "field_risk", "field_reference_risk", "field_upper_bound", "field_violation",
            "field_control_upper_bound", "field_control_violation", "field_measured_risk_drift",
            "fidelity_control_epoch", "fidelity_control_fraction")},
        **{f"coherence_family/{name}_loss": float(value.detach()) for name, value in families.items()},
    })
torch.save({"step": end, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "policy": policy.state_dict(), "monitor": monitor.checkpoint_state(),
            "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
           root / "checkpoint.pt")
monitor.close()
