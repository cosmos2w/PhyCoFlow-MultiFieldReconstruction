"""Fresh-process worker for the runtime post-training horizon qualification."""

import sys
from pathlib import Path

import torch
import yaml

from helpers.coherence import _base_config, _post_config, _write_fixture
from helpers.multifamily import _cross_config, _global_config
from phycoflow_reconstruction.training.base_training import run_base_training
from phycoflow_reconstruction.training.post_training import run_post_training

root, mode = Path(sys.argv[1]), sys.argv[2]
case = root / "case"
torch.set_num_threads(2)

if mode == "prepare":
    root.mkdir(parents=True, exist_ok=True)
    data = root / "fixture.h5"
    _write_fixture(data)
    base = _base_config(data)
    base["runtime"]["progress"] = False
    source = run_base_training(base, case_dir=case)
    config = _post_config(data, source)
    config["dataset"]["grid_shape"] = [4, 4]
    config["runtime"].update(device="cpu", progress=False, plot_every_steps=10)
    config["optimization"].update(
        epochs=1, steps_per_epoch=2, sampling="full_pass", lr=1e-3,
        lr_warmup={"enabled": True, "start_lr": 1e-4, "epochs": 1},
        multitask={
            "family_scalarization": {"method": "none"},
            "outer_aggregation": None,
            "coherence_aggregation": {"method": "torchjd_config"},
            "external_policy": {"method": "lagrangian", "vector_reduction": "sum",
                                "lagrangian": {"epoch_calibrated_pi": {
                                    "gamma": 3.0, "tau_epochs": 1.0,
                                    "horizon_epochs": 10.0, "steps_per_epoch": 2}}},
            "fidelity_budget": {"calibration_batches": 2, "calibration_draws": 2},
        },
    )
    config["objectives"]["data_retention"] = {"enabled": False, "weight": 0.0}
    cross = _cross_config()
    cross["components"]["cross_frequency"]["enabled"] = False
    config["coherence"].update(
        compute_budget={"batch_size": 2, "point_count": 16, "query_policy": "fixed_shared"},
        families={
            "global_distribution": _global_config(), "cross_spectrum": cross,
            "topology": {
                "enabled": True, "strategy": "cubical_persistence",
                "target_use": "paired_supervised", "units": "model_units", "fields": ["u", "v"],
                "geometry": {"grid_shape": [4, 4], "neighbors": 1,
                             "antialias_downsample": True, "periodic": False},
                "filtration": {"dimensions": [0, 1], "directions": ["sublevel", "superlevel"],
                               "smoothing_sigma": 0.0},
                "persistence": {"projections": 2},
                "components": {"self": {"enabled": True},
                               "mutual": {"enabled": True, "groups": [["u", "v"]], "lines": 1}},
            },
        },
    )
    config["checkpointing"] = {"every_epochs": 1, "selection_metric": "reconstruction_mse"}
    config["evaluation"].update(max_samples=2, query_points=16,
                                preview={"enabled": False}, external_assessment=True)
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
elif mode in {"continuous", "original"}:
    config = yaml.safe_load((root / "config.yaml").read_text())
    config["output"]["experiment_name"] = mode
    run = run_post_training(config, case_dir=case,
                            execution_end_epoch=2 if mode == "continuous" else None)
    (root / f"{mode}.path").write_text(str(run))
elif mode == "resume":
    run = Path((root / "original.path").read_text())
    config = yaml.safe_load((run / "resolved_config.yaml").read_text())
    run_post_training(config, case_dir=case, resume=run, execution_end_epoch=2)
else:
    raise ValueError(mode)
