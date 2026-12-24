"""Training-only, frozen-source gradient-budget sensitivity for spectral factors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from canonical_benchmark import file_sha256, load_checkpoint, write_json
from scale_experiment import ScaleExperiment
from scale_mechanism import MechanismExperiment, SpectralAuxiliary, mechanism_matrix
from scale_streaming import data_from_config

from phycoflow_reconstruction.training.coherence_calibration import gradient_norm, loss_gradients


def calibrate_mechanisms(experiment):
    model = experiment.make_model()
    source = experiment.output / "Base/best.pt"
    source_hash = file_sha256(source)
    load_checkpoint(source, model, experiment.config_hash)
    parameters = tuple(model.parameters())
    cfg, data = experiment.cfg, experiment.data
    records, trajectories = [], set()
    for i in range(cfg["calibration_batches"]):
        seed = 700000 + i
        torch.manual_seed(seed)
        batch = data.training_batch(cfg["batch_size"], seed=seed)
        ids = set(batch.metadata["trajectory_ids"])
        if not ids.issubset(data.splits["train"]):
            raise ValueError("calibration batch contains non-training trajectories")
        trajectories.update(ids)
        prediction = experiment.reconstruct(model, batch, seed=800000 + i)
        retention = (prediction - batch.target_fields).square().mean()
        retention = retention + cfg["native_retention"] * model.training_loss(batch).total
        norms = {"Data": gradient_norm(loss_gradients(retention, parameters, retain_graph=True))}
        for name, factors in mechanism_matrix().items():
            loss = SpectralAuxiliary(data.n, factors).terms(prediction, batch, ("B_fourier",))[
                "B_fourier"
            ]
            norms[name] = gradient_norm(loss_gradients(loss, parameters, retain_graph=True))
        if any(not math.isfinite(v) or v <= 1e-12 for v in norms.values()):
            raise FloatingPointError(f"invalid calibration gradients: {norms}")
        records.append(norms)
        print(json.dumps({"calibration_batch": i, "norms": norms}), flush=True)
    medians = {k: float(np.median([r[k] for r in records])) for k in records[0]}
    scales = {k: min(1e6, max(1e-6, medians["Data"] / medians[k])) for k in mechanism_matrix()}
    if file_sha256(source) != source_hash:
        raise RuntimeError("source changed during calibration")
    return {
        "source_hash": source_hash,
        "records": records,
        "median_norms": medians,
        "scales": scales,
        "training_trajectory_ids": sorted(trajectories),
        "policy": "same historical training batches; per-arm frozen gradient norm calibration",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--cpu-storage", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = json.loads((args.run / "resolved_config.json").read_text())["config"]
    data = data_from_config({**cfg, "cpu_storage": True} if args.cpu_storage else cfg)
    exp = ScaleExperiment(cfg, data, args.run)
    path = args.run / "post_mechanism_gn_v1/calibration.json"
    identity = {
        "source_hash": file_sha256(args.run / "Base/best.pt"),
        "config_hash": exp.config_hash,
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "scale_mechanism_calibrate.py",
                "scale_mechanism.py",
                "spectral_mechanism.py",
            )
        },
    }
    if path.exists():
        calibration = json.loads(path.read_text())
        if calibration["identity"] != identity:
            raise ValueError("calibration provenance changed")
    else:
        calibration = {"identity": identity, **calibrate_mechanisms(exp)}
        write_json(path, calibration)
    if args.train:
        matrix = mechanism_matrix()
        arms = args.arms or list(matrix)
        if len(set(arms)) != len(arms) or set(arms) - set(matrix):
            raise ValueError("only unique declared gradient-matched arms are allowed")
        settings = {
            "steps": cfg["post_steps"],
            "validate_every": cfg["post_validate_every"],
            "lr": cfg["post_lr"],
            "calibration_sha256": file_sha256(path),
        }
        for arm in arms:
            post = MechanismExperiment(
                exp,
                settings,
                matrix[arm],
                calibration["scales"][arm],
                profile=f"post_mechanism_gn_v1/{arm}",
            )
            print(json.dumps({"mechanism": arm, **post.train_child("B_fourier", 0.1)}), flush=True)


if __name__ == "__main__":
    main()
