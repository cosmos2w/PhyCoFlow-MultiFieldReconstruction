"""Descriptor scores, physical curves, and a predesignated reconstruction example."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from canonical_benchmark import file_sha256, load_checkpoint, write_json
from fourier_coherence import fourier_components
from physical_metrics import characterize, energy_spectrum
from scale_auxiliary import ScaleAuxiliary
from scale_certificates import second_moment_certificate
from scale_evaluate import physical
from scale_experiment import ScaleExperiment
from scale_streaming import data_from_config


@torch.no_grad()
def characterize_checkpoints(run, checkpoints, split, *, cpu_storage=False):
    run = Path(run)
    cfg = json.loads((run / "resolved_config.json").read_text())["config"]
    data = data_from_config({**cfg, **({"cpu_storage": True} if cpu_storage else {})})
    experiment = ScaleExperiment(cfg, data, run)
    audit = json.loads((Path(cfg["dataset"]).parent / "dns_audit.json").read_text())
    aux = ScaleAuxiliary(cfg, data, run / "post_v1", vorticity_scale=audit["vorticity_train_rms"])
    sources = (
        "scale_characterize.py",
        "scale_certificates.py",
        "scale_auxiliary.py",
        "fourier_coherence.py",
        "fast_topology.py",
        "topology_pairs.cpp",
        "scale_metrics.py",
        "physical_metrics.py",
        "scale_model.py",
        "scale_data.py",
        "scale_streaming.py",
    )
    source_hash = hashlib.sha256(
        b"".join((Path(__file__).parent / name).read_bytes() for name in sources)
    ).hexdigest()
    for name in checkpoints:
        stem = name.replace("/", "_") + "_" + split
        path = run / "characterization" / (stem + ".json")
        identity = {
            "checkpoint_hash": file_sha256(run / name),
            "source_hash": source_hash,
            "config_hash": experiment.config_hash,
            "split": split,
            "snapshots": 3,
            "draws": 2,
            "basis_hash": file_sha256(run / "post_v1/graph_basis.pt"),
        }
        if path.exists() and json.loads(path.read_text())["identity"] == identity:
            continue
        model = experiment.make_model()
        load_checkpoint(run / name, model, experiment.config_hash)
        model.eval()
        rows, batches, diversity = [], [], []
        first_draw = {}
        for draw in range(2):
            for i, batch in enumerate(
                data.evaluation_batches(split, snapshots=3, batch_size=cfg["batch_size"])
            ):
                prediction = experiment.reconstruct(model, batch, seed=2027 + i + 10000 * draw)
                if draw == 0:
                    first_draw[i] = prediction.detach().clone()
                else:
                    first = first_draw.pop(i)
                    pair_mse = (prediction - first).square().mean((1, 2))
                    mean_mse = (
                        ((prediction + first) / 2 - batch.target_fields).square().mean((1, 2))
                    )
                    for j, trajectory in enumerate(batch.metadata["trajectory_ids"]):
                        diversity.append(
                            {
                                "trajectory": trajectory,
                                "frame": batch.metadata["frames"][j],
                                "two_draw_pair_mse": float(pair_mse[j]),
                                "two_draw_mean_mse": float(mean_mse[j]),
                            }
                        )
                fields, target = physical(data, prediction), physical(data, batch.target_fields)
                a, b = characterize(fields), characterize(target)
                omega_error = a["vorticity"] - b["vorticity"]
                zero = torch.zeros_like(omega_error)
                # The existing shell-sum operator gives half the mean squared
                # scalar error when the second velocity-like channel is zero.
                a["vorticity_error_spectrum"] = energy_spectrum(
                    torch.stack((omega_error, zero, zero), 1)
                )
                b["vorticity_error_spectrum"] = torch.zeros_like(a["vorticity_error_spectrum"])
                certificate = second_moment_certificate(a["vorticity"], b["vorticity"])
                terms = aux.terms(prediction, batch, ("A", "B", "C", "A_omega"))
                terms.update(
                    {
                        f"B_fourier_{k}": v
                        for k, v in fourier_components(
                            aux.grid_fields(prediction), aux.grid_fields(batch.target_fields)
                        ).items()
                    }
                )
                batches.append(
                    {
                        "draw": draw,
                        "batch": i,
                        "trajectories": batch.metadata["trajectory_ids"],
                        "frame": batch.metadata["frames"][0],
                        **{k: float(v) for k, v in terms.items()},
                    }
                )
                for j, trajectory in enumerate(batch.metadata["trajectory_ids"]):
                    rows.append(
                        {
                            "trajectory": trajectory,
                            "frame": batch.metadata["frames"][j],
                            "draw": draw,
                            "enstrophy_certificate": {
                                k: float(v[j]) for k, v in certificate.items()
                            },
                            **{
                                label: {
                                    k: v[j].cpu().tolist() for k, v in c.items() if k != "vorticity"
                                }
                                for label, c in (("prediction", a), ("target", b))
                            },
                        }
                    )
                # First held-out trajectory, middle saved evaluation frame, draw zero.
                if (
                    draw == 0
                    and batch.metadata["trajectory_ids"][0] == data.splits[split][0]
                    and batch.metadata["frames"][0] == 30
                ):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        path.with_suffix(".npz"),
                        prediction=fields[0].cpu().numpy(),
                        target=target[0].cpu().numpy(),
                        omega_prediction=a["vorticity"][0].cpu().numpy(),
                        omega_target=b["vorticity"][0].cpu().numpy(),
                        sensor_coords=batch.obs_coords[0, : data.sensors].cpu().numpy(),
                        trajectory=data.splits[split][0],
                        frame=30,
                    )
        write_json(
            path,
            {
                "identity": identity,
                "rows": rows,
                "coherence_batches": batches,
                "two_draw_diagnostics": diversity,
                "note": "B is an ensemble statistic; batch rows are not independent trajectory-level scores",
            },
        )
        print("characterization", name, split, flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--cpu-storage", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    characterize_checkpoints(args.run, args.checkpoints, args.split, cpu_storage=args.cpu_storage)
