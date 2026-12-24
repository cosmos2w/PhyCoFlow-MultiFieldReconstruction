"""Generate numerical/negative-control evidence before interpreting post-training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from canonical_benchmark import PilotData, write_json
from physical_metrics import characterize, compare_fields, relative_l2
from physics import KolmogorovPhysics
from simulation import KolmogorovSolver

from phycoflow_reconstruction.coherence.registry import build_coherence_family


@torch.no_grad()
def audit(dataset, output, device="cuda:0"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = PilotData(dataset, device=device)
    torch.set_num_threads(4)
    solver = KolmogorovSolver(data.n, device=device)
    # Only training trajectories enter this development audit.
    ids = data.splits["train"][:6]
    batch = data.batch(ids, [50] * len(ids), seed=19)
    truth = data.fields[ids, 50].transpose(1, 2).reshape(-1, 3, data.n, data.n).double()
    perturbations = {
        "DNS": truth,
        "joint permutation": truth.flatten(2)[
            :, :, torch.randperm(data.n**2, generator=torch.Generator().manual_seed(9))
        ].reshape_as(truth),
        "x translation": truth.roll(data.n // 8, -1),
        "smoothed": torch.fft.ifft2(torch.fft.fft2(truth) * torch.exp(-0.08 * solver.k2)).real,
    }
    global_family = build_coherence_family(
        "global_distribution",
        {
            "fields": ["u", "v", "p"],
            "target_use": "paired_supervised",
            "components": {
                "self": {"enabled": True},
                "mutual": {"enabled": True},
                "cross": {"enabled": True},
            },
        },
        data.spec,
        data.normalizer,
    ).to(device)
    _, future_truth = solver.forecast(truth, 0.5)
    controls = {}
    for name, fields in perturbations.items():
        metrics = compare_fields(fields, truth)
        points = data.normalizer.encode(fields.flatten(2).transpose(1, 2))
        reference = data.normalizer.encode(truth.flatten(2).transpose(1, 2))
        loss = global_family(points, reference).scalar_loss
        start, future = solver.forecast(fields, 0.5)
        controls[name] = {k: float(v.mean()) for k, v in metrics.items()}
        controls[name]["distribution_loss"] = float(loss)
        controls[name]["projection_relative_l2"] = float(
            relative_l2(start[:, :2], fields[:, :2]).mean()
        )
        controls[name]["forecast_relative_l2"] = float(
            relative_l2(future[:, :2], future_truth[:, :2]).mean()
        )
    provider = KolmogorovPhysics({}, data.spec, data.normalizer)
    residual_floor = provider.evaluate(batch.target_fields, batch)
    _, future_dns = solver.forecast(truth, 0.5)
    saved = data.fields[ids, 55].transpose(1, 2).reshape_as(truth).double()
    residual_floor["forecast_relative_l2"] = float(
        relative_l2(future_dns[:, :2], saved[:, :2]).mean()
    )

    # Matched ICs at 64/128 and dt/.5dt over both short and burn-in horizons.
    solutions = []
    for n, dt in ((64, 0.01), (64, 0.005), (128, 0.005)):
        numerical = KolmogorovSolver(n, dt=dt, device=device)
        state = numerical.initial([19000, 19001])
        short = None
        for step in range(round(40.5 / dt)):
            state = numerical.step(state)
            if step + 1 == round(0.5 / dt):
                short = numerical.fields(state)[..., :: n // 64, :: n // 64].clone()
        solutions.append((short, numerical.fields(state)[..., :: n // 64, :: n // 64]))
    convergence = {
        "dt_halving_relative_l2_short": float(relative_l2(solutions[0][0], solutions[1][0]).mean()),
        "resolution_doubling_relative_l2_short": float(
            relative_l2(solutions[1][0], solutions[2][0]).mean()
        ),
        "dt_halving_relative_l2_t40_5": float(relative_l2(solutions[0][1], solutions[1][1]).mean()),
        "resolution_doubling_relative_l2_t40_5": float(
            relative_l2(solutions[1][1], solutions[2][1]).mean()
        ),
    }
    restart_solutions = []
    for n in (64, 128):
        numerical = KolmogorovSolver(n, dt=0.005, device=device)
        state = (
            torch.fft.fft2(
                solver.derivative(truth[:, 1], "x") - solver.derivative(truth[:, 0], "y")
            )
            * solver.dealias
        )
        if n == 128:
            state = (
                torch.fft.ifftshift(
                    torch.nn.functional.pad(
                        torch.fft.fftshift(state, dim=(-2, -1)), (32, 32, 32, 32)
                    ),
                    dim=(-2, -1),
                )
                * 4
            )
        for _ in range(100):
            state = numerical.step(state)
        restart_solutions.append(numerical.fields(state)[..., :: n // 64, :: n // 64])
    convergence["resolution_restart_relative_l2_horizon_0_5"] = float(
        relative_l2(restart_solutions[0], restart_solutions[1]).mean()
    )
    series = (
        data.fields[data.splits["train"]]
        .permute(0, 1, 3, 2)
        .reshape(-1, 3, data.n, data.n)
        .double()
    )
    stats = characterize(series)
    energy = stats["kinetic_energy"].reshape(len(data.splits["train"]), -1).cpu().numpy()
    dissipation = stats["energy_dissipation"].reshape_as(torch.from_numpy(energy)).cpu().numpy()
    injection = stats["energy_injection"].reshape_as(torch.from_numpy(energy)).cpu().numpy()
    times = data.times.cpu().numpy()
    balance = (energy[:, 2:] - energy[:, :-2]) / (times[2:] - times[:-2]) - (
        injection - dissipation
    )[:, 1:-1]
    stationarity = {
        "energy_mean": float(energy.mean()),
        "energy_early_mean": float(energy[:, :50].mean()),
        "energy_late_mean": float(energy[:, 50:].mean()),
        "energy_std": float(energy.std()),
        "energy_budget_rms": float(np.sqrt(np.mean(balance**2))),
        "interpretation": "window diagnostic; does not certify asymptotic stationarity",
    }
    write_json(
        output / "audit.json",
        {
            "convergence": convergence,
            "dns_floor": residual_floor,
            "controls": controls,
            "training_window": stationarity,
        },
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
    for row in energy:
        axes[0].plot(times, row, alpha=0.4, lw=0.7)
    axes[0].plot(times, energy.mean(0), color="black", lw=2)
    axes[0].set(
        xlabel="Physical time", ylabel="Kinetic energy", title="Training trajectories after burn-in"
    )
    axes[1].plot(times, injection.mean(0), label="Injection")
    axes[1].plot(times, dissipation.mean(0), label="Dissipation")
    axes[1].legend()
    axes[1].set(xlabel="Physical time", title="Energy transfer to/from forcing")
    for name, fields in perturbations.items():
        spectrum = characterize(fields)["energy_spectrum"].mean(0).cpu().numpy()
        axes[2].loglog(np.arange(1, len(spectrum)), spectrum[1:] + 1e-16, label=name)
    axes[2].legend(fontsize=8)
    axes[2].set(
        xlabel="Wavenumber shell",
        ylabel="Shell-summed energy",
        title="Descriptors can miss wrong placement",
    )
    fig.savefig(output / "data_audit.png", dpi=170)
    fig.savefig(output / "data_audit.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for col, (name, fields) in enumerate(perturbations.items()):
        image = characterize(fields)["vorticity"][0].cpu().numpy()
        axes[0, col].imshow(image, origin="lower", cmap="RdBu_r", vmin=-10, vmax=10)
        axes[0, col].set_title(name)
        axes[1, col].imshow(
            (fields[0, 0] - truth[0, 0]).cpu(), origin="lower", cmap="RdBu_r", vmin=-2, vmax=2
        )
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Vorticity")
    axes[1, 0].set_ylabel("Velocity error")
    fig.savefig(output / "negative_controls.png", dpi=170)
    plt.close(fig)
    print(
        json.dumps(
            {
                "convergence": convergence,
                "dns_floor": residual_floor,
                "training_window": stationarity,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    audit(args.dataset, args.output, args.device)
