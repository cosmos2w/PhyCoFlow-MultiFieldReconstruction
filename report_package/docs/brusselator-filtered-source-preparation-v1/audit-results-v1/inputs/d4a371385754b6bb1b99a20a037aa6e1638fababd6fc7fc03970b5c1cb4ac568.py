"""Publishable field and spatial-statistic figures from recorded checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from canonical_benchmark import PROJECT, PilotData, load_checkpoint, make_model, reconstruct
from physical_metrics import characterize


@torch.no_grad()
def plot(run, output, arms, split="validation"):
    torch.set_num_threads(4)
    run, output = Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    resolved = json.loads((run / "resolved_config.json").read_text())
    cfg = resolved["config"]
    data = PilotData(PROJECT / cfg["dataset"], device=cfg["device"], sensors=cfg["sensors"])
    batch = next(data.evaluation_batches(split, snapshots=cfg["evaluation_snapshots"]))
    truth = (
        data.normalizer.decode(batch.target_fields)
        .transpose(1, 2)
        .reshape(-1, 3, data.n, data.n)
        .double()
    )
    fields = {"DNS": truth}
    for arm in arms:
        model = make_model(cfg, data)
        load_checkpoint(run / arm / "best.pt", model, resolved["config_hash"])
        model.eval()
        result = reconstruct(model, batch, steps=cfg["sampling_steps"], seed=2027)
        fields[arm] = data.normalizer.decode(result).transpose(1, 2).reshape_as(truth).double()
    stats = {name: characterize(value) for name, value in fields.items()}
    fig, axes = plt.subplots(
        len(fields), 4, figsize=(12, 2.4 * len(fields)), constrained_layout=True
    )
    for row, (name, value) in enumerate(fields.items()):
        maps = [*value[0], stats[name]["vorticity"][0]]
        truth_maps = [*truth[0], stats["DNS"]["vorticity"][0]]
        for col, (values, target) in enumerate(zip(maps, truth_maps)):
            limit = float(target.abs().quantile(0.995))
            image = axes[row, col].imshow(
                values.cpu(), origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit
            )
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col < 2:
                sensor_ids = batch.obs_indices[0, : data.sensors].cpu().numpy()
                axes[row, col].scatter(
                    sensor_ids % data.n, sensor_ids // data.n, s=2, c="black", alpha=0.55
                )
            if row == 0:
                axes[row, col].set_title(("u", "v", "p (unobserved)", "vorticity")[col])
            if row == len(fields) - 1:
                fig.colorbar(
                    image, ax=axes[:, col].tolist(), orientation="horizontal", shrink=0.7, pad=0.02
                )
        axes[row, 0].set_ylabel(name)
    fig.suptitle(f"Same {split} snapshot and noise draw; black dots mark velocity sensors")
    fig.savefig(output / f"reconstruction_{split}.png", dpi=180)
    fig.savefig(output / f"reconstruction_{split}.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for name, item in stats.items():
        spectrum = item["energy_spectrum"].mean(0).cpu().numpy()
        axes[0].loglog(np.arange(1, len(spectrum)), spectrum[1:] + 1e-16, label=name)
        for ax, moment in zip(axes[1:], ("S2_x", "S4_x")):
            values = item[moment].mean(0).cpu().numpy()
            ax.loglog(
                np.array([1, 2, 4, 8, 16, 32])[: len(values)] * 2 * np.pi / data.n,
                values,
                marker="o",
                ms=3,
                label=name,
            )
    axes[0].set(
        xlabel="Wavenumber shell", ylabel="Energy (shell sum)", title="Absolute spectral power"
    )
    axes[1].set(
        xlabel="Separation",
        ylabel="Second-order longitudinal increment",
        title="Spatial correlations (x direction)",
    )
    axes[2].set(
        xlabel="Separation",
        ylabel="Fourth-order longitudinal increment",
        title="Sensitivity to intermittent increments",
    )
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(output / f"spectra_increments_{split}.png", dpi=180)
    fig.savefig(output / f"spectra_increments_{split}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    plot(args.run, args.output, args.arms, args.split)
