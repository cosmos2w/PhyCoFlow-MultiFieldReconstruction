"""Read terminal SSS benchmark arms and compare matched timing and loss stability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TERMS = ("State", "Scale", "Shape")


def _read(path):
    return json.loads(path.read_text())


def training_stats(history):
    scores = np.array([row["loss"] for row in history])
    if len(history) < 6 or not np.isfinite(scores).all() or not (scores.mean(axis=0) > 0).all():
        raise ValueError("require at least six finite epochs with positive mean components")
    for epoch, row in enumerate(history, 1):
        frames = [f for update in row["updates"] for f in update["frames"]]
        if row["epoch"] != epoch or len(set(frames)) != len(frames) or row["visits"] != len(frames):
            raise ValueError("inconsistent training exposures")
    duration = np.array([row["training_s"] for row in history])
    gradients = [u["gradient"] for row in history for u in row["updates"]]
    differences = np.diff(scores, axis=0)
    # A centered first difference removes any constant slope. No scalarized loss.
    return {
        "epochs": len(scores),
        "train_visits": sum(row["visits"] for row in history),
        "dataset_passes": sum(row["passes"] for row in history),
        "mean_seconds": float(duration.mean()),
        "median_seconds": float(np.median(duration)),
        "sd_seconds": float(duration.std(ddof=1)),
        "peak_reserved_gib": max(row["peak_reserved"] for row in history) / 2**30,
        "parts_seconds": {
            k: float(np.mean([r["parts"][k] for r in history])) for k in history[0]["parts"]
        },
        "unique_sites_mean": float(np.mean([len(row["sites"]) for row in history])),
        "state_unique_mean": float(np.mean([len(set(row["state_sites"])) for row in history])),
        "state_union": len({site for row in history for site in row["state_sites"]}),
        "model_query_union": len({site for row in history for site in row["sites"]}),
        "start": scores[:3].mean(axis=0).tolist(),
        "end": scores[-3:].mean(axis=0).tolist(),
        "change_pct": (100 * (scores[-3:].mean(axis=0) / scores[:3].mean(axis=0) - 1)).tolist(),
        "difference_sd_pct": (100 * differences.std(axis=0, ddof=1) / scores.mean(axis=0)).tolist(),
        "rises": (differences > 0).sum(axis=0).tolist(),
        "nonpositive_directional_products": (
            np.array([d["directional_products"] for d in gradients]) <= 0
        )
        .sum(axis=0)
        .tolist(),
        "gradient_norm_medians": np.median(
            [d["gradient_norms"] for d in gradients], axis=0
        ).tolist(),
        "scores": scores.tolist(),
    }


def compare(root, model, supports):
    baseline = _read(root / (model + "_source") / "assessment.json")
    result = {"source": {k: baseline[k] for k in ("score", "rmse", "redraw", "seconds")}}
    paired = None
    for support in supports:
        arm = root / f"{model}_{support}"
        done = _read(arm / "done.json")
        config = _read(arm / "config.json")
        history = _read(arm / "logs/history.json")
        validation = _read(arm / "validation/assessment.json")
        frames = [[u["frames"] for u in r["updates"]] for r in history]
        identity = (frames, {k: v for k, v in config.items() if k != "support"})
        if paired is None:
            paired = identity
        if (
            paired != identity
            or config["support"] != support
            or done["epochs"] != len(history)
            or done["visits"] != sum(r["visits"] for r in history)
            or [r["frames"] for r in validation["rows"]] != [r["frames"] for r in baseline["rows"]]
        ):
            raise ValueError("pair identities, histories or panels differ")
        data = training_stats(history)
        data["validation_seconds"] = validation["seconds"]
        for field in ("rmse", "score"):
            data[field] = validation[field]
            data[field + "_vs_source_pct"] = (
                100 * (np.array(validation[field]) / baseline[field] - 1)
            ).tolist()
        result[support] = data
    return result


def render(data, directory, supports):
    import matplotlib.pyplot as plt

    colors = {"full": "#183850", "redraw": "#c4572e", "reuse": "#007c78"}
    titles = {
        "full": "Full domain",
        "redraw": "Redraw, one site per cell",
        "reuse": "Redraw, reuse endpoints",
    }
    fig, axes = plt.subplots(
        len(data), 3, figsize=(12, 2.85 * len(data) + 1), layout="constrained", squeeze=False
    )
    for row, (model, arms) in enumerate(data.items()):
        for col, term in enumerate(TERMS):
            ax = axes[row, col]
            for name in supports:
                x = np.array(arms[name]["scores"])[:, col]
                ax.plot(
                    np.arange(1, len(x) + 1),
                    x,
                    color=colors[name],
                    marker="o",
                    ms=3,
                    label=titles[name],
                )
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            if not col:
                ax.set_ylabel(model + "   /   score")
            if not row:
                ax.set_title(term, weight="bold")
            if row == len(data) - 1:
                ax.set_xlabel("Epoch")
    fig.suptitle("TRAIN component scores on each arm’s spatial support", weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False
    )
    for ext in ("pdf", "png"):
        fig.savefig(directory / ("training." + ext), dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4), layout="constrained")
    for col, ax in enumerate(axes):
        for i, name in enumerate(supports):
            y = [
                arm[name]["mean_seconds"] if col == 0 else arm[name]["score_vs_source_pct"][col - 1]
                for arm in data.values()
            ]
            x = np.arange(len(data)) + (i - (len(supports) - 1) / 2) * 0.24
            ax.bar(x, y, width=0.21, color=colors[name], label=titles[name])
        ax.axhline(0, color="#374455", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(len(data)), data.keys(), fontsize=9)
        ax.set_title("Training time" if col == 0 else TERMS[col - 1], weight="bold")
        ax.set_ylabel("Seconds per epoch" if col == 0 else "Change from SOURCE (%)")
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle(
        "Training cost and full-domain VALIDATION scores   ·   lower is better", weight="bold"
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False
    )
    for ext in ("pdf", "png"):
        fig.savefig(directory / ("comparison." + ext), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", default=["DeepONet", "GeoFNO", "FFM"])
    parser.add_argument("--include-reuse", action="store_true")
    args = parser.parse_args()
    supports = ["full", "redraw"] + (["reuse"] if args.include_reuse else [])
    data = {name: compare(args.runs, name, supports) for name in args.models}
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    render(data, args.output, supports)


if __name__ == "__main__":
    main()
