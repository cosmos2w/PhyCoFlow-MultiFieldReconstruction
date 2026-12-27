"""Compare two reconstructions using a shared panel of single-state measurements."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .coherence_comparison import _save_figure
from .increment_panel import IncrementPanel


def lag_metrics(panel, name, *, sign_floor=0.0):
    """Summarize member measurements. Near-zero reference signs are unresolved."""
    if not np.isfinite(sign_floor) or sign_floor < 0:
        raise ValueError("sign floor must be finite and nonnegative")
    panel = panel.global_projection()
    values = panel.models[name].values
    spec = panel.spec
    labels = spec.labels
    for q, (left, right) in enumerate(spec.pairs):
        for i, lag in enumerate(spec.lags):
            x = values[:, :, q, i]
            target = panel.reference[:, q, i]
            diff = x - target[:, None]
            valid = np.abs(target) > sign_floor
            oriented = np.sign(target[valid])[:, None] * x[valid]
            signed = left != right
            yield {
                "model": name,
                "query": labels[q],
                "direction": lag.direction,
                "distance": lag.distance,
                "unit": spec.distance_unit,
                "origins": lag.origins,
                "weight": lag.weight,
                "reference": target.mean(),
                "prediction": x.mean(),
                "bias": diff.mean(),
                "member_mae": np.abs(diff).mean(),
                "mean_curve_mae": np.abs(diff.mean(axis=1)).mean(),
                "member_sd": x.std(axis=1).mean() if x.shape[1] > 1 else None,
                "resolved_reference_members": oriented.size if signed else None,
                "opposite": int((oriented < -sign_floor).sum()) if signed else None,
                "unresolved": int((np.abs(oriented) <= sign_floor).sum()) if signed else None,
            }


def compare_increment_scores(panel, *, before, after, block_size=None, seed=20261210):
    """Return a summary list and an iterator over matched condition scores, without plotting."""
    if before == after or not {before, after}.issubset(panel.models):
        raise ValueError("select two distinct model names in the panel")
    n = len(panel.spec.sample_ids)
    draws = None
    if block_size is not None:
        if block_size < 1 or n % block_size or n // block_size < 2:
            raise ValueError("paired intervals require at least two complete equal blocks")
        count = n // block_size
        draws = np.random.default_rng(seed).integers(count, size=(10000, count))
    previous = panel.scores(before)
    current = panel.scores(after)
    summary = []
    for query, terms in previous.items():
        for term, x in terms.items():
            y = current[query][term]
            delta = y - x
            low = high = None
            if draws is not None:
                blocks = delta.reshape(-1, block_size).mean(axis=1)
                low, high = np.quantile(blocks[draws].mean(axis=1), [0.025, 0.975])
            summary.append(
                {
                    "query": query,
                    "component": term,
                    "before": x.mean(),
                    "after": y.mean(),
                    "change": delta.mean(),
                    "low95": low,
                    "high95": high,
                }
            )
    frames = (
        {
            "sample_id": sample,
            "query": query,
            "component": term,
            "before": x[i],
            "after": current[query][term][i],
        }
        for query, terms in previous.items()
        for term, x in terms.items()
        for i, sample in enumerate(panel.spec.sample_ids)
    )
    return summary, frames


def _write(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def _overview(plt, output, title, summary, errors, spec):
    # Each row is one complete curve. Lag diagnostics on the right are not additive scores.
    figures = []
    scores = {row["query"]: row for row in summary if row["component"] == "score"}
    changes = {(row["query"], row["component"]): row["change"] for row in summary}
    labels = spec.labels
    width = len(spec.lags)
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import FuncFormatter

    limit = float(np.max(np.abs(errors))) or 1.0
    threshold = 10.0 ** (np.floor(np.log10(limit)) - 2)
    norm = SymLogNorm(linthresh=threshold, vmin=-limit, vmax=limit)
    extent = max(abs(item["change"]) for item in scores.values()) or 1.0
    knee = 10.0 ** (np.floor(np.log10(extent)) - 2)
    for start in range(0, len(labels), 16):
        chunk = labels[start : start + 16]
        groups = ["Scale", "Self"] + (["Mutual"] if len(spec.fields) > 1 else [])
        keys = groups + list(chunk)
        fig, (axis, terms, matrix) = plt.subplots(
            1,
            3,
            figsize=(10 + max(4, width * 0.68), 2.5 + 0.37 * len(keys)),
            gridspec_kw={"width_ratios": (5, 3.65, max(4, width * 0.68))},
            layout="constrained",
        )
        fig.suptitle(title, fontsize=13, fontweight="bold")
        interval = scores["Scale"]["low95"] is not None
        axis.set_title(
            "Change in full-curve score" + ("  •  paired 95% intervals" if interval else "")
        )
        axis.set_xscale("symlog", linthresh=knee)
        if all(scores[key]["change"] == 0 for key in keys) and not interval:
            axis.set_xlim(-knee, knee)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axis.axvline(0, color="#47555e", lw=1)
        axis.axhspan(-0.5, len(groups) - 0.5, color="#edf1f5", zorder=-1)
        for row, key in enumerate(keys):
            item = scores[key]
            color = "#aa401e" if item["change"] > 0 else "#116b76"
            if interval:
                axis.hlines(row, item["low95"], item["high95"], color=color, lw=1.6)
            axis.scatter(item["change"], row, color=color, s=26)
            for col, component in enumerate(("attraction", "separation", "score")):
                value = changes[key, component] * (-1 if component == "separation" else 1)
                terms.text(
                    col,
                    row,
                    f"{value:+.4g}" if value else "0",
                    ha="center",
                    va="center",
                    color=color if col == 2 else "#364353",
                    fontsize=9,
                    fontweight="bold" if col == 2 else "normal",
                )
        terms.set_xlim(-0.5, 2.5)
        terms.set_ylim(len(keys) - 0.5, -0.5)
        terms.set_xticks([0, 1, 2], ["Δ attraction", "−Δ separation", "Δ score"])
        terms.tick_params(axis="x", length=0, labelsize=10)
        terms.xaxis.tick_top()
        terms.set_yticks([])
        terms.spines[:].set_visible(False)
        terms.axhspan(-0.5, len(groups) - 0.5, color="#edf1f5", zorder=-1)
        terms.set_xlabel("Score = attraction − separation")
        axis.set_yticks(range(len(keys)), keys)
        axis.set_ylim(len(keys) - 0.5, -0.5)
        axis.set_xlabel("After minus before    ·    symmetric log scale")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        image = matrix.imshow(
            errors[start : start + len(chunk)],
            cmap="RdBu_r",
            norm=norm,
            aspect="auto",
            extent=(-0.5, width - 0.5, len(keys) - 0.5, len(groups) - 0.5),
        )
        matrix.set_ylim(len(keys) - 0.5, -0.5)
        matrix.set_title("Change in member MAE by lag")
        matrix.set_xticks(
            range(width), [f"{lag.direction}\n{lag.distance:.4g}" for lag in spec.lags]
        )
        matrix.set_xlabel(f"Directed separation ({spec.distance_unit})")
        matrix.set_yticks([])
        matrix.spines[:].set_visible(False)
        matrix.text(
            0.5,
            1 - 0.5 * len(groups) / len(keys),
            "Blue improves   /   red worsens",
            transform=matrix.transAxes,
            ha="center",
            va="center",
            color="#435567",
        )
        fig.colorbar(
            image,
            ax=matrix,
            fraction=0.075,
            pad=0.025,
            shrink=0.85,
            format=FuncFormatter(lambda x, _: f"{x:g}"),
        )
        figures.append(_save_figure(fig, output, f"changes_{start // 16 + 1:02d}"))
    return figures


def _curves(plt, output, title, panel, before, after, focus):
    spec = panel.spec
    indices = {label: i for i, label in enumerate(spec.labels)}
    directions = list(dict.fromkeys(lag.direction for lag in spec.lags))
    means = [panel.reference.mean(axis=0)] + [
        panel.models[name].values.mean(axis=(0, 1)) for name in (before, after)
    ]
    figures = []
    for start in range(0, len(focus), 4):
        chunk = focus[start : start + 4]
        fig, axes = plt.subplots(
            len(chunk),
            len(directions),
            squeeze=False,
            sharey="row",
            figsize=(max(9, 5 * len(directions)), 1.5 + 2.25 * len(chunk)),
            layout="constrained",
        )
        fig.suptitle(
            title + "\nMean signed products in TRAIN units", fontsize=13, fontweight="bold"
        )
        for row, label in enumerate(chunk):
            q = indices[label]
            for col, direction in enumerate(directions):
                axis = axes[row, col]
                ids = sorted(
                    (i for i, lag in enumerate(spec.lags) if lag.direction == direction),
                    key=lambda i: spec.lags[i].distance,
                )
                x = [spec.lags[i].distance for i in ids]
                axis.axhline(0, color="#a8b6c2", lw=0.9)
                for data, name, style, color in zip(
                    means,
                    ("Reference", before, after),
                    ("o-", "s--", "D-."),
                    ("#253548", "#b55721", "#00796f"),
                    strict=True,
                ):
                    axis.plot(x, data[q, ids], style, color=color, label=name, lw=2, ms=5)
                axis.set_xticks(x)
                axis.grid(axis="y", alpha=0.15)
                axis.spines[["right", "top"]].set_visible(False)
                if col == 0:
                    axis.set_ylabel(label, fontweight="bold")
                if row == 0:
                    axis.set_title(direction)
                if row == len(chunk) - 1:
                    axis.set_xlabel(f"Separation ({spec.distance_unit})")
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="outside lower center",
            ncol=3,
            frameon=False,
        )
        figures.append(_save_figure(fig, output, f"curves_{start // 4 + 1:02d}"))
    return figures


def render_increment_comparison(
    panel: IncrementPanel,
    output_dir,
    *,
    before,
    after,
    focus=None,
    block_size=None,
    seed=20261210,
    sign_floor=0.0,
):
    """Write a new versioned bundle, with no inference, observer fit or legacy cache update."""
    import matplotlib.pyplot as plt

    spec = panel.spec
    focus = spec.labels if focus is None else tuple(focus)
    if not focus or not set(focus).issubset(spec.labels) or len(set(focus)) != len(focus):
        raise ValueError("select distinct measured queries")
    summary, frames = compare_increment_scores(
        panel, before=before, after=after, block_size=block_size, seed=seed
    )
    curves = panel.global_projection()
    lag_rows = [list(lag_metrics(curves, name, sign_floor=sign_floor)) for name in (before, after)]
    mae = np.array([[item["member_mae"] for item in rows] for rows in lag_rows])
    errors = (mae[1] - mae[0]).reshape(len(spec.pairs), -1)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "frame_scores.csv", frames)
    _write(output / "summary.csv", summary)
    _write(output / "lags.csv", lag_rows[0] + lag_rows[1])
    coverage = "all queries" if spec.exhaustive else "sampled queries"

    def label(name):
        model = panel.models[name]
        return f"{name} ({model.values.shape[1]} member" + (
            "s)" if model.values.shape[1] > 1 else ")"
        )

    title = (
        f"{spec.dataset}   /   {spec.split}   ·   {len(spec.sample_ids)} conditions"
        f"   ·   {coverage}\n{label(before)}   →   {label(after)}"
    )
    if panel.roots is not None:
        title += f"   ·   regional score α={panel.locality:g}, bins {panel.bins}   ·   global lag plots"
    figures = _overview(plt, output, title, summary, errors, spec)
    figures.extend(_curves(plt, output, title, curves, before, after, focus))
    result = {
        "schema": "increment_comparison_v1",
        "panel": panel.metadata(),
        "coverage": coverage,
        "before": before,
        "after": after,
        "focus": focus,
        "sign_floor": sign_floor,
        "figures": figures,
        "bootstrap": None
        if block_size is None
        else {"block_size": block_size, "seed": seed, "draws": 10000},
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result
