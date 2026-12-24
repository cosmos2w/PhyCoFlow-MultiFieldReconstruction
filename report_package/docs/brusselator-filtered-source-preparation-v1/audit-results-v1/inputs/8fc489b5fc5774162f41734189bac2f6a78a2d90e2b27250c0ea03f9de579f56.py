"""Descriptive grouping sensitivity at fixed optimizer exposure; never new selection."""

import math
from numbers import Integral
from pathlib import Path

from analyze_canonical import aggregate
from confirmation_statistics import paired_effect, paired_sensitivity
from scale_ensemble_collect import collect_ensemble_rows

__all__ = ["collect_ensemble_rows", "summarize_ensemble", "render_ensemble_report"]

METADATA = {"arm", "control", "seed", "trajectory", "frame", "draw", "selected_step", "native_grid"}
PRIMARY = (
    "normalized_mse",
    "vorticity_relative_l2",
    "enstrophy_relative_error",
    "energy_dissipation_absolute_error",
)


def summarize_ensemble(rows, design, *, expected_cells, selection_seeds, draws=20000):
    """Use one exposure-matched Data control; keep old main arms as context only."""
    rows, cells = list(rows), list(expected_cells)
    children, anchors = design["children"], design["anchors"]
    count, sizes, final = design["optimizer_batch_size"], design["ensemble_sizes"], design["steps"]
    if (
        any(
            not isinstance(v, Integral) or isinstance(v, bool) or v <= 0
            for v in (count, final, design["main_optimizer_batch_size"], *sizes)
        )
        or not sizes
        or sizes != sorted(set(sizes))
        or sizes[0] != 4
        or any(count % size for size in sizes)
    ):
        raise ValueError(
            "positive budgets and distinct ordered divisible grouping sizes starting at four required"
        )
    families = sorted({child["arm"] for child in children.values()} - {"Data"})
    if (
        not families
        or set(families) - {"B", "ABC"}
        or set(children) != {"Data"} | {f"{arm}_g{size}" for arm in families for size in sizes}
    ):
        raise ValueError("all declared B/ABC groups and exactly one matched Data required")
    if (
        set(anchors) != {"Base", "MainData"} | {f"Main{arm}" for arm in families}
        or set(design["weights"]) != {"Data", *families}
        or design["weights"]["Data"] != 0
        or any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0
            for k, v in design["weights"].items()
            if k != "Data"
        )
    ):
        raise ValueError("complete main context and unchanged positive selected weights required")
    for label, child in children.items():
        expected = (
            ("Data", count)
            if label == "Data"
            else (label.split("_g")[0], int(label.split("_g")[1]))
        )
        if (child["arm"], child["ensemble_size"]) != expected:
            raise ValueError("child grouping identity mismatch")
    names = {**anchors, **{label: child["checkpoint"] for label, child in children.items()}}
    if len(set(names.values())) != len(names) or any(
        Path(path).name != "best.pt" for path in names.values()
    ):
        raise ValueError("distinct best checkpoint identities required")
    paths = {
        "selected": names,
        "final": {
            label: path if label == "Base" else str(Path(path).with_name("last.pt"))
            for label, path in names.items()
        },
    }
    if not rows or {row["arm"] for row in rows} != {
        path for mapping in paths.values() for path in mapping.values()
    }:
        raise ValueError("complete selected/final sensitivity and context checkpoint set required")
    metrics = sorted(set(rows[0]) - METADATA)
    if not set(PRIMARY) <= set(metrics) or any(
        set(row) - METADATA != set(metrics)
        or row.get("control") != "identity"
        or any(
            isinstance(row[k], bool)
            or not isinstance(row[k], (int, float))
            or not math.isfinite(row[k])
            for k in metrics
        )
        for row in rows
    ):
        raise ValueError("complete finite identity-control metric schema required")
    common = [
        key
        for key in metrics
        if key.startswith("common") and key.endswith("_vorticity_relative_l2")
    ]
    if len(common) != 1:
        raise ValueError("one common-support vorticity metric required")
    plotted = [
        *PRIMARY,
        *common,
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
    ]
    if not set(plotted) <= set(metrics):
        raise ValueError("independent structure diagnostics required")
    seeds = sorted({cell[0] for cell in cells})
    if (
        not selection_seeds
        or len(set(selection_seeds)) != len(selection_seeds)
        or not set(selection_seeds) <= set(seeds)
    ):
        raise ValueError("complete original method-selection source cohort required")
    cohorts = {"selection": sorted(selection_seeds)}
    if additional := sorted(set(seeds) - set(selection_seeds)):
        cohorts["additional"] = additional
    steps, contrasts = {}, {}
    for stage, mapping in paths.items():
        steps[stage], contrasts[stage] = {}, {}
        for label, path in mapping.items():
            steps[stage][label] = {}
            for seed in seeds:
                values = {
                    row["selected_step"]
                    for row in rows
                    if row["arm"] == path and row["seed"] == seed
                }
                if len(values) != 1 or any(
                    not isinstance(v, Integral) or isinstance(v, bool) or v < 0 for v in values
                ):
                    raise ValueError("one nonnegative step per source/checkpoint required")
                value = next(iter(values))
                if stage == "final" and label != "Base" and value != final:
                    raise ValueError(
                        "all final children and context anchors require matched update counts"
                    )
                steps[stage][label][str(seed)] = int(value)
            # Also validate context rows, without using them as exposure-matched controls.
            if label != "Data":
                effects = {
                    metric: paired_effect(
                        rows, path, mapping["Data"], metric, expected_cells=cells, draws=draws
                    )
                    for metric in plotted
                }
                if label in children:
                    contrasts[stage][label] = effects
    grouping = {
        arm: {
            f"{size}_vs_4": {
                metric: paired_effect(
                    rows,
                    paths["final"][f"{arm}_g{size}"],
                    paths["final"][f"{arm}_g4"],
                    metric,
                    expected_cells=cells,
                    draws=draws,
                )
                for metric in plotted
            }
            for size in sizes
            if size != 4
        }
        for arm in families
    }
    sensitivity = (
        {
            arm: {
                metric: paired_sensitivity(
                    rows,
                    paths["final"][f"{arm}_g{sizes[-1]}"],
                    paths["final"][f"{arm}_g4"],
                    metric,
                    expected_cells=cells,
                    source_cohorts=cohorts,
                    draws=draws,
                )
                for metric in PRIMARY
            }
            for arm in families
        }
        if len(sizes) > 1
        else {}
    )
    return {
        "design": design,
        "paths": paths,
        "metrics": metrics,
        "plotted_metrics": plotted,
        "means": {metric: aggregate(rows, metric) for metric in metrics},
        "per_source_means": {
            str(seed): {
                metric: aggregate([row for row in rows if row["seed"] == seed], metric)
                for metric in metrics
            }
            for seed in seeds
        },
        "steps": steps,
        "contrasts": contrasts,
        "grouping_contrasts": grouping,
        "largest_vs_four_sensitivity": sensitivity,
        "source_seeds": seeds,
        "source_cohorts": cohorts,
        "expected_cells": sorted(cells),
        "rows_per_checkpoint": len(cells),
        "examples_per_sensitivity_child": int(count * final),
        "examples_per_main_child": int(design["main_optimizer_batch_size"] * final),
        "bootstrap_draws": draws,
        "primary_checkpoint": "last.pt",
        "secondary_checkpoint": "best.pt",
        "fresh_confirmation_evaluated": False,
        "selected_replacement": None,
        "scientific_goal_complete": False,
        "interpretation": "Fixed optimizer exposure, different statistical grouping. Descriptive development effects only; main batch-four arms are unmatched context and no group is selected for confirmation.",
    }


def render_ensemble_report(summary, output, *, engineering_only=False):
    """Show every grouping, matched control and source without replacing selected recipes."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from canonical_benchmark import write_json
    from reportlab.platypus import PageBreak
    from scale_report import Manuscript, savefig

    output = Path(output)
    if (output / "report.json").exists() or (output / "manuscript.pdf").exists():
        raise FileExistsError("preserve existing ensemble report")
    if not isinstance(engineering_only, bool):
        raise TypeError("explicit Boolean engineering flag required")
    design = summary["design"]
    if not engineering_only and (
        summary["source_seeds"] != [142, 143, 144, 145, 146]
        or summary["rows_per_checkpoint"] != 960
        or design["optimizer_batch_size"] != 16
        or design["ensemble_sizes"] != [4, 8, 16]
        or design["steps"] != 200
    ):
        raise ValueError("complete declared production ensemble design required")
    output.mkdir(parents=True, exist_ok=True)
    sizes = design["ensemble_sizes"]
    families = sorted(summary["grouping_contrasts"])
    metrics = summary["plotted_metrics"]
    titles = [
        "MSE",
        "Native vorticity",
        "Enstrophy",
        "Dissipation abs.",
        metrics[4].split("_")[0].replace("common", "Common-") + " vorticity",
        "Vortex overlap (2 RMS)",
        "Vorticity tail",
    ]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    def pct(effect, key="relative_change"):
        return np.nan if effect[key] is None else 100 * effect[key]

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.1), constrained_layout=True)
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, arm in enumerate(families):
            effects = [summary["contrasts"]["final"][f"{arm}_g{size}"][metric] for size in sizes]
            ax.plot(
                range(len(sizes)),
                [pct(e) for e in effects],
                "o-",
                color=f"C{i}",
                ms=3,
                lw=0.8,
                label=arm,
            )
            for x, effect in enumerate(effects):
                lo, hi = pct(effect, "low"), pct(effect, "high")
                if np.isfinite([lo, hi]).all():
                    ax.plot([x, x], [lo, hi], color=f"C{i}", lw=0.8)
        ax.axhline(0, color=".6", lw=0.6)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set(title=title, xlabel="Statistical group size", ylabel="Error change vs Data (%)")
    axes.flat[0].legend(frameon=False)
    axes.flat[-1].set_axis_off()
    matched = savefig(fig, output, "matched_physics")
    entries = [(arm, key) for arm in families for key in summary["grouping_contrasts"][arm]]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.1), constrained_layout=True)
    for ax, metric, title in zip(axes, PRIMARY, titles[:4]):
        for i, (arm, key) in enumerate(entries):
            effect = summary["grouping_contrasts"][arm][key][metric]
            point, lo, hi = [pct(effect, k) for k in ("relative_change", "low", "high")]
            if np.isfinite(point):
                ax.plot(point, i, "o", color="#117A8B", ms=3)
            if np.isfinite([lo, hi]).all():
                ax.plot([lo, hi], [i, i], color="#117A8B", lw=0.8)
            else:
                ax.text(
                    0.02, i, "ratio CI undefined", transform=ax.get_yaxis_transform(), fontsize=5
                )
        ax.set_yticks(
            range(len(entries)),
            [arm + " " + key.replace("_", " ") for arm, key in entries],
            fontsize=6,
        )
        ax.invert_yaxis()
        ax.axvline(0, color=".6", lw=0.6)
        ax.set(title=title, xlabel="Error change vs group 4 (%)")
    grouping = savefig(fig, output, "grouping_effects")
    fig, axes = plt.subplots(2, 2, figsize=(9, 4.7), constrained_layout=True)
    for ax, metric, title in zip(axes.flat, PRIMARY, titles[:4]):
        for arm in families:
            effects = summary["largest_vs_four_sensitivity"].get(arm, {}).get(metric)
            if effects:
                ax.plot(
                    range(len(summary["source_seeds"])),
                    [pct(effects["per_source"][str(seed)]) for seed in summary["source_seeds"]],
                    "o-",
                    ms=3,
                    lw=0.8,
                    label=arm,
                )
        ax.axhline(0, color=".6", lw=0.6)
        ax.set_xticks(range(len(summary["source_seeds"])), summary["source_seeds"])
        ax.set(title=title, xlabel="Source seed", ylabel=f"Group {sizes[-1]} vs 4 (%)")
    axes.flat[0].legend(frameon=False)
    sources = savefig(fig, output, "grouping_sources")
    for filename, grouped in (
        ("all_metrics.csv", {"all": summary["means"]}),
        ("source_metrics.csv", summary["per_source_means"]),
    ):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["source", "stage", "method", "role", "checkpoint", *summary["metrics"]]
            )
            for seed, means in grouped.items():
                for stage, mapping in summary["paths"].items():
                    for label, path in mapping.items():
                        writer.writerow(
                            [
                                seed,
                                stage,
                                label,
                                "matched sensitivity"
                                if label in design["children"]
                                else "unmatched context",
                                path,
                                *[means[m][path] for m in summary["metrics"]],
                            ]
                        )
    paper = Manuscript(output)
    paper.paragraph("Does coherence grouping change physical reconstruction?", "TitlePaper")
    paper.paragraph(
        "Engineering fixture — not scientific efficacy evidence"
        if engineering_only
        else "Five-source Kolmogorov matched-exposure ensemble supplement"
    )
    paper.paragraph(
        f"This is not fresh confirmation. Statistical group sizes {', '.join(map(str, sizes))} share optimizer batch {design['optimizer_batch_size']}, {design['steps']} updates and {summary['examples_per_sensitivity_child']:,} example exposures per child. One new Data continuation is the matched control. Main batch-{design['main_optimizer_batch_size']} arms received {summary['examples_per_main_child']:,} exposures and remain unmatched context."
    )
    paper.paragraph(
        "B estimates cross-example Fourier relationships; A and C average per-snapshot costs. Fixed four-example forward chunks, deterministic paired sample/noise streams and concatenated differentiable endpoints keep optimizer exposure independent of statistical grouping. The training-only engineering checks of A/C grouping invariance do not establish physical efficacy."
    )
    paper.paragraph(
        "Shared weights: "
        + ", ".join(f"{arm} lambda={design['weights'][arm]:g}" for arm in families)
        + ". Original source-specific batch-four calibration is unchanged. Fixed coefficients do not imply fixed auxiliary gradient magnitudes. ABC averages its three calibrated terms; it is not an isolated deletion comparison with B alone."
    )
    paper.figure(
        matched,
        "Figure 1. Every group's final checkpoint versus the matched final Data control, on seven error diagnostics. Negative is better. Lines connect tried groups, not a claim of monotonicity or infinite-ensemble convergence. Error bars are descriptive 95% intervals.",
    )
    paper.story.append(PageBreak())
    paper.heading("2. Grouping effects at fixed exposure")
    paper.figure(
        grouping,
        "Figure 2. Within-family final grouping contrasts against group four. Negative favors the larger group. Every prescribed contrast is retained; no group is selected to replace the main confirmation candidate. Undefined ratios retain absolute effects in the numerical supplement and are not passes.",
    )
    paper.figure(
        sources,
        "Figure 3. Largest-versus-four grouping contrast by source. Lines identify families, not time. Complete selection/additional-source cohorts and leave-one-source-out effects are retained in report.json.",
    )
    paper.paragraph(
        f"Intervals use {summary['bootstrap_draws']:,} paired crossed source/trajectory bootstrap draws, seed 202709, after averaging frames and diffusion draws within cells. These are ratios of means, approximate, development-only and not multiplicity-adjusted. Few-source coverage is not guaranteed. No source or unfavorable metric is removed."
    )
    paper.story.append(PageBreak())
    paper.heading("3. Stopping and unmatched main-method context")
    paper.table(
        ["Sensitivity child", "Selected steps by source", "Zero-update sources"],
        [
            [
                label,
                ", ".join(
                    f"{seed}:{step}" for seed, step in summary["steps"]["selected"][label].items()
                ),
                ", ".join(
                    seed for seed, step in summary["steps"]["selected"][label].items() if step == 0
                )
                or "none",
            ]
            for label in design["children"]
        ],
    )
    paper.paragraph(
        "Primary comparisons above use fixed-final checkpoints. Complete selected-versus-selected Data contrasts remain in report.json and both stages' raw means are in all_metrics.csv. Selected no-ops are retained, not counted as successful refinement."
    )
    paper.table(
        ["Final context (Base unchanged)", "MSE", "Native vorticity error"],
        [
            [
                label,
                *[
                    f"{summary['means'][metric][summary['paths']['final'][label]]:.6g}"
                    for metric in PRIMARY[:2]
                ],
            ]
            for label in [*design["anchors"], "Data"]
        ],
    )
    paper.paragraph(
        "The context table is not an isolated statistical-grouping comparison: the original main controls differ in effective optimizer batch and total exposure. All computed metrics, including unfavorable integral, structure and pressure effects, remain available. This sensitivity does not establish PDE non-inferiority, universal benefit from ABC, transfer to another system or permission to open fresh confirmation. Dense paired training references remain part of the task. Forecasting and kl_only stay deferred."
    )
    paper.finish()
    write_json(output / "report.json", {**summary, "engineering_only": engineering_only})
