"""Selected-method development synthesis; no fresh confirmation or additional selection."""

import math
from numbers import Integral
from pathlib import Path

from analyze_canonical import aggregate
from confirmation_statistics import paired_effect, paired_sensitivity
from scale_family_run import candidate_grid

METADATA = {"arm", "control", "seed", "trajectory", "frame", "draw", "selected_step", "native_grid"}
PRIMARY_METRICS = (
    "normalized_mse",
    "vorticity_relative_l2",
    "enstrophy_relative_error",
    "energy_dissipation_absolute_error",
)


def summarize_selected(rows, selection, *, expected_cells, draws=20000):
    """Summarize supplied complete development rows; callers authenticate source artifacts."""
    if selection["status"] != "selected_on_validation_only":
        raise ValueError("shared development selection required")
    rows, cells = list(rows), list(expected_cells)
    grid = candidate_grid(selection["b_definition"])
    chosen = {key: value for key, value in selection["groups"].items() if value is not None}
    selected_paths = {
        "Base": "Base/best.pt",
        "Data": grid["Data"]["checkpoint"],
        **{key: value["checkpoint"] for key, value in chosen.items()},
    }
    paths = {
        "selected": selected_paths,
        "final": {
            key: path if key == "Base" else str(Path(path).with_name("last.pt"))
            for key, path in selected_paths.items()
        },
    }
    expected_paths = {path for stage in paths.values() for path in stage.values()}
    if not rows or {row["arm"] for row in rows} != expected_paths:
        raise ValueError("every selected and final checkpoint must be supplied exactly")
    all_metrics = sorted(set(rows[0]) - METADATA)
    if not set(PRIMARY_METRICS) <= set(all_metrics) or any(
        set(row) - METADATA != set(all_metrics)
        or row.get("control", "identity") != "identity"
        or any(
            isinstance(row[key], bool)
            or not isinstance(row[key], (int, float))
            or not math.isfinite(row[key])
            for key in all_metrics
        )
        for row in rows
    ):
        raise ValueError("complete finite common metric schema and identity predictions required")
    common = [
        key
        for key in all_metrics
        if key.startswith("common") and key.endswith("_vorticity_relative_l2")
    ]
    if len(common) != 1:
        raise ValueError("one explicitly labeled common-support vorticity metric required")
    shown_metrics = [
        *PRIMARY_METRICS,
        common[0],
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
    ]
    if not set(shown_metrics) <= set(all_metrics):
        raise ValueError("independent structure diagnostics must be retained")
    seeds = sorted({cell[0] for cell in cells})
    selection_seeds = sorted(selection["seeds"])
    if not selection_seeds or not set(selection_seeds) <= set(seeds):
        raise ValueError("the source cohort must retain every method-selection source")
    cohorts = {"selection": selection_seeds}
    additional = sorted(set(seeds) - set(selection_seeds))
    if additional:
        cohorts["additional"] = additional
    contrasts, steps = {}, {}
    for stage, names in paths.items():
        contrasts[stage], steps[stage] = {}, {}
        for label, path in names.items():
            steps[stage][label] = {}
            for seed in seeds:
                values = {
                    row["selected_step"]
                    for row in rows
                    if row["arm"] == path and row["seed"] == seed
                }
                if len(values) != 1 or any(
                    not isinstance(value, Integral) or isinstance(value, bool) or value < 0
                    for value in values
                ):
                    raise ValueError(
                        "one nonnegative checkpoint step per method and source required"
                    )
                steps[stage][label][str(seed)] = int(next(iter(values)))
            if label != "Data":
                contrasts[stage][label] = {
                    metric: paired_effect(
                        rows, path, names["Data"], metric, expected_cells=cells, draws=draws
                    )
                    for metric in shown_metrics
                }
    # No averaging of snapshot percentages; complete crossed cells give equal source/trajectory weights.
    pooled = {metric: aggregate(rows, metric) for metric in all_metrics}
    per_source = {
        str(seed): {
            metric: aggregate([row for row in rows if row["seed"] == seed], metric)
            for metric in all_metrics
        }
        for seed in seeds
    }
    focus = selection["best_coherence"]
    sensitivity, comparators = {}, {}
    focus_label = None
    if focus is not None:
        matches = [
            label for label, choice in chosen.items() if choice["candidate"] == focus["candidate"]
        ]
        if len(matches) != 1 or selected_paths[matches[0]] != focus["checkpoint"]:
            raise ValueError("frozen best coherence must be a named selected family")
        focus_label = matches[0]
        sensitivity = {
            metric: paired_sensitivity(
                rows,
                focus["checkpoint"],
                selected_paths["Data"],
                metric,
                expected_cells=cells,
                source_cohorts=cohorts,
                draws=draws,
            )
            for metric in PRIMARY_METRICS
        }
        for label in ("Base", "PDE_assisted", "PDE_static"):
            if label in selected_paths:
                comparators[label] = {
                    metric: paired_effect(
                        rows,
                        focus["checkpoint"],
                        selected_paths[label],
                        metric,
                        expected_cells=cells,
                        draws=draws,
                    )
                    for metric in PRIMARY_METRICS
                }
    return {
        "paths": paths,
        "source_seeds": seeds,
        "source_cohorts": cohorts,
        "metrics": all_metrics,
        "plotted_metrics": shown_metrics,
        "means": pooled,
        "per_source_means": per_source,
        "steps": steps,
        "contrasts": contrasts,
        "focus_label": focus_label,
        "focus_sensitivity": sensitivity,
        "focus_comparators": comparators,
        "withheld_groups": [key for key, value in selection["groups"].items() if value is None],
        "expected_cells": sorted(cells),
        "rows_per_checkpoint": len(cells),
        "bootstrap_draws": draws,
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
        "interpretation": "Development-only, selection-conditional descriptive effects; no claim gates",
    }


def render_selected_report(summary, selection, output, *, engineering_only=False):
    """Render the supplied descriptive summary; source verification belongs to the collector."""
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
        raise FileExistsError("preserve the existing selected-method report; choose a new version")
    if not isinstance(engineering_only, bool):
        raise TypeError("explicit Boolean engineering label required")
    if not engineering_only and (
        summary["source_seeds"] != [142, 143, 144, 145, 146]
        or summary["rows_per_checkpoint"] != 960
    ):
        raise ValueError("production report requires the complete five-source validation design")
    output.mkdir(parents=True, exist_ok=True)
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
    selected = summary["contrasts"]["selected"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    def percent(effect, key="relative_change"):
        return np.nan if effect[key] is None else 100 * effect[key]

    labels = list(selected)
    values = np.array(
        [[percent(selected[label][metric]) for metric in metrics] for label in labels]
    )
    fig, ax = plt.subplots(figsize=(10, 1.8 + 0.34 * len(labels)), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd")
    im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=-20, vmax=20)
    ax.set_xticks(range(len(metrics)), titles, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                "undef." if not np.isfinite(value) else f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if np.isfinite(value) and abs(value) > 14 else "black",
            )
    fig.colorbar(im, ax=ax, shrink=0.8, label="Error change versus selected Data (%)")
    heat = savefig(fig, output, "selected_physics")

    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    for i, label in enumerate(label for label in labels if label != "Base"):
        points = [
            [percent(summary["contrasts"][stage][label][metric]) for metric in PRIMARY_METRICS[:2]]
            for stage in ("selected", "final")
        ]
        x, y = np.asarray(points).T
        color = f"C{i % 10}"
        ax.plot(x, y, color=color, lw=0.8)
        ax.plot(x[0], y[0], "o", color=color, label=label)
        ax.plot(x[1], y[1], "^", color=color)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set(xlabel="MSE change versus matched Data (%)", ylabel="Vorticity error change (%)")
    if len(labels) > 1:
        ax.legend(frameon=False, ncols=2, fontsize=7)
    stopping = savefig(fig, output, "stopping_sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), constrained_layout=True)
    for ax, metric, title in zip(axes, PRIMARY_METRICS[:2], ("MSE", "Native vorticity")):
        for i, label in enumerate(label for label in labels if label != "Base"):
            path = summary["paths"]["selected"][label]
            reference = summary["paths"]["selected"]["Data"]
            y = []
            for seed in summary["source_seeds"]:
                means = summary["per_source_means"][str(seed)][metric]
                y.append(100 * (means[path] / means[reference] - 1) if means[reference] else np.nan)
            ax.plot(range(len(y)), y, "o-", lw=0.7, ms=3, label=label)
        ax.set_xticks(range(len(summary["source_seeds"])), summary["source_seeds"])
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set(
            title=title,
            xlabel="Source training seed",
            ylabel="Error change versus source-matched Data (%)",
        )
    if len(labels) > 1:
        axes[1].legend(frameon=False, fontsize=6.5, ncols=2)
    sources = savefig(fig, output, "source_effects")

    fig, axes = plt.subplots(1, 4, figsize=(10, 5.1), constrained_layout=True)
    for ax, metric, title in zip(axes, PRIMARY_METRICS, titles[:4]):
        result = summary["focus_sensitivity"].get(metric)
        if result is None:
            ax.text(
                0.5,
                0.5,
                "No eligible\ncoherence choice",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue
        entries = {
            "All sources": result["aggregate"],
            **{f"{key} cohort": value for key, value in result["source_cohorts"].items()},
            **{f"Omit {key}": value for key, value in result["leave_one_source_out"].items()},
            **{f"Seed {key}": value for key, value in result["per_source"].items()},
        }
        for i, effect in enumerate(entries.values()):
            point, lo, hi = [percent(effect, key) for key in ("relative_change", "low", "high")]
            if np.isfinite(point):
                ax.plot(point, i, "o", color="#117A8B", ms=3)
            if np.isfinite([lo, hi]).all():
                ax.plot([lo, hi], [i, i], color="#117A8B", lw=0.8)
            else:
                ax.text(
                    0.02, i, "ratio CI undefined", fontsize=5.5, transform=ax.get_yaxis_transform()
                )
        ax.set_yticks(range(len(entries)), list(entries), fontsize=6.5)
        ax.invert_yaxis()
        ax.axvline(0, color="0.6", lw=0.6)
        ax.set(title=title, xlabel="Change versus Data (%)")
    sensitivity = savefig(fig, output, "focus_sensitivity")

    with (output / "all_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "method", "checkpoint", *summary["metrics"]])
        for stage, names in summary["paths"].items():
            for label, path in names.items():
                writer.writerow(
                    [
                        stage,
                        label,
                        path,
                        *[summary["means"][metric][path] for metric in summary["metrics"]],
                    ]
                )
    with (output / "source_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_seed", "stage", "method", *summary["metrics"]])
        for seed, means in summary["per_source_means"].items():
            for stage, names in summary["paths"].items():
                for label, path in names.items():
                    writer.writerow(
                        [
                            seed,
                            stage,
                            label,
                            *[means[metric][path] for metric in summary["metrics"]],
                        ]
                    )

    paper = Manuscript(output)
    paper.paragraph("Coherence post-training: selected-method physical trade-offs", "TitlePaper")
    paper.paragraph(
        "Engineering fixture — synthetic report-layout evidence"
        if engineering_only
        else "Five-source Kolmogorov development-validation supplement"
    )
    paper.paragraph(
        f"This is not fresh confirmation. The complete declared cohort contains {len(summary['source_seeds'])} "
        f"{'source labels' if engineering_only else 'source models'} and {summary['rows_per_checkpoint']} paired predictions per checkpoint. "
        "All settings were chosen on the original development cohort; the additional sources do not retune them."
    )
    if engineering_only:
        paper.paragraph(
            "The values in this engineering rendering must not be interpreted as turbulence reconstruction results."
        )
    paper.heading("1. Shared choices and physical fidelity")
    paper.paragraph(
        "A measures per-snapshot field distributions, B uses the explicitly revised Fourier relationships, "
        "and C measures per-snapshot topology. Enabled calibrated families are averaged, then weighted by lambda. "
        "Dense paired training targets remain available; no PDE labels enter coherence losses. "
        "Assisted PDE has DNS temporal-derivative labels; static PDE uses snapshot constraints. "
        "Residual reductions for a supervised constraint are not independent physical validation."
    )
    paper.table(
        ["Family", "Shared lambda", "Selected steps by source", "Zero-update sources"],
        [
            [
                label,
                str(selection["groups"][label]["weight"]),
                ", ".join(
                    f"{seed}:{step}" for seed, step in summary["steps"]["selected"][label].items()
                ),
                ", ".join(
                    seed for seed, step in summary["steps"]["selected"][label].items() if step == 0
                )
                or "none",
            ]
            for label in labels
            if label != "Base"
        ],
    )
    pde_presets = [
        f"{label}: {selection['groups'][label]['candidate']}"
        for label in ("PDE_assisted", "PDE_static")
        if selection["groups"].get(label)
    ]
    if pde_presets:
        paper.paragraph("Selected PDE presets: " + "; ".join(pde_presets) + ".")
    if summary["withheld_groups"]:
        paper.paragraph(
            "No eligible shared candidate: "
            + ", ".join(summary["withheld_groups"])
            + ". No fallback is substituted."
        )
    paper.figure(
        heat,
        "Figure 1. Selected-method error changes versus matched Data. Negative is better. "
        "Color saturates at ±20%; numbers do not. Gray cells denote undefined ratios. "
        "Common-support accuracy, integral quantities and structures can disagree with native vorticity.",
    )
    paper.story.append(PageBreak())
    paper.heading("2. Stopping and source dependence")
    paper.figure(
        stopping,
        "Figure 2. Selected checkpoints (circles) and fixed final checkpoints (triangles), "
        "each compared with its matched selected/final Data denominator. No-op selections are retained, "
        "not counted as successful post-training.",
    )
    paper.figure(
        sources,
        "Figure 3. Each source is shown separately; lines identify methods, not a temporal sequence. "
        "Selection and additional source cohorts remain separate in the numerical supplement.",
    )
    paper.paragraph(
        "The production design distinguishes three method-selection sources from two additional sources. "
        "The additional sources test stability across trained models but use the same development trajectories; this is not an "
        "independent trajectory confirmation. The five-source average must not replace unfavorable source-specific results."
    )
    paper.story.append(PageBreak())
    paper.heading("3. Descriptive uncertainty and claim boundary")
    paper.paragraph(
        f"Frozen best coherence family: {summary['focus_label'] or 'none eligible'}. "
        f"Intervals use {summary['bootstrap_draws']:,} paired crossed source/trajectory bootstrap draws, "
        "seed 202709, after averaging frames and diffusion draws within cells. Percent changes are ratios "
        "of means, not means of snapshot percentages. Intervals are approximate, selection-conditional "
        "and not multiplicity-adjusted; few-source coverage is not guaranteed."
    )
    paper.figure(
        sensitivity,
        "Figure 4. The frozen best coherence choice versus Data: complete cohort, source cohorts, "
        "leave-one-source-out and per-source effects. Every prespecified sensitivity is retained. "
        "Undefined ratio intervals are not passes of a superiority or non-inferiority criterion.",
    )
    if summary["focus_comparators"]:

        def interval_text(effect):
            if effect["low"] is None or effect["high"] is None:
                return f"Undefined ratio; difference {effect['absolute_difference']:.4g}"
            return f"{100 * effect['relative_change']:+.2f}% [{100 * effect['low']:+.2f}, {100 * effect['high']:+.2f}]"

        paper.table(
            [
                "Best coherence versus",
                "MSE change [95% interval]",
                "Vorticity change [95% interval]",
            ],
            [
                [
                    label,
                    interval_text(values["normalized_mse"]),
                    interval_text(values["vorticity_relative_l2"]),
                ]
                for label, values in summary["focus_comparators"].items()
            ],
        )
    paper.paragraph(
        "These contrasts do not establish PDE non-inferiority, an incremental advantage from combining "
        "all three families, or transfer to another system. The full metric tables retain unfavorable "
        "pressure, enstrophy, dissipation and structure effects. Sensor-preserving smoothing, fixed-coefficient "
        "deletions, ensemble/sensor/noise/regime sensitivities and fresh confirmation are separate evidence. "
        "Brusselator and KS remain conditional on Kolmogorov usefulness and PDE-comparability criteria."
    )
    paper.finish()
    write_json(
        output / "report.json",
        {**summary, "selection": selection, "engineering_only": engineering_only},
    )
