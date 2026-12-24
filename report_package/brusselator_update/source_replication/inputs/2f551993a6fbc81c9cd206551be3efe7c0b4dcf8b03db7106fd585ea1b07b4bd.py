"""Presentation only: authenticate and display locked confirmation numbers, never retest/select."""

import json
import shutil
from pathlib import Path

from canonical_benchmark import file_sha256, write_json

PRIMARY = [
    "normalized_mse",
    "vorticity_relative_l2",
    "enstrophy_relative_error",
    "energy_dissipation_absolute_error",
]
TITLES = {
    "normalized_mse": "MSE",
    "vorticity_relative_l2": "Native vorticity",
    "enstrophy_relative_error": "Enstrophy",
    "energy_dissipation_absolute_error": "Dissipation abs.",
    "vortex_overlap_error_2sigma": "Vortex overlap",
    "vorticity_tail_contribution_relative_l2": "Vorticity tail",
}


def render_confirmation_report(analysis_path, output, *, analysis_sha256):
    """Render one complete canonical analysis, preserving every result and its source digest."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from reportlab.platypus import PageBreak
    from scale_report import Manuscript, savefig

    analysis_path, output = Path(analysis_path), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("preserve the existing confirmation paper")
    if file_sha256(analysis_path) != analysis_sha256:
        raise ValueError("confirmation report input checksum mismatch")
    result = json.loads(analysis_path.read_text())
    if result["status"] != "completed_locked_numerical_analysis" or result["decisions"] is None:
        raise ValueError("confirmation gate report requires a completed canonical analysis")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(analysis_path, output / "analysis.json")
    with (output / "contrasts.csv").open("w") as handle:
        writer = csv.writer(handle)
        fields = [
            "candidate_mean",
            "reference_mean",
            "absolute_difference",
            "difference_low",
            "difference_high",
            "relative_change",
            "low",
            "high",
            "relative_status",
        ]
        writer.writerow(["stage", "method", "metric", *fields])
        for stage, labels in result["contrasts"].items():
            for label, metrics in labels.items():
                for metric, effect in metrics.items():
                    writer.writerow([stage, label, metric, *[effect[key] for key in fields]])
    with (output / "means.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "checkpoint", "mean"])
        for metric, arms in result["means"].items():
            for arm, mean in arms.items():
                writer.writerow([metric, arm, mean])
    claims = result["decisions"]["claims"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    def pct(effect, key="relative_change"):
        return np.nan if effect[key] is None else 100 * effect[key]

    def interval(ax, effect, y, color, marker="o"):
        if effect["low"] is not None:
            ax.plot([pct(effect, "low"), pct(effect, "high")], [y, y], color=color, lw=1)
        ax.plot(pct(effect), y, marker, color=color, ms=4)

    def formatted(effect):
        if effect["low"] is None:
            return f"undefined ratio; difference {effect['absolute_difference']:+.3g}"
        return f"{pct(effect):+.2f}% [{pct(effect, 'low'):+.2f}, {pct(effect, 'high'):+.2f}]"

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), constrained_layout=True)
    for ax, (name, claim) in zip(axes, claims.items()):
        labels = []
        for i, check in enumerate(claim["checks"]):
            effect = check["effect"]
            labels.append(
                f"{effect['candidate']} / {effect['reference']}\n{TITLES[effect['metric']]}"
            )
            interval(ax, effect, i, "#117A8B" if check["passed"] else "#BA3D42")
            ax.plot(100 * check["margin"], i, "|", ms=12, color="black")
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(
            name + "\nordered gate: " + ("PASS" if claim["passes_ordered_gate"] else "NOT PASSED"),
            fontsize=8,
        )
        ax.set_xlabel("Relative error change (%)")
    ordered = savefig(fig, output, "ordered_checks")
    shown = [
        *PRIMARY,
        *[
            metric
            for metric in result["metrics"]
            if metric.startswith("common") and metric.endswith("_vorticity_relative_l2")
        ],
        *[
            metric
            for metric in ("vortex_overlap_error_2sigma", "vorticity_tail_contribution_relative_l2")
            if metric in result["metrics"]
        ],
    ]
    labels = list(result["contrasts"]["selected"])
    values = np.array(
        [
            [pct(result["contrasts"]["selected"][label][metric]) for metric in shown]
            for label in labels
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 2 + 0.4 * len(labels)), constrained_layout=True)
    limit = max(1.0, float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 1.0)
    im = ax.imshow(
        values,
        aspect="auto",
        cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd"),
        vmin=-limit,
        vmax=limit,
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(
        range(len(shown)),
        [TITLES.get(metric, metric.split("_")[0] + " vorticity") for metric in shown],
        rotation=25,
        ha="right",
    )
    for i, label in enumerate(labels):
        for j, metric in enumerate(shown):
            effect = result["contrasts"]["selected"][label][metric]
            star = (
                "*"
                if effect["low"] is not None and (effect["high"] < 0 or effect["low"] > 0)
                else ""
            )
            ax.text(
                j,
                i,
                f"{values[i, j]:+.2f}{star}" if np.isfinite(values[i, j]) else "undef.",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(values[i, j]) > 0.65 * limit else "black",
            )
    fig.colorbar(im, ax=ax, label="Error change versus selected Data (%)")
    selected = savefig(fig, output, "selected_physics")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, metric in zip(axes.flat, PRIMARY):
        for i, label in enumerate(labels):
            interval(ax, result["contrasts"]["selected"][label][metric], i - 0.12, "#117A8B")
            interval(ax, result["contrasts"]["final"][label][metric], i + 0.12, "#CC7A00", "s")
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(TITLES[metric])
        ax.set_xlabel("Error change versus stage-matched Data (%)")
    stopping = savefig(fig, output, "stopping_sensitivity")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), constrained_layout=True)
    for ax, metric in zip(axes.flat, PRIMARY):
        sensitivity = result["source_sensitivity"][metric]
        effects = {
            "All sources": sensitivity["aggregate"],
            **{f"Cohort: {name}": effect for name, effect in sensitivity["source_cohorts"].items()},
            **{f"Source {seed}": effect for seed, effect in sensitivity["per_source"].items()},
            **{
                f"Without {seed}": effect
                for seed, effect in sensitivity["leave_one_source_out"].items()
            },
        }
        for i, effect in enumerate(effects.values()):
            interval(ax, effect, i, "#117A8B")
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_yticks(range(len(effects)), list(effects), fontsize=7)
        ax.invert_yaxis()
        ax.set_title(TITLES[metric])
        ax.set_xlabel("B error change versus Data (%)")
    source_fig = savefig(fig, output, "source_sensitivity")
    paper = Manuscript(output)
    paper.paragraph("Locked confirmation of coherence post-training", "TitlePaper")
    if result["engineering_only"]:
        paper.paragraph(
            "Engineering fixture — not fresh scientific evidence. Gate values below test presentation, not the paper's scientific claims."
        )
    paper.heading("Abstract")
    verdict = "; ".join(
        f"{name}: {'PASS' if claim['passes_ordered_gate'] else 'NOT PASSED'}"
        for name, claim in claims.items()
    )
    paper.paragraph(
        "This report displays the complete frozen canonical analysis: " + verdict + ". "
        "These decisions use the predeclared ordered, all-required endpoint rules. Later numerical passes cannot replace an earlier failed gate. "
        "PDE comparability means non-inferiority on named endpoints, not equality or superiority to every physical diagnostic."
    )
    cells = result["expected_cells"]
    counts = [len({cell[i] for cell in cells}) for i in range(4)]
    paper.paragraph(
        f"The analysis includes {counts[0]} source models, {counts[1]} initial-condition trajectories, {counts[2]} interior frames and {counts[3]} diffusion draws, with all selected/final checkpoints retained. "
        f"Intervals use {result['bootstrap_draws']:,} paired crossed source/trajectory bootstrap draws, seed {result['bootstrap_seed']}. "
        "Frames and diffusion draws are averaged within cells; pixels are not independent replications."
    )
    paper.figure(
        ordered,
        "Figure 1. Every primary numerical check. Points and lines show error changes and two-sided 95% intervals; black ticks mark strict upper-bound margins. Teal/red indicate individual numerical checks, not permission to bypass the ordered sequence. Undefined ratios cannot establish a gate.",
    )
    paper.story.append(PageBreak())
    paper.heading("1. Exact checks and engineering margins")
    paper.paragraph(
        "Usefulness requires native-vorticity superiority, MSE non-inferiority at 5%, and enstrophy/dissipation guardrails at 10%, against Data. PDE comparability requires MSE below 5% and vorticity below 10% against both PDE controls. ABC increment requires vorticity superiority and the MSE/integral guardrails against both B and AB. Usefulness and increment also require actual nonzero updates on every source."
    )
    table = []
    for name, claim in claims.items():
        for check in claim["checks"]:
            effect = check["effect"]
            table.append(
                [
                    f"{effect['candidate']} / {effect['reference']}: {TITLES[effect['metric']]}",
                    formatted(effect),
                    f"<{100 * check['margin']:.0f}%",
                    "yes" if check["passed"] else "no",
                ]
            )
    paper.table(
        ["Comparison / error", "Point change [95% interval]", "Upper bound", "Check passed"], table
    )
    paper.paragraph(
        "Margins are engineering tolerances, not physical constants. A nonsignificant superiority comparison is not a non-inferiority result. These approximate percentile intervals with only five source models do not have an exact coverage guarantee; claim ordering does not remove that limitation."
    )
    paper.story.append(PageBreak())
    paper.heading("2. Physical accuracy beyond MSE")
    paper.figure(
        selected,
        "Figure 2. Every selected method versus selected Data. Negative error changes favor the method. Stars mark ordinary descriptive intervals excluding zero in either direction, not separate confirmatory discoveries. The color scale is symmetric and does not clip extremes. All 67 computed metrics are retained in the numerical archive and CSV exports.",
    )
    candidate = result["arms"]["candidate"]
    for metric in PRIMARY:
        paper.paragraph(
            f"{candidate} versus Data, {TITLES[metric]}: "
            + formatted(result["contrasts"]["selected"][candidate][metric])
            + "."
        )
    paper.paragraph(
        "Native-grid vorticity, common-support vorticity, integral errors and structure localization address different aspects of reconstruction. Better residual or high-frequency error alone is not universal physical recovery. B is the current full-complex spectral-relation/cross-band-covariance objective, not historical B_F*. ABC directly averages calibrated A/B/C losses; it is not FlowOPD specialist distillation."
    )
    paper.story.append(PageBreak())
    paper.heading("3. Final-checkpoint sensitivity")
    paper.figure(
        stopping,
        "Figure 3. Selected checkpoints (teal circles) and final checkpoints (orange squares), each against Data at the same stopping policy. Base is unchanged. Final sensitivity is not a fallback test or replacement for an unfavorable selected result. All family methods, including selected no-ops, remain visible.",
    )
    paper.paragraph(
        "The selected recipe was fixed using development data before this confirmation. A/C/AC step-zero selections are not successful refinements. Fixed-coefficient deletions and matched-exposure ensemble-size trials are separate development controls and do not justify swapping these checkpoints."
    )
    paper.story.append(PageBreak())
    paper.heading("4. Source and cohort sensitivity")
    paper.figure(
        source_fig,
        "Figure 4. B versus Data on the four primary/guardrail metrics: full aggregate, declared source cohorts, each source and every leave-one-source-out aggregate. These are descriptive sensitivities, not alternate source-selection rules. No source is removed from the main test.",
    )
    paper.paragraph(
        "The first three source models participated in method selection. Sources 145/146 are limited additional-source replication, not a high-powered independent model cohort. Fresh trajectories avoid reuse of development states but do not erase method-selection history. The common crossed resampling keeps candidate/comparator pairing intact."
    )
    paper.story.append(PageBreak())
    paper.heading("5. Control comparators and sensitivity margins")
    paper.table(
        ["PDE / baseline comparison", *[TITLES[m] for m in PRIMARY]],
        [
            [name, *[formatted(effects[m]) for m in PRIMARY]]
            for name, effects in result["decisions"]["control_contrasts"].items()
        ],
    )
    paper.paragraph(
        "PDE-versus-Data/Base effects are retained so that comparability cannot be interpreted as matching a universally superior oracle. In particular, adverse integral errors remain scientific evidence even when PDE vorticity improves."
    )
    paper.table(
        ["MSE / PDE-vorticity margins", "Usefulness", "PDE comparison", "ABC increment"],
        [
            [
                f"{100 * item['mse_margin']:.0f}% / {100 * item['pde_vorticity_margin']:.0f}%",
                *[
                    "pass" if item["passes_ordered_gates"][name] else "not passed"
                    for name in claims
                ],
            ]
            for item in result["decisions"]["margin_sensitivity"]
        ],
    )
    paper.paragraph(
        "The primary margins remain 5% MSE and 10% PDE-vorticity. Tighter alternatives are displayed without retrospective margin selection. Integral guardrails remain 10% throughout."
    )
    paper.story.append(PageBreak())
    paper.heading("6. Scope, next systems and reproducibility")
    paper.table(
        ["Checkpoint", "Frozen step by source"],
        [
            [
                arm,
                "; ".join(
                    f"{seed}: {','.join(map(str, steps))}" for seed, steps in sources.items()
                ),
            ]
            for arm, sources in result["selected_steps"].items()
        ],
    )
    paper.paragraph(
        "Brusselator/KS extension is conditional on the primary usefulness and joint PDE-comparability gates. ABC-increment failure limits claims that all three families are needed; it is not alone a stop for extension if the first two gates pass. Canonical success cannot establish performance in an unknown-PDE complex system without application-specific evidence."
    )
    paper.paragraph(
        "The Re=30 and sensor/noise conditions are separately labeled descriptive transfer studies, not alternate chances to pass the canonical test. Re=60 remains withheld after failed DNS screens. No forecasting, kl_only or 512-grid reconstruction claim is made. Numerical refinements and independent metrics reduce specific caveats, not every possible modeling uncertainty."
    )
    paper.paragraph(
        "This presentation does not recompute decisions, resample intervals or select methods. The complete input analysis is copied byte-for-byte, with all metrics and provenance preserved. Locked source, checkpoint, data and code hashes are recorded in the original analysis and evaluation receipts. Analysis SHA256: "
        + analysis_sha256
        + "."
    )
    paper.finish()
    if (
        file_sha256(analysis_path) != analysis_sha256
        or file_sha256(output / "analysis.json") != analysis_sha256
    ):
        raise ValueError("confirmation numerical analysis changed during rendering")
    write_json(
        output / "render-receipt.json",
        {
            "status": "rendered_confirmation_paper_pending_visual_review",
            "analysis_path": str(analysis_path.resolve()),
            "analysis_sha256": analysis_sha256,
            "renderer_sha256": file_sha256(__file__),
            "artifacts": {p.name: file_sha256(p) for p in output.iterdir() if p.is_file()},
            "engineering_only": result["engineering_only"],
            "main_confirmation_evaluated": result["main_confirmation_evaluated"],
            "scientific_goal_complete": False,
        },
    )
