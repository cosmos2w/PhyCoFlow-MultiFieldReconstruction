"""Reproducible tables, paired cluster intervals, and figures for canonical runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


def cluster_means(rows, arm, metric):
    grouped = defaultdict(list)
    for row in rows:
        if row["arm"] == arm:
            grouped[(row["seed"], row["trajectory"])].append(row[metric])
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def paired_ratio_interval(rows, candidate, reference, metric, *, draws=2000):
    """Paired two-way cluster bootstrap over training seeds and held-out trajectories.

    Frames and generation draws are averaged within each seed/trajectory cell.
    The sampled seed and trajectory indices are shared by candidate and comparator.
    """
    a, b = cluster_means(rows, candidate, metric), cluster_means(rows, reference, metric)
    if a.keys() != b.keys() or not a:
        raise ValueError("paired inference requires identical nonempty seed/trajectory cells")
    seeds = sorted({k[0] for k in a})
    trajectories = sorted({k[1] for k in a})
    if len(a) != len(seeds) * len(trajectories):
        raise ValueError("seed/trajectory cells must form a complete crossed design")
    aa = np.array([[a[s, t] for t in trajectories] for s in seeds])
    bb = np.array([[b[s, t] for t in trajectories] for s in seeds])
    if not np.isfinite(aa).all() or not np.isfinite(bb).all() or bb.mean() <= 0:
        raise ValueError("interval requires finite errors and a positive reference mean")
    rng = np.random.default_rng(202709)
    ss = rng.integers(len(seeds), size=(draws, len(seeds)))
    tt = rng.integers(len(trajectories), size=(draws, len(trajectories)))
    sampled_a = aa[ss[:, :, None], tt[:, None, :]].mean((1, 2))
    sampled_b = bb[ss[:, :, None], tt[:, None, :]].mean((1, 2))
    if np.any(sampled_b <= 0):
        raise ValueError("bootstrap reference error contains zero-mean samples")
    ratios = sampled_a / sampled_b - 1
    low, high = np.quantile(ratios, [0.025, 0.975])
    return {
        "relative_change": float(aa.mean() / bb.mean() - 1),
        "low": float(low),
        "high": float(high),
        "seeds": len(seeds),
        "trajectories": len(trajectories),
        "method": "paired two-way cluster percentile bootstrap, 95%",
        "single_seed_limitation": len(seeds) == 1,
    }


def aggregate(rows, metric):
    return {
        arm: float(np.mean(list(cluster_means(rows, arm, metric).values())))
        for arm in sorted({r["arm"] for r in rows})
    }


def choose_validation_comparison(rows):
    mse = aggregate(rows, "normalized_mse")
    forecast = aggregate(rows, "forecast_velocity_relative_l2")
    eligible = [a for a in mse if mse[a] <= 1.05 * mse["Data"]]
    pde = [a for a in eligible if a.startswith("PDE_")]
    coherence = [a for a in eligible if a.split("_")[0] in ("A", "B", "C", "AB", "AC", "BC", "ABC")]
    if not pde or not coherence:
        return {"status": "no eligible comparison", "eligible": eligible}
    return {
        "status": "selected on validation only",
        "reference": min(pde, key=forecast.get),
        "candidate": min(coherence, key=forecast.get),
        "rule": "minimum validation forecast relative L2 among arms within 5% of Data normalized MSE",
        "mse_noninferiority_margin": 0.05,
        "forecast_noninferiority_margin": 0.10,
        "eligible": eligible,
    }


def freeze_selection(path, selection):
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("status") == "selected on validation only":
            if previous != selection:
                raise ValueError("validation comparison is frozen; use a separate study output")
            return
    path.write_text(json.dumps(selection, indent=2) + "\n")


def make_report(runs, output, split, selection_path=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, run_records, incomplete, arm_sets = [], [], [], []
    for run in map(Path, runs):
        resolved = json.loads((run / "resolved_config.json").read_text())
        source = run / f"metrics_{split}.json"
        loaded = json.loads(source.read_text())
        arm_sets.append({row["arm"] for row in loaded})
        cfg = resolved["config"]
        configured_arms = cfg.get("arms", ("Data", "PDE", "A", "B", "C", "AB", "AC", "BC", "ABC"))
        expected = {"Base"}
        for arm in configured_arms:
            expected.update(
                ["Data"] if arm == "Data" else [f"{arm}_w{w:g}" for w in cfg["auxiliary_weights"]]
            )
        missing = sorted(expected - {row["arm"] for row in loaded})
        if missing:
            incomplete.append({"run": str(run), "missing_arms": missing})
        rows.extend({**row, "seed": resolved["config"]["seed"]} for row in loaded)
        run_records.append(
            {
                "run": str(run.resolve()),
                "config_hash": resolved["config_hash"],
                "metrics_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        )
    common_arms = set.intersection(*arm_sets)
    rows = [row for row in rows if row["arm"] in common_arms]
    metrics = [
        "normalized_mse",
        "forecast_velocity_relative_l2",
        "divergence_rms",
        "pressure_poisson_rms",
        "vorticity_relative_l2",
        "energy_spectrum_relative_l1",
        "palinstrophy_relative_error",
        "S2_x_relative_l2",
        "S4_x_relative_l2",
        "S2_y_relative_l2",
        "S4_y_relative_l2",
        "projection_relative_l2",
    ]
    summaries = {metric: aggregate(rows, metric) for metric in metrics}
    arms = sorted(summaries["normalized_mse"], key=lambda a: (a not in ("Base", "Data"), a))
    selection = choose_validation_comparison(rows) if split == "validation" else None
    if selection_path is not None:
        if split != "test":
            raise ValueError("a frozen selection is used only for test reporting")
        selection = json.loads(Path(selection_path).read_text())
        if selection["status"] != "selected on validation only":
            raise ValueError("test reporting requires a completed validation selection")
        if not {selection["reference"], selection["candidate"]} <= common_arms:
            raise ValueError("the frozen comparison must be present in every run")
    if incomplete:
        selection = {"status": "incomplete matrix; selection deferred", "missing": incomplete}
    if selection is not None and split == "validation":
        selection["run_records"] = run_records
        freeze_selection(output / "selection.json", selection)
    with (output / f"summary_{split}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["arm"] + metrics)
        writer.writeheader()
        for arm in arms:
            writer.writerow({"arm": arm, **{m: summaries[m][arm] for m in metrics}})
    (output / f"provenance_{split}.json").write_text(json.dumps(run_records, indent=2) + "\n")
    colors = {
        arm: (
            "#334155"
            if arm == "Base"
            else "#ef8a17"
            if arm == "Data"
            else "#d73535"
            if arm.startswith("PDE")
            else "#2378ad"
        )
        for arm in arms
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    label_arms = {"Base", "Data"} | {a for a in arms if a.startswith("PDE")}
    if selection and "candidate" in selection:
        label_arms.add(selection["candidate"])
    offsets = {"Data": (-60, -30), "PDE_w0.1": (-50, -55), "PDE_w1": (10, 20)}
    for arm in arms:
        for ax, metric in zip(axes, ("forecast_velocity_relative_l2", "divergence_rms")):
            ax.scatter(
                summaries["normalized_mse"][arm], summaries[metric][arm], color=colors[arm], s=40
            )
            if arm in label_arms:
                ax.annotate(
                    arm,
                    (summaries["normalized_mse"][arm], summaries[metric][arm]),
                    xytext=offsets.get(arm, (8, 8)),
                    textcoords="offset points",
                    fontsize=8,
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#64748b"},
                )
    axes[0].set(
        xlabel="Normalized reconstruction MSE",
        ylabel="Short-forecast velocity relative L2",
        title=f"Fidelity and downstream dynamics ({split})",
    )
    axes[1].set(
        xlabel="Normalized reconstruction MSE",
        ylabel="Raw divergence RMS",
        title="Projection cannot conceal raw incompressibility errors",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(output / f"pareto_{split}.png", dpi=180)
    fig.savefig(output / f"pareto_{split}.pdf")
    plt.close(fig)
    chosen = ["Base", "Data"]
    if selection and selection["status"] == "selected on validation only":
        chosen += [selection["reference"], selection["candidate"]]
    else:
        chosen += [a for a in arms if a.startswith("PDE")][:1]
        chosen += [a for a in arms if a.startswith("ABC")][:1]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, metric in zip(axes.flat, metrics[:6]):
        ax.bar(
            range(len(chosen)),
            [summaries[metric][a] for a in chosen],
            color=[colors[a] for a in chosen],
        )
        ax.set_xticks(range(len(chosen)), chosen, rotation=20, ha="right")
        ax.set_title(metric.replace("_", " "), fontsize=10)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Matched physical diagnostics — {split}")
    fig.savefig(output / f"physical_metrics_{split}.png", dpi=180)
    fig.savefig(output / f"physical_metrics_{split}.pdf")
    plt.close(fig)
    lines = [
        f"# Canonical Kolmogorov experiment: {split} results",
        "",
        "Generated from measured run artifacts. The experiment tests a hypothesis; it does not assume PDE refinement is optimal.",
        "",
        (
            f"Training seeds: {sorted({r['seed'] for r in rows})}. Held-out trajectories: {len({r['trajectory'] for r in rows})}. "
            "Frames and generation draws are averaged within each seed/trajectory cell."
        ),
        "",
        f"![Fidelity and physics](pareto_{split}.png)",
        "",
        "| Arm | Normalized MSE | Forecast relative L2 | Divergence RMS | Vorticity relative L2 | Spectrum relative L1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if incomplete:
        lines.insert(
            2,
            "**Partial matrix:** configured arms are still missing. Candidate selection and any efficacy conclusion are deferred.\n",
        )
    if len(arm_sets) > 1:
        lines.insert(
            2,
            "Only arms present in every replication are compared below; the full pilot matrix is reported separately.\n",
        )
    for arm in arms:
        lines.append(
            "| "
            + arm
            + " | "
            + " | ".join(
                f"{summaries[m][arm]:.5g}"
                for m in (
                    "normalized_mse",
                    "forecast_velocity_relative_l2",
                    "divergence_rms",
                    "vorticity_relative_l2",
                    "energy_spectrum_relative_l1",
                )
            )
            + " |"
        )
    lines += ["", f"![Independent physical metrics](physical_metrics_{split}.png)", ""]
    if selection and selection["status"] == "selected on validation only":
        candidate, reference = selection["candidate"], selection["reference"]
        lines += [
            f"Validation selects **{candidate}** for comparison with **{reference}**, using minimum forecast error under a 5% MSE guardrail relative to data-only continuation.",
            "",
        ]
        intervals = {}
        for comparator in (reference, "Data"):
            for metric in (
                "normalized_mse",
                "forecast_velocity_relative_l2",
                "divergence_rms",
                "pressure_poisson_rms",
                "vorticity_relative_l2",
            ):
                interval = paired_ratio_interval(rows, candidate, comparator, metric)
                intervals[f"{candidate}/{comparator}/{metric}"] = interval
                lines.append(
                    f"- {metric}, {candidate} versus {comparator}: {100 * interval['relative_change']:+.2f}% "
                    f"(95% cluster interval [{100 * interval['low']:+.2f}%, {100 * interval['high']:+.2f}%])."
                )
        (output / f"intervals_{split}.json").write_text(json.dumps(intervals, indent=2) + "\n")
        lines += [
            "",
            "Divergence, pressure and vorticity intervals are exploratory secondary comparisons, without a multiple-testing correction.",
        ]
        if split == "validation":
            lines += [
                "",
                "These validation intervals are descriptive after model selection. They cannot establish equivalence. A single training seed leaves training variability unmeasured.",
            ]
        else:
            verdicts = {}
            for metric, margin in (
                ("normalized_mse", 0.05),
                ("forecast_velocity_relative_l2", 0.10),
            ):
                iv = intervals[f"{candidate}/{reference}/{metric}"]
                verdicts[metric] = {
                    "margin": margin,
                    "upper_bound_below_margin": iv["high"] < margin,
                    "interval_within_equivalence_margin": iv["low"] > -margin
                    and iv["high"] < margin,
                }
            improvement = intervals[f"{candidate}/Data/forecast_velocity_relative_l2"]["high"] < 0
            (output / "test_decisions.json").write_text(
                json.dumps(
                    {
                        "candidate": candidate,
                        "reference": reference,
                        "criteria": verdicts,
                        "forecast_improvement_over_data_supported": improvement,
                        "limitations": "small crossed seed/trajectory sample; does not imply equivalence of all physics diagnostics",
                    },
                    indent=2,
                )
                + "\n"
            )
            lines += [
                "",
                "Prespecified test criteria (relative error margins):",
                *[
                    f"- {metric.replace('_', ' ')}: margin {100 * result['margin']:.0f}%; "
                    f"noninferiority {'passes' if result['upper_bound_below_margin'] else 'not established'}; "
                    f"two-sided practical error equivalence {'passes' if result['interval_within_equivalence_margin'] else 'not established'}."
                    for metric, result in verdicts.items()
                ],
                "",
                f"A forecast improvement over data-only continuation is {'supported' if improvement else 'not established'} by the paired 95% interval.",
                "",
                "This is a small replicated pilot. Passing error margins does not establish equivalence of incompressibility, pressure compatibility, or all physical properties.",
            ]
    lines += [
        "",
        "## Interpretation and limits",
        "",
        (
            "All children receive identical reconstruction MSE plus native diffusion retention. "
            "PDE refinement additionally uses dense training-neighbor finite differences, while coherence uses paired current dense targets. "
            "Generation sees only sparse observations and coordinates. All children inherit the same base checkpoint."
        ),
        "",
        (
            "The forecast starts with an explicit solenoidal projection and dealiased spectral truncation. "
            "Its correction is reported as projection_relative_l2; raw divergence and pressure-Poisson defects are measured before projection. "
            "The DNS restart floor is measured against saved future fields. Forecast fidelity is a downstream state test, not proof that a model discovered the governing equation."
        ),
        "",
        (
            "A and B evaluate coarse descriptors and C uses a 16-square raster. Full-grid spectra overlap conceptually with B and are corroborating evidence. "
            "Vorticity placement, pressure compatibility, directional increment statistics, and forecast errors provide additional tests. "
            "This 64-square, Re=40, fixed-condition pilot does not establish high-Reynolds-number scaling, condition transfer, or general optimality."
        ),
        "",
        (
            "Checkpoint selection uses fixed-validation reconstruction MSE, including step zero. A selected step zero is a failed refinement/no-op, not a successful physics result. "
            "The pilot explores two auxiliary weights; replications freeze validation-selected choices. Fixed source gradient normalization is recalibrated per training seed. Step-matched comparisons have unequal wall-clock costs, especially for topology."
        ),
        "",
        (
            f"The full metric table is [CSV](summary_{split}.csv). Numerical and negative-control evidence is in [the audit](audit/audit.json). "
            "See [the scientific protocol](../kolmogorov-canonical-report.md) for sources, equations, and next experiments."
        ),
    ]
    (output / f"report_{split}.md").write_text("\n".join(lines) + "\n")
    with PdfPages(output / f"report_{split}.pdf") as pdf:
        cover = plt.figure(figsize=(11.7, 8.3))
        cover.text(0.06, 0.94, "Kolmogorov sparse reconstruction", fontsize=24, weight="bold")
        cover.text(
            0.06, 0.885, "PDE residuals versus data-driven coherence post-training", fontsize=15
        )
        cover.text(
            0.06,
            0.835,
            f"{split.title()} experiment | Re=40 | 64 × 64 | 32 colocated velocity sensors",
            fontsize=11,
        )
        status = (
            "Incomplete matrix — no selection yet"
            if incomplete
            else "Exploratory validation comparison"
            if split == "validation"
            else "Held-out test comparison"
        )
        cover.text(0.06, 0.79, status, fontsize=12, color="#a13b26")
        cover.text(
            0.06,
            0.735,
            "Shared U-Net diffusion source; identical data retention and updates across child arms.\n"
            "Physics evidence includes raw incompressibility, vortex placement, pressure compatibility,\n"
            "directional increments, and an independent numerical forecast.\n"
            "Improvement over a frozen baseline must be distinguished from data-only continuation.",
            fontsize=11,
            linespacing=1.6,
            va="top",
        )
        if split == "test" and selection and selection["status"] == "selected on validation only":
            passed = all(v["interval_within_equivalence_margin"] for v in verdicts.values())
            cover.text(
                0.06,
                0.60,
                f"Primary error margins: {'passed' if passed else 'not established'} in this small replicated pilot.",
                fontsize=12,
                weight="bold",
                color="#225b72",
            )
            cover.text(
                0.06,
                0.565,
                f"Extra forecast benefit over Data: {'supported' if improvement else 'not established'}. Other physical properties need separate judgment.",
                fontsize=10,
            )
        axis = cover.add_axes([0.06, 0.12, 0.89, 0.48])
        axis.axis("off")
        cols = (
            "normalized_mse",
            "forecast_velocity_relative_l2",
            "divergence_rms",
            "vorticity_relative_l2",
        )
        values = [[a] + [f"{summaries[m][a]:.4g}" for m in cols] for a in arms]
        table = axis.table(
            cellText=values,
            colLabels=[
                "Arm",
                "Norm. MSE",
                "Forecast rel. L2",
                "Divergence RMS",
                "Vorticity rel. L2",
            ],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.08)
        cover.text(
            0.06,
            0.055,
            "Full protocol, exact configurations, CSV metrics and uncertainty definitions accompany this PDF.\n"
            "Descriptor improvement alone does not establish physical validity or a causal benefit of coherence.",
            fontsize=9,
            color="#475569",
        )
        pdf.savefig(cover)
        plt.close(cover)
        # Keep interpretation and uncertainty inside the downloadable report,
        # rather than requiring readers to infer conclusions from figures.
        prose = []
        for line in lines:
            if not line or line.startswith(("|", "![", "# Canonical")):
                continue
            plain = line.replace("**", "").replace("`", "").replace("## ", "")
            prose.extend(textwrap.wrap(plain, width=108))
            prose.append("")
        for start in range(0, len(prose), 32):
            page = plt.figure(figsize=(11.7, 8.3))
            page.text(
                0.06, 0.94, "Evidence, interpretation and limitations", fontsize=19, weight="bold"
            )
            page.text(
                0.06,
                0.88,
                "\n".join(prose[start : start + 32]),
                fontsize=10,
                linespacing=1.35,
                va="top",
            )
            pdf.savefig(page)
            plt.close(page)
        for filename in (
            f"pareto_{split}.png",
            f"physical_metrics_{split}.png",
            f"reconstruction_{split}.png",
            f"spectra_increments_{split}.png",
            "audit/data_audit.png",
            "audit/negative_controls.png",
        ):
            path = output / filename
            if path.exists():
                picture = plt.imread(path)
                page = plt.figure(
                    figsize=(11.7, 8.3) if picture.shape[1] >= picture.shape[0] else (8.3, 11.7)
                )
                ax = page.add_axes([0.035, 0.035, 0.93, 0.93])
                ax.imshow(picture)
                ax.axis("off")
                pdf.savefig(page)
                plt.close(page)
    print(json.dumps(selection or {"status": "report generated"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    make_report(args.runs, args.output, args.split, args.selection)
