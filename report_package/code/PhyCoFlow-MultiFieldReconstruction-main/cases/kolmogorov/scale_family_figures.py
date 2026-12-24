"""Paper-style Stage-II development panels, using verified frozen selection evidence."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_canonical import aggregate, paired_ratio_interval
from canonical_benchmark import file_sha256, write_json
from scale_family_report import freeze_validation_selection
from scale_family_run import candidate_grid
from scale_mechanism_report import METRICS, TITLES
from scale_report import Manuscript, savefig


def render_family_report(rows, evidence, output):
    """Render supplied development evidence; production entrypoint verifies it first."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection = evidence["selection"]
    grid = candidate_grid(selection["b_definition"])
    metadata = {"arm", "seed", "trajectory", "frame", "draw", "selected_step", "native_grid"}
    all_metrics = sorted(set(rows[0]) - metadata)
    if any(set(row) - metadata != set(all_metrics) for row in rows):
        raise ValueError("all candidate rows must carry the same complete metric set")
    means = {m: aggregate(rows, m) for m in all_metrics}
    data = grid["Data"]["checkpoint"]
    chosen = {k: v for k, v in selection["groups"].items() if v is not None}
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), constrained_layout=True)
    for ax, regime in zip(axes, ("coherence", "assisted", "static")):
        groups = {}
        for key, entry in grid.items():
            if entry["regime"] == regime and key != "Data":
                group = entry["arm"] if regime == "coherence" else entry["balance_mode"]
                groups.setdefault(group, []).append((key, entry))
        for group, entries in groups.items():
            entries.sort(key=lambda x: x[1]["weight"])
            x = [e["weight"] for _, e in entries]
            y = [
                100
                * (
                    means["vorticity_relative_l2"][e["checkpoint"]]
                    / means["vorticity_relative_l2"][data]
                    - 1
                )
                for _, e in entries
            ]
            (line,) = ax.plot(x, y, "-", label=group.replace("balanced_", ""), lw=1)
            for (key, entry), value in zip(entries, y):
                eligible = key in selection["eligible_candidates"]
                ax.plot(
                    entry["weight"], value, "o" if eligible else "x", color=line.get_color(), ms=4
                )
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set(
            xscale="log",
            xlabel="Auxiliary weight",
            ylabel="Vorticity error change (%)",
            title=regime.replace("assisted", "DNS-assisted PDE").replace("static", "Static PDE"),
        )
        ax.legend(frameon=False, fontsize=6.5)
    search = savefig(fig, output, "family_search")

    shown = {"Base": "Base/best.pt", **{k: v["checkpoint"] for k, v in chosen.items()}}
    changes = np.array(
        [[100 * (means[m][p] / means[m][data] - 1) for m in METRICS] for p in shown.values()]
    )
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    im = ax.imshow(changes, vmin=-30, vmax=30, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(METRICS)), TITLES, rotation=35, ha="right")
    ax.set_yticks(range(len(shown)), shown)
    for i in range(len(shown)):
        for j in range(len(METRICS)):
            ax.text(
                j,
                i,
                f"{changes[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(changes[i, j]) > 20 else "black",
            )
    fig.colorbar(im, ax=ax, shrink=0.75, label="Error change versus matched Data (%)")
    heat = savefig(fig, output, "selected_tradeoffs")

    fig, ax = plt.subplots(figsize=(7.5, 4.7), constrained_layout=True)
    final_data = str(Path(data).with_name("last.pt"))
    for index, (label, choice) in enumerate(chosen.items()):
        paths = [choice["checkpoint"], str(Path(choice["checkpoint"]).with_name("last.pt"))]
        coordinates = [
            [
                100 * (means[m][p] / means[m][ref] - 1)
                for m in ("normalized_mse", "vorticity_relative_l2")
            ]
            for p, ref in zip(paths, (data, final_data))
        ]
        x, y = np.asarray(coordinates).T
        color = f"C{index % 10}"
        ax.plot(x, y, "-", color=color, lw=0.8)
        ax.plot(x[0], y[0], "o", color=color, label=label)
        ax.plot(x[1], y[1], "^", color=color)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.axvline(0, color="0.6", lw=0.7)
    ax.set(
        xlabel="MSE change versus matched Data (%)",
        ylabel="Vorticity error change (%)",
        title="Selected checkpoint (circle) and fixed final step (triangle)",
    )
    ax.legend(frameon=False, fontsize=7, ncols=2)
    final = savefig(fig, output, "selected_vs_final")

    intervals = {}
    interval_metrics = (
        "vorticity_relative_l2",
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.6), constrained_layout=True)
    for ax, metric, title in zip(
        axes, interval_metrics, ("Vorticity", "Enstrophy", "Dissipation abs. error")
    ):
        intervals[metric] = {}
        for index, (label, choice) in enumerate(chosen.items()):
            result = paired_ratio_interval(rows, choice["checkpoint"], data, metric)
            intervals[metric][label] = result
            mean, lo, hi = [100 * result[k] for k in ("relative_change", "low", "high")]
            ax.plot([lo, hi], [index, index], color="#117A8B", lw=1)
            ax.plot(mean, index, "o", color="#117A8B", ms=4)
        ax.set_yticks(range(len(chosen)), chosen)
        ax.invert_yaxis()
        ax.axvline(0, color="0.6", lw=0.7)
        ax.set(title=title, xlabel="Error change versus Data (%)")
    ci = savefig(fig, output, "validation_intervals")
    write_json(output / "validation_intervals.json", intervals)
    with (output / "all_candidate_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["checkpoint", *all_metrics, "selected_steps", "no_op_sources"])
        for path in sorted(means["normalized_mse"]):
            steps = {r["seed"]: r["selected_step"] for r in rows if r["arm"] == path}
            writer.writerow(
                [
                    path,
                    *[means[m][path] for m in all_metrics],
                    json.dumps(steps, sort_keys=True),
                    json.dumps([s for s, step in sorted(steps.items()) if step == 0]),
                ]
            )

    paper = Manuscript(output)
    paper.paragraph("Do data-driven coherence families add physical value?", "TitlePaper")
    paper.paragraph("Development validation — matched Kolmogorov family/PDE study")
    paper.paragraph(
        f"Complete 64-candidate matrix on {len(selection['seeds'])} source seed(s), "
        f"with {selection['cells_per_candidate']} paired predictions per candidate. "
        "This is not fresh confirmation. Vorticity participates in validation selection; "
        "its improvement here is not a held-out superiority test."
    )
    paper.heading("1. Information, training and search contracts")
    paper.paragraph(
        f"B definition: {selection['b_definition']}. A and C retain their existing "
        "definitions. Coherence uses paired dense training references without PDE labels. "
        "DNS-assisted PDE additionally uses instantaneous temporal labels; static PDE uses "
        "divergence and pressure compatibility without those labels. Static residual "
        "diagnostics are in-objective for that comparator, not independent physical validation."
    )
    paper.paragraph(
        "All strategies start from the same source within a seed. Enabled calibrated "
        "families are averaged, then multiplied by lambda. The search allocates 21 choices "
        "to coherence and 21 to each separately reported PDE regime, plus Data continuation. "
        "Checkpoint selection uses validation MSE including step zero; family selection "
        "uses lowest validation vorticity within 5% of Data MSE. Earlier mechanism design "
        "and PDE-label generation remain additional costs. These children use the direct "
        "joint objective, not a new Flow-OPD specialist-distillation trial."
    )
    paper.figure(
        search,
        "Figure 1. Every declared weight and PDE balance. Circles meet the MSE "
        "guardrail; crosses do not. Lines join tried settings, not an interpolated search.",
    )
    paper.heading("2. Selected settings and protected physical trade-offs")
    paper.table(
        ["Family", "Candidate", "MSE", "Vorticity", "No-op sources"],
        [
            [
                k,
                v["candidate"],
                f"{v['normalized_mse']:.6f}",
                f"{v['vorticity_relative_l2']:.5f}",
                ", ".join(map(str, v["no_op_seeds"])) or "none",
            ]
            for k, v in chosen.items()
        ],
    )
    for name, value in selection["groups"].items():
        if value is None:
            paper.paragraph(f"{name}: no eligible candidate; this family is not silently omitted.")
    paper.figure(
        heat,
        "Figure 2. Error changes versus selected Data continuation. Negative is better. "
        "Colors saturate at +/-30%, but printed values do not. Full-grid and common-support "
        "vorticity answer different questions. All candidate summaries accompany the report.",
    )
    paper.heading("3. Checkpoint retention and selection uncertainty")
    paper.figure(
        final,
        "Figure 3. Fixed final checkpoints are retained even when validation prefers "
        "an earlier step or the source. Selected and final errors each use their matched "
        "selected/final Data denominator. A retained source is a no-op, not successful refinement.",
    )
    paper.figure(
        ci,
        "Figure 4. Descriptive 95% paired crossed seed/trajectory bootstrap intervals, "
        "with frames and draws averaged within each seed/trajectory cell. Shared source and "
        "trajectory resamples preserve pairing. These intervals do not correct development "
        "selection or multiplicity; with one source they omit training-seed uncertainty.",
    )
    paper.heading("4. Claim boundary and remaining confirmation")
    paper.paragraph(
        "This report does not establish PDE non-inferiority, combination superiority, "
        "or transfer to another system. Fresh trajectories, additional independently trained "
        "sources, sensor-preserving smoothing controls, independent structure metrics, "
        "and sensor/noise/Reynolds/ensemble sensitivity remain required. Report enstrophy "
        "and dissipation deterioration wherever present. Correlated constraint reductions "
        "are not multiple independent confirmations. Brusselator and KS remain conditional "
        "on the Kolmogorov usefulness and PDE-comparability gates."
    )
    paper.finish()
    write_json(
        output / "render_sources.json",
        {
            name: {
                "sha256": file_sha256(Path(__file__).with_name(name)),
                "source": Path(__file__).with_name(name).read_text(),
            }
            for name in (
                "scale_family_figures.py",
                "scale_family_report.py",
                "scale_report.py",
                "analyze_canonical.py",
            )
        },
    )


def build_family_report(runs, output, b_definition):
    evidence = freeze_validation_selection(runs, output, b_definition)
    rows = json.loads((Path(output) / "validation_rows.json").read_text())
    render_family_report(rows, evidence, output)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--b-definition", required=True)
    build_family_report(**vars(parser.parse_args()))
