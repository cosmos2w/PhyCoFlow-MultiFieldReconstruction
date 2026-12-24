"""Numerical-validation supplement, retaining failed regimes and every audited row."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from canonical_benchmark import file_sha256, write_json
from reportlab.platypus import PageBreak
from scale_report import Manuscript, savefig

METRICS = ("velocity_relative_l2", "vorticity_relative_l2")
COMPARISONS = ("time_step", "spatial_grid")


def make_report(audits, output, *, labels=None):
    paths, output = list(map(Path, audits)), Path(output)
    records = [json.loads(path.read_text()) for path in paths]
    if not records:
        raise ValueError("numerical audit evidence required")
    regimes = [record["files"][0]["metadata"]["Re"] for record in records]
    if labels is not None and (
        len(labels) != len(records)
        or any(not isinstance(label, str) or not label.strip() for label in labels)
    ):
        raise ValueError("one nonempty version label per audit required")
    audit_labels = [
        f"Re={re:g}" + (f" / {labels[i]}" if labels is not None else "")
        for i, re in enumerate(regimes)
    ]
    if len(set(audit_labels)) != len(audit_labels):
        raise ValueError("unique regime/version labels required")
    table, summaries = [], {}
    for reynolds, audit_label, record in zip(regimes, audit_labels, records):
        rows = record["rows"]
        if not record["stored_arrays_finite"] or record["reconstruction_evaluated"]:
            raise ValueError("this supplement requires finite DNS-only audit evidence")
        trajectories = sorted({r["trajectory"] for r in rows})
        frames = sorted({r["frame"] for r in rows})
        cells = {(r["comparison"], r["trajectory"], r["frame"]) for r in rows}
        if (
            not rows
            or cells != set(product(COMPARISONS, trajectories, frames))
            or len(cells) != len(rows)
        ):
            raise ValueError("complete unique paired refinement rows required")
        if any(r["reynolds"] != reynolds for r in rows):
            raise ValueError("refinement row regime label differs")
        passed, summary = True, {}
        for comparison in COMPARISONS:
            block = [r for r in rows if r["comparison"] == comparison]
            summary[comparison] = {}
            for metric in METRICS:
                values = np.array([r[metric] for r in block])
                if not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError("finite nonnegative numerical discrepancies required")
                mean, maximum = float(values.mean()), float(values.max())
                summary[comparison][metric] = {"mean": mean, "maximum": maximum}
                passed &= (
                    mean <= record["thresholds"]["mean_relative_l2"]
                    and maximum <= record["thresholds"]["maximum_relative_l2"]
                )
                table.append(
                    [
                        f"{audit_label} / {comparison.replace('_', ' ')}",
                        metric.split("_")[0],
                        f"{100 * mean:.6g}",
                        f"{100 * maximum:.6g}",
                    ]
                )
        if bool(passed) != record["passed_numerical_screen"]:
            raise ValueError("reported numerical-screen outcome disagrees with rows")
        summaries[audit_label] = summary
    thresholds = records[0]["thresholds"]
    if any(r["thresholds"] != thresholds for r in records):
        raise ValueError("this comparison requires identical numerical thresholds")
    provenance = {
        "audits": [
            {"path": str(p.resolve()), "sha256": file_sha256(p), "label": label}
            for p, label in zip(paths, audit_labels)
        ],
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("regime_audit_report.py", "scale_report.py")
        },
        "summaries": summaries,
        "reconstruction_evaluated": False,
    }
    manifest = output / "provenance.json"
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        raise ValueError("report evidence changed; preserve the prior supplement")
    write_json(manifest, provenance)
    rows = [
        {**row, "audit_label": label}
        for record, label in zip(records, audit_labels)
        for row in record["rows"]
    ]
    keys = list(rows[0])
    if any(set(row) != set(keys) for row in rows):
        raise ValueError("all audit rows must carry the same complete metric set")
    with (output / "all_refinement_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), constrained_layout=True)
    for column, comparison in enumerate(COMPARISONS):
        for row_index, metric in enumerate(METRICS):
            ax = axes[row_index, column]
            for i, (audit_label, record) in enumerate(zip(audit_labels, records)):
                block = [r for r in record["rows"] if r["comparison"] == comparison]
                times = sorted({r["time"] for r in block})
                values = np.array([[r[metric] for r in block if r["time"] == t] for t in times])
                ax.semilogy(
                    times,
                    np.maximum(100 * values.mean(1), 1e-12),
                    color=f"C{i}",
                    label=audit_label,
                )
                ax.fill_between(
                    times,
                    np.maximum(100 * values.min(1), 1e-12),
                    np.maximum(100 * values.max(1), 1e-12),
                    color=f"C{i}",
                    alpha=0.16,
                )
            ax.axhline(100 * thresholds["mean_relative_l2"], color="0.45", ls="--", lw=0.7)
            ax.axhline(100 * thresholds["maximum_relative_l2"], color="0.15", ls=":", lw=0.7)
            ax.set(
                xlabel="DNS time",
                ylabel=f"{metric.split('_')[0].capitalize()} discrepancy (%)",
                title=comparison.replace("_", " ").capitalize(),
            )
            ax.legend(frameon=False, fontsize=7)
    time_figure = savefig(fig, output, "refinement_time")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for ax, comparison in zip(axes, COMPARISONS):
        for i, (audit_label, record) in enumerate(zip(audit_labels, records)):
            block = [r for r in record["rows"] if r["comparison"] == comparison]
            ids = sorted({r["trajectory"] for r in block})
            maximum = [
                max(r["vorticity_relative_l2"] for r in block if r["trajectory"] == t) for t in ids
            ]
            ax.semilogy(
                np.array(ids) + i * 0.12,
                np.maximum(100 * np.array(maximum), 1e-12),
                "o",
                ms=4,
                label=audit_label,
            )
        ax.axhline(100 * thresholds["maximum_relative_l2"], color="0.2", ls=":", lw=0.8)
        ax.set(
            xlabel="Paired trajectory index",
            ylabel="Maximum vorticity discrepancy (%)",
            title=comparison.replace("_", " ").capitalize(),
        )
        ax.legend(frameon=False, fontsize=7)
    trajectory_figure = savefig(fig, output, "refinement_trajectories")

    paper = Manuscript(output)
    paper.paragraph("Shifted-regime numerical validation", "TitlePaper")
    paper.paragraph("PhyCoFlow Kolmogorov supplement: solver evidence, not reconstruction results.")
    status = "; ".join(
        f"{label}: {'PASS' if r['passed_numerical_screen'] else 'FAIL'}"
        for label, r in zip(audit_labels, records)
    )
    paper.paragraph(status + ". Every regime is retained, including failed screens.")
    paper.paragraph(
        "Compare paired primary and half-step trajectories, then half-step trajectories with "
        "Fourier-restricted doubled-grid fields. All audited saved frames contribute. The "
        "mean relative-L2 tolerance is 1% and the per-frame maximum tolerance is 5%, for "
        "both velocity and vorticity in both comparisons. These are numerical screening "
        "criteria, not proof of exact DNS or independent physical discoveries."
    )
    paper.table(["Regime / comparison", "Field", "Mean (%)", "Maximum (%)"], table)
    paper.figure(
        time_figure,
        "Figure S1. Mean discrepancy across paired trajectories at each saved time; bands "
        "span the minimum and maximum, not confidence intervals. The dashed 1% line is a "
        "reference for the pooled-mean criterion, not a per-time pass rule; the dotted line "
        "is the 5% per-frame maximum limit. Zero values, if present, are floored only for "
        "log plotting; the CSV preserves exact values.",
    )
    paper.story.append(PageBreak())
    paper.heading("Trajectory dependence and claim boundary")
    paper.figure(
        trajectory_figure,
        "Figure S2. Each point is one trajectory's worst saved-frame vorticity discrepancy. "
        "Exact initial seeds and audit-version labels are retained in the CSV. Repeated "
        "seeds across refinements are numerical replicas, not independent trajectories. "
        "No outlier trajectory is discarded.",
    )
    paper.paragraph(
        "A finite dataset is not necessarily an adequately converged reference. Failed "
        "regimes remain withheld from reconstruction evaluation under the declared protocol. "
        "Time-dependent discrepancy growth does not by itself isolate its cause. "
        "Smaller integral errors do not establish pointwise convergence "
        "or, by themselves, convergence of ensemble statistics."
    )
    paper.paragraph(
        "Different refinement versions are labeled separately; a smaller discrepancy is "
        "not a passing result unless every declared numerical criterion passes. "
        "A 512-grid DNS refinement is not evidence of "
        "a 512-grid sparse-reconstruction model. No PDE-comparability or post-training "
        "improvement conclusion follows from either figure."
    )
    paper.heading("Reproducibility")
    paper.paragraph(
        "The supplement is generated from the labeled immutable numerical-audit JSON files. "
        "provenance.json records their full SHA256 hashes and reporting-source hashes; "
        "all_refinement_rows.csv exports every audited metric, seed, trajectory and frame. "
        "The source audits retain DNS-file hashes, generator/solver identities and the "
        "numerical criteria. Original datasets, audits and earlier manuscripts are preserved."
    )
    paper.finish()
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", help="Version labels, one per audit")
    make_report(**vars(parser.parse_args()))
