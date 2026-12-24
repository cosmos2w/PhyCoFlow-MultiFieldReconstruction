"""Evidence-driven manuscript and publication-style static reconstruction figures."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_canonical import aggregate, paired_ratio_interval
from canonical_benchmark import write_json
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def read(path):
    return json.loads(Path(path).read_text())


def label(arm):
    return (
        arm.replace("/best.pt", "")
        .replace("post_v1/", "")
        .replace("post_fourier_v1/", "")
        .replace("_w", " λ=")
        .replace("_omega", "ω")
        .replace("_fourier", "_F*")
    )


def savefig(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return output / f"{name}.png"


def audit_figure(audit, output):
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.4), constrained_layout=True)
    rows = audit["resolution_rows"]
    for comparison, color in (("time_step", "#117A8B"), ("spatial_grid", "#CA6702")):
        values = [r for r in rows if r["comparison"] == comparison]
        times = sorted({r["time"] for r in values})
        means = [
            np.mean([r["vorticity_relative_l2"] for r in values if r["time"] == t]) for t in times
        ]
        ax[0, 0].semilogy(times, means, "o-", color=color, label=comparison.replace("_", " "))
    ax[0, 0].set(
        xlabel="DNS time",
        ylabel="Vorticity relative error",
        title="(a) Matched numerical refinement",
    )
    ax[0, 0].legend(frameon=False, fontsize=8)
    rows = audit["training_statistics"]
    times = sorted({r["time"] for r in rows})
    for key, title, axes in (
        ("kinetic_energy", "(b) Finite-time energy ensemble", ax[0, 1]),
        ("enstrophy", "(c) Finite-time enstrophy ensemble", ax[1, 0]),
    ):
        values = np.array([[r[key] for r in rows if r["time"] == t] for t in times])
        axes.plot(times, values.mean(1), color="#117A8B")
        axes.fill_between(
            times, *np.quantile(values, [0.1, 0.9], axis=1), color="#117A8B", alpha=0.18
        )
        axes.set(xlabel="DNS time", ylabel=key.replace("_", " "), title=title)
    spectra = np.array(audit["training_spectra"])
    k = np.arange(spectra.shape[1])
    ax[1, 1].loglog(k[1:], spectra.mean(0)[1:], color="#117A8B")
    ax[1, 1].axvline(16, color="0.4", ls="--", lw=0.8, label="coherence axis cutoff")
    ax[1, 1].set(
        xlabel="Shell wavenumber k",
        ylabel="Shell-summed kinetic energy",
        ylim=(1e-16, 1),
        title="(d) Resolved training spectrum",
    )
    ax[1, 1].legend(frameon=False, fontsize=8)
    return savefig(fig, output, "dns_resolution")


def learning_figure(directory, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    found = False
    for run_name, name, color in (
        ("scale256_seed142", "128 trajectories", "#117A8B"),
        ("scale256_small28_seed142", "28 trajectories", "#CA6702"),
    ):
        for phase, ax in zip(("Native", "Base"), axes):
            path = directory / run_name / phase / "history.json"
            if path.exists():
                rows = read(path)
                ax.plot(
                    [r["step"] for r in rows],
                    [r["best_validation_mse"] for r in rows],
                    "o-",
                    ms=3,
                    color=color,
                    label=name,
                )
                found = True
    for phase, ax in zip(("Native diffusion training", "Reconstruction alignment"), axes):
        ax.set(title=phase, xlabel="Updates", ylabel="Best validation MSE")
        ax.legend(frameon=False, fontsize=8)
    return savefig(fig, output, "baseline_learning") if found else None


def load_rows(run, split, *, frames=3, draws=2):
    rows = []
    for path in (run / "static_evaluation").glob(f"*_{split}_s8_f{frames}_d{draws}.json"):
        rows.extend(read(path)["rows"])
    return rows


def validation_figures(rows, output):
    rows = [r for r in rows if r["arm"].startswith(("post_v1/", "post_fourier_v1/"))]
    if not rows:
        return []
    mse, vort = aggregate(rows, "normalized_mse"), aggregate(rows, "vorticity_relative_l2")
    fig, ax = plt.subplots(figsize=(8.5, 4.7), constrained_layout=True)
    eligible = [
        a
        for a in mse
        if a.startswith(("post_v1/", "post_fourier_v1/"))
        and a.split("/")[1][0] in "ABC"
        and mse[a] <= 1.05 * mse["post_v1/Data/best.pt"]
    ]
    highlighted = {min(eligible, key=vort.get)} if eligible else set()
    shown = set()
    for arm in sorted(mse):
        color = "#CA6702" if "PDE" in arm else "#333333" if "/Data/" in arm else "#117A8B"
        group = "PDE" if "PDE" in arm else "Data" if "/Data/" in arm else "Coherence"
        ax.scatter(
            mse[arm],
            vort[arm],
            color=color,
            s=40,
            alpha=0.8,
            marker="^" if "_w1/" in arm else "o",
            label=group if group not in shown else None,
        )
        shown.add(group)
        if arm in highlighted or group != "Coherence":
            offset = (6, 8) if "_w1/" not in arm else (6, -13)
            if arm in highlighted:
                offset = (8, -12)
            ax.annotate(
                label(arm),
                (mse[arm], vort[arm]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8,
            )
    guardrail = 1.05 * mse["post_v1/Data/best.pt"]
    if max(mse.values()) <= guardrail:
        ax.text(
            0.97,
            0.96,
            f"MSE guardrail: {guardrail:.4f}\nAll evaluated arms pass",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="0.4",
        )
    else:
        ax.axvline(guardrail, ls="--", color="0.5", lw=0.8, label="Data MSE +5% guardrail")
    ax.margins(x=0.12, y=0.1)
    ax.set(
        xlabel="Validation normalized MSE",
        ylabel="Validation vorticity relative L2",
        title="Original protocol and adaptive extension (lower-left is better)",
    )
    ax.legend(frameon=False, fontsize=8)
    first = savefig(fig, output, "validation_pareto")
    metrics = (
        "normalized_mse",
        "vorticity_relative_l2",
        "divergence_rms",
        "pressure_poisson_rms",
        "energy_spectrum_relative_l1",
        "enstrophy_relative_error",
        "palinstrophy_relative_error",
        "S2_x_relative_l2",
        "S4_y_relative_l2",
    )
    arms = sorted(mse)
    values = []
    for metric in metrics:
        scores = aggregate(rows, metric)
        values.append(
            [100 * (scores[a] / max(scores["post_v1/Data/best.pt"], 1e-12) - 1) for a in arms]
        )
    array = np.array(values).T
    fig, ax = plt.subplots(figsize=(10, max(4, len(arms) * 0.26)), constrained_layout=True)
    mesh = ax.imshow(array, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    ax.set_yticks(
        range(len(arms)),
        [
            label(a) + (" †" if {r["selected_step"] for r in rows if r["arm"] == a} == {0} else "")
            for a in arms
        ],
        fontsize=11,
    )
    ax.set_xticks(
        range(len(metrics)),
        [
            "MSE",
            "Vorticity",
            "Divergence",
            "Pressure defect",
            "Spectrum",
            "Enstrophy",
            "Palinstrophy",
            "S2 x",
            "S4 y",
        ],
        rotation=35,
        ha="right",
        fontsize=10,
    )
    for i in range(len(arms)):
        for j in range(len(metrics)):
            ax.text(
                j,
                i,
                f"{array[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if abs(array[i, j]) > 20 else "black",
            )
    fig.colorbar(mesh, ax=ax, label="Change in error vs Data (%) — negative is better", shrink=0.65)
    ax.set_title("Validation physics ablations; color saturation at ±30%")
    return [first, savefig(fig, output, "validation_ablation")]


def reconstruction_figures(run, selection, output):
    if not selection:
        return []
    names = list(
        dict.fromkeys(
            ["Base/best.pt", selection["data"], selection["reference"], selection["candidate"]]
        )
    )
    records = []
    for name in names:
        stem = name.replace("/", "_") + "_test"
        path = run / "characterization" / (stem + ".npz")
        if not path.exists():
            return []
        records.append((name, np.load(path), read(path.with_suffix(".json"))))
    truth = records[0][1]
    fig, axes = plt.subplots(4, len(records) + 1, figsize=(10, 7.7), constrained_layout=True)
    for row, field in enumerate(("u", "v", "p", "ω")):
        ref = truth["target"][row] if row < 3 else truth["omega_target"]
        bound = np.max(np.abs(ref))
        all_fields = [ref] + [
            (record["prediction"][row] if row < 3 else record["omega_prediction"])
            for _, record, _ in records
        ]
        for col, values in enumerate(all_fields):
            mesh = axes[row, col].imshow(
                values,
                origin="lower",
                cmap="RdBu_r",
                vmin=-bound,
                vmax=bound,
                extent=(0, 2 * np.pi, 0, 2 * np.pi),
            )
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(
                    "Reference" if col == 0 else label(records[col - 1][0]), fontsize=8
                )
                if col == 0:
                    xy = truth["sensor_coords"] * 2 * np.pi
                    axes[row, col].scatter(
                        xy[:, 0], xy[:, 1], s=4, c="black", marker="x", linewidths=0.4
                    )
            if col == 0:
                axes[row, col].set_ylabel(field)
        fig.colorbar(mesh, ax=list(axes[row]), shrink=0.65, pad=0.01)
    gallery = savefig(fig, output, "reconstruction_test")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3), constrained_layout=True)
    colors_cycle = ["#666666", "#333333", "#CA6702", "#117A8B"]
    keys = ("energy_spectrum", "S2_x", "S2_y", "S4_y")
    for key, ax in zip(keys, axes.flatten()):
        targets = np.array([r["target"][key] for r in records[0][2]["rows"]]).mean(0)
        x = (
            np.arange(len(targets))
            if key == "energy_spectrum"
            else np.array([1, 2, 4, 8, 16, 32])[: len(targets)] * 2 * np.pi / 256
        )
        mask = x > 0
        ax.loglog(x[mask], targets[mask], "k--", lw=1.8, label="Reference")
        for (name, _, record), color in zip(records, colors_cycle):
            values = np.array([r["prediction"][key] for r in record["rows"]]).mean(0)
            ax.loglog(x[mask], values[mask], color=color, lw=1.1, label=label(name))
        ax.set(
            title=key.replace("_", " "),
            xlabel="Wavenumber" if key == "energy_spectrum" else "Physical separation",
            ylabel="Ensemble mean",
        )
        if key == "energy_spectrum":
            ax.set_ylim(1e-12, 1)
        ax.legend(frameon=False, fontsize=7)
    curves = savefig(fig, output, "spectra_structure_test")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for key in ("A", "B", "C", "A_omega", "B_fourier_power", "B_fourier_phase"):
        values = [
            np.mean([r[key] for r in record["coherence_batches"]]) for _, _, record in records
        ]
        axes[0].plot(
            range(len(records)),
            np.array(values) / max(values[0], 1e-12),
            "o-",
            label=key.replace("_omega", "ω").replace("B_fourier_", "B_F* "),
        )
    axes[0].set_xticks(
        range(len(records)),
        [label(name) for name, _, _ in records],
        rotation=25,
        ha="right",
        fontsize=7,
    )
    axes[0].set(
        ylabel="Descriptor loss / frozen Base loss", title="Descriptors (not physical fidelity)"
    )
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    for (name, example, _), color in zip(records, colors_cycle):
        error = np.abs(example["omega_prediction"] - example["omega_target"])
        quantiles = np.linspace(0, 1, 101)
        axes[1].plot(quantiles, np.quantile(error, quantiles), color=color, label=label(name))
    axes[1].set(
        xlabel="Pixel quantile (descriptive only)",
        ylabel="Absolute vorticity error",
        title="Predesignated example: error distribution",
    )
    axes[1].legend(frameon=False, fontsize=7)
    descriptors = savefig(fig, output, "descriptors_test")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    rows = load_rows(run, "test")
    full = aggregate([r for r in rows if "vorticity_relative_l2" in r], "vorticity_relative_l2")
    coarse = aggregate(rows, "common64_vorticity_relative_l2")
    indices = np.arange(len(records))
    axes[0].bar(
        indices - 0.18,
        [full[name] for name, _, _ in records],
        0.36,
        color="#117A8B",
        label="Full 256×256",
    )
    axes[0].bar(
        indices + 0.18,
        [coarse[name] for name, _, _ in records],
        0.36,
        color="#CA6702",
        label="Common 64 support",
    )
    axes[0].set_xticks(
        indices, [label(name) for name, _, _ in records], rotation=25, ha="right", fontsize=7
    )
    axes[0].set(ylabel="Vorticity relative L2", title="Scale-resolved state error")
    axes[0].legend(frameon=False, fontsize=7)
    for (name, _, record), color in zip(records, colors_cycle):
        spectrum = np.array(
            [r["prediction"]["vorticity_error_spectrum"] for r in record["rows"]]
        ).mean(0)
        k = np.arange(len(spectrum))
        axes[1].loglog(k[1:], spectrum[1:], color=color, label=label(name))
    axes[1].axvline(32, color="0.5", ls="--", lw=0.8)
    axes[1].set(
        xlabel="Shell wavenumber k",
        ylabel="Half squared vorticity-error power",
        title="Where the remaining error lives",
        ylim=(1e-7, 1),
    )
    axes[1].legend(frameon=False, fontsize=7)
    return [gallery, curves, descriptors, savefig(fig, output, "scale_resolved_error_test")]


def interval_figure(intervals, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for metric, ax, margin in zip(("normalized_mse", "vorticity_relative_l2"), axes, (5, 10)):
        entries = [(key, value) for key, value in intervals.items() if key.endswith("|" + metric)]
        for i, (key, value) in enumerate(entries):
            _candidate, reference, _ = key.split("|")
            center = 100 * value["relative_change"]
            left, right = 100 * value["low"], 100 * value["high"]
            color = "#CA6702" if "PDE" in reference else "#117A8B"
            ax.plot([left, right], [i, i], color=color, lw=2)
            ax.scatter([center], [i], color=color, s=30)
        ax.set_yticks(
            range(len(entries)),
            [label(k.split("|")[0]) + " vs " + label(k.split("|")[1]) for k, _ in entries],
            fontsize=7,
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(margin, color="0.5", lw=0.8, ls="--")
        ax.set(
            title="MSE" if metric == "normalized_mse" else "Vorticity relative error",
            xlabel="Relative error change (%)",
        )
        ax.invert_yaxis()
    return savefig(fig, output, "paired_test_intervals")


class Manuscript:
    def __init__(self, output):
        self.output, self.markdown, self.story = output, [], []
        fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
        for name, filename in (("Paper", "DejaVuSerif.ttf"), ("PaperBold", "DejaVuSerif-Bold.ttf")):
            pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
        self.styles = getSampleStyleSheet()
        self.styles.add(
            ParagraphStyle("BodyPaper", fontName="Paper", fontSize=9.5, leading=13.2, spaceAfter=7)
        )
        self.styles.add(
            ParagraphStyle(
                "HeadingPaper",
                fontName="PaperBold",
                fontSize=13,
                leading=17,
                spaceBefore=14,
                spaceAfter=7,
            )
        )
        self.styles.add(
            ParagraphStyle(
                "TitlePaper",
                fontName="PaperBold",
                fontSize=20,
                leading=25,
                alignment=TA_CENTER,
                spaceAfter=14,
            )
        )
        self.styles.add(
            ParagraphStyle(
                "CaptionPaper",
                fontName="Paper",
                fontSize=8,
                leading=11,
                spaceBefore=4,
                spaceAfter=10,
            )
        )

    def paragraph(self, text, style="BodyPaper"):
        self.markdown.append(text + "\n")
        escaped = html.escape(text)
        escaped = re.sub(
            r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" color="#117A8B">\1</a>', escaped
        )
        self.story.append(Paragraph(escaped, self.styles[style]))

    def heading(self, title):
        self.markdown.append("## " + title + "\n")
        self.story.append(Paragraph(html.escape(title), self.styles["HeadingPaper"]))

    def figure(self, path, caption):
        if path is None:
            return
        from PIL import Image as PillowImage

        w, h = PillowImage.open(path).size
        width = min(6.85 * inch, 7.9 * inch * w / h)
        self.markdown.append(f"![{caption}]({path.name})\n")
        self.story.append(
            KeepTogether(
                [
                    Image(str(path), width=width, height=width * h / w),
                    Paragraph(html.escape(caption), self.styles["CaptionPaper"]),
                ]
            )
        )

    def table(self, headers, rows):
        self.markdown.extend(
            ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        )
        self.markdown.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        self.markdown.append("")
        data = [
            [
                Paragraph(
                    html.escape(str(cell)),
                    ParagraphStyle("Cell", fontName="Paper", fontSize=7, leading=9),
                )
                for cell in row
            ]
            for row in [headers] + rows
        ]
        widths = [1.5 * inch] + [(6.8 * inch - 1.5 * inch) / (len(headers) - 1)] * (
            len(headers) - 1
        )
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7f1f2")),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#117A8B")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.grey),
                ]
            )
        )
        self.story.extend([table, Spacer(1, 10)])

    def finish(self):
        (self.output / "manuscript.md").write_text("\n".join(self.markdown))

        def footer(canvas, doc):
            canvas.setFont("Paper", 7)
            canvas.setFillColor(colors.HexColor("#666666"))
            canvas.drawString(
                0.7 * inch,
                0.4 * inch,
                "PhyCoFlow | High-resolution sparse reconstruction | Research report",
            )
            canvas.drawRightString(7.55 * inch, 0.4 * inch, str(doc.page))

        SimpleDocTemplate(
            str(self.output / "manuscript.pdf"),
            pagesize=(8.27 * inch, 11.69 * inch),
            rightMargin=0.7 * inch,
            leftMargin=0.7 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.7 * inch,
            title="Coherence post-training for high-resolution sparse Kolmogorov reconstruction",
            author="PhyCoFlow research workspace",
        ).build(self.story, onFirstPage=footer, onLaterPages=footer)


def build(directory, output):
    directory, output = Path(directory), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "normal",
        }
    )
    main = directory / "scale256_seed142"
    audit = read(directory / "dns_audit.json")
    val = load_rows(main, "validation")
    test = []
    for run in sorted(directory.glob("scale256_seed*")):
        if (run / "post_v1/followup_complete.json").exists():
            test.extend(load_rows(run, "test"))
    selection_path = main / "post_v1/selection.json"
    selection = read(selection_path) if selection_path.exists() else None
    primary_scores = (
        {
            metric: aggregate([r for r in test if metric in r], metric)
            for metric in ("normalized_mse", "vorticity_relative_l2")
        }
        if test
        else {}
    )
    completed = len(list((main / "post_v1").glob("*/complete.json")))
    extra_completed = len(list((main / "post_fourier_v1").glob("*/complete.json")))
    doc = Manuscript(output)
    doc.paragraph(
        "Coherence post-training for high-resolution sparse Kolmogorov reconstruction", "TitlePaper"
    )
    doc.paragraph(
        "A controlled static-state study of distribution, cross-spectrum and topology objectives",
        "CaptionPaper",
    )
    doc.paragraph(
        f"Evidence status: {completed}/27 predeclared arms and {extra_completed}/4 exploratory Fourier arms completed; validation selection {'frozen' if selection else 'pending'}; "
        f"test results available for {len({r['seed'] for r in test})} training seeds. "
        + (
            "Completed reconstruction-only benchmark. "
            if completed == 27 and extra_completed == 4 and len({r["seed"] for r in test}) == 3
            else "Pending experiments are not treated as completed evidence. "
        )
        + "The earlier pilot is preserved separately.",
        "CaptionPaper",
    )
    doc.heading("Abstract")
    doc.paragraph(
        "We investigate whether coherence-based post-training can improve the physical fidelity of sparse flow reconstruction and compete with an explicitly assisted Navier–Stokes-residual objective. "
        "The benchmark expands from a 64×64 pilot to 192 independent initial-condition trajectories at 256×256, with 128/32/32 training/validation/test splits and 32 colocated velocity sensors. "
        "A periodically padded conditional diffusion model is trained and aligned before freezing; data-only continuation separates ordinary additional fitting from the contribution of each coherence family. "
        "Seven family combinations, component ablations and a vorticity-distribution extension are compared under matched stochastic schedules. "
        "Numerical refinement supports using 256×256 at the present Reynolds number. An exactly translated-field control demonstrates that correct histograms and spectra alone do not imply correct vortex placement. "
        "MSE, vorticity fidelity, incompressibility, pressure compatibility and turbulence statistics provide distinct evidence, without forecasting."
    )
    if selection and test:
        chosen, pde, data_arm = (selection[k] for k in ("candidate", "reference", "data"))
        mse, vort = (primary_scores[m] for m in ("normalized_mse", "vorticity_relative_l2"))
        baseline_rows = [
            r for r in test if r["seed"] == 142 and r["arm"] in ("Base/best.pt", "Legacy64")
        ]
        if {r["arm"] for r in baseline_rows} == {"Base/best.pt", "Legacy64"}:
            baseline_scores = aggregate(baseline_rows, "common64_normalized_mse")
            doc.paragraph(
                f"The redesigned frozen source reduces matched-resolution held-out MSE by {100 * (1 - baseline_scores['Base/best.pt'] / baseline_scores['Legacy64']):.1f}% relative to the legacy source. "
                "This gain belongs to baseline development, not to coherence post-training."
            )
        doc.paragraph(
            f"Across {len({r['seed'] for r in test})} training seeds, the validation-selected exploratory Fourier term has test MSE {mse[chosen]:.5f} "
            f"and vorticity relative error {vort[chosen]:.4f}, versus {mse[pde]:.5f} and {vort[pde]:.4f} for PDE post-training. "
            f"Its vorticity error changes by {100 * (vort[chosen] / vort[data_arm] - 1):+.1f}% relative to matched data-only continuation. "
            "The original-family selection retains the unchanged source in all three repetitions; the Fourier benefit does not extend to enstrophy error. "
            "Practical comparability with PDE and incremental benefit over data-only continuation are evaluated using paired uncertainty, not assumed from a decrease in a training descriptor."
        )
    else:
        doc.paragraph(
            "The post-training efficacy conclusion is pending. This version is an auditable methods-and-progress manuscript, not evidence that coherence matches PDE refinement or improves upon data-only continuation."
        )
    doc.heading("1. Research question and related work")
    doc.paragraph(
        "The initiating goal is to test whether three coherence families, individually or in combination, can match PDE-residual post-training while producing more physically faithful sparse reconstructions. "
        "The revised scope increases resolution and data volume, strengthens the frozen diffusion baseline, and excludes forecasting. "
        "The previous pilot found narrow primary-error parity for cross-spectrum coherence but no clear added value beyond data-only continuation; it motivates a stronger controlled test rather than a positive premise."
    )
    doc.paragraph(
        "Sinusoidally forced two-dimensional Kolmogorov flow is a canonical setting for studying recurrent structures and chaotic statistics [1]. "
        "The present Re=40 case is a finite-domain, moderate-Reynolds-number benchmark; finer sampling must not be confused with establishing an asymptotic inertial range. "
        "DiffusionPDE [2] motivates sparse reconstruction with diffusion priors. Observation-guided flow reconstruction [3] emphasizes conditioning and physical consistency, while diffusion design-space work [4] motivates explicit accounting for training and sampling choices. "
        "Our local conditional U-Net and weighted post-training objectives are not exact reproductions of these papers. Flow-OPD [5] offers specialist-teacher alignment followed by routed on-policy student distillation. "
        "It remains optional here: this study first tests whether the objectives produce useful, complementary physical improvements. Weighted loss combinations are not represented as Flow-OPD."
    )
    doc.heading("2. Governing system, data and numerical audit")
    doc.paragraph(
        "On the endpoint-free periodic square [0,2π)², the dimensionless velocity U=(u,v) satisfies ∂tU + (U·∇)U + ∇p − Re⁻¹ΔU − (sin(4y),0)=0 and ∇·U=0, with Re=40 and zero-mean pressure. "
        "The repository vorticity solver uses float64 ETDRK4 and strict two-thirds spectral dealiasing. Independent seeds 30000–30191 define initial conditions. "
        "After 40 time units of burn-in, 61 frames are saved from t=40 to 70, separated by 0.5. The primary solver step is 0.005. "
        "Training-only field means and standard deviations normalize all arms. Splits are by trajectory, never by adjacent frame. The 128 training trajectories contain 7,808 stored states; temporal correlation means that these are not 7,808 independent realizations."
    )
    doc.paragraph(
        "At every saved state the solver also records instantaneous u_t and v_t from its vorticity right-hand side. These privileged labels are used only by the supervised PDE comparator and explicitly labeled residual diagnostics; they are removed from reconstruction inputs. "
        "A static sparse snapshot does not determine its own time derivative, so the PDE comparator is not a label-free physical oracle. All post-training arms otherwise share paired dense training references."
    )
    numerical = []
    for kind in ("time_step", "spatial_grid"):
        subset = [r for r in audit["resolution_rows"] if r["comparison"] == kind]
        numerical.append(
            [
                "Δt .005 vs .0025" if kind == "time_step" else "256 vs 512, Δt .0025",
                *[
                    f"{np.mean([r[k] for r in subset]):.3g}"
                    for k in (
                        "velocity_relative_l2",
                        "vorticity_relative_l2",
                        "energy_spectrum_relative_l1",
                    )
                ],
            ]
        )
    doc.table(
        ["Matched comparison", "Velocity rel. L2", "Vorticity rel. L2", "Spectrum rel. L1"],
        numerical,
    )
    doc.paragraph(
        "Refinement uses the same first 12 training initial conditions and t=40,50,60,70. The 512×512 field is Fourier-low-pass resampled to 256×256 for spatial comparison. "
        "These means establish small discrepancies on the sampled cases, not a proof of convergence for arbitrary parameters or arbitrarily long chaotic trajectories. "
        "The larger grid does not add meaningful resolved scales for these particular DNS fields. Mean training kinetic energy increases from approximately 0.644 to 0.682 over the saved window; complete stationarity is not asserted."
    )
    doc.figure(
        audit_figure(audit, output),
        "Figure 1. Training-only numerical refinement and flow characterization. Shading shows the 10th–90th trajectory percentiles, not confidence intervals for independent frames. The spectral cutoff marker is only a reference: coherence filtering uses an axis-aligned Fourier support, not a radial truncation.",
    )
    doc.table(
        ["Grid", "Pixels / state", "Native step, batch 4", "Peak model allocation"],
        [
            ["256×256", "65,536", "0.0127 s", "1.41 GiB"],
            ["512×512", "262,144", "0.0387 s", "5.38 GiB"],
        ],
    )
    doc.paragraph(
        "These preliminary H100 measurements cover synthetic denoising forward/backward only, not end-to-end training. "
        "They exclude corpus storage, optimizer/EMA state, eight-step reconstruction unrolling and validation. "
        "Recorded production histories include actual elapsed times but concurrent jobs and interruptions prevent treating those as isolated hardware benchmarks."
    )
    doc.heading("3. A strengthened frozen diffusion baseline")
    doc.paragraph(
        "The source model is a v-parameterized conditional U-Net with 4.08 million parameters, base width 32 and five levels with channel multipliers (1,2,4,4,4). "
        "All denoising convolutions use periodic padding. A normalized periodic Gaussian interpolation of observed values supplies dense conditioning with bandwidth 0.35 radians; no dense target enters this context. "
        "Pressure is never observed. Thirty-two sensor positions are drawn on a 64×64 physical lattice and mapped exactly onto finer grids, preserving the observation information across resolutions. "
        "DDIM uses eight steps, noise-consistent observed entries at intermediate levels, and exact observed-value clamping at its output."
    )
    doc.paragraph(
        "Native diffusion training uses 24,000 AdamW updates, batch four, initial learning rate 3×10⁻⁴, 500-update warm-up and cosine decay to ten percent of the initial rate. "
        "Reconstruction alignment then uses 1,500 updates at 5×10⁻⁵ on endpoint MSE plus 0.1 times native diffusion loss. "
        "Both phases compare raw and exponential-moving-average weights (decay 0.995) on fixed validation targets and noise. "
        "The best alignment checkpoint, including its step-zero candidate, is frozen before any coherence arm begins. Longer source training and alignment are baseline improvements, not credited to coherence."
    )
    doc.paragraph(
        "A matched 28-trajectory control uses the same architecture, update budget and full-training reference normalizer, isolating exposure to fewer training trajectories conditional on shared normalization. "
        "It is not a fully independent small-data normalization study. The old 64×64 source is compared only after both predictions and the new ground truth are resampled to common 64×64 support, using identical physical sensors and new-data normalization. "
        "The third source seed uses CPU-staged corpus storage to reduce GPU memory; an exact GPU batch-equality test checks targets, observations and assisted labels against resident storage. "
        "Native 256×256 errors are reported separately; unrelated pilot and expanded-dataset averages are not used as evidence of a gain."
    )
    doc.figure(
        learning_figure(directory, output),
        "Figure 2. Validation-selected baseline learning curves under matched update budgets. Native training and endpoint alignment are separate phases. A larger training set is not assumed to be beneficial merely because it contains more states.",
    )
    comparison_rows = load_rows(main, "validation", frames=2, draws=1)
    if comparison_rows:
        scores = aggregate(comparison_rows, "common64_normalized_mse")
        vort = aggregate(comparison_rows, "common64_vorticity_relative_l2")
        doc.table(
            ["Source checkpoint", "Common-64 MSE", "Common-64 vorticity"],
            [[label(a), f"{scores[a]:.5f}", f"{vort[a]:.5f}"] for a in scores],
        )
        if "Base/best.pt" in scores and "Legacy64" in scores:
            gain = 100 * (1 - scores["Base/best.pt"] / scores["Legacy64"])
            doc.paragraph(
                f"On these matched validation states, the final frozen source changes common-grid MSE by {gain:.1f}% downward relative to the legacy source. "
                "This comparison is validation evidence for the complete redesigned baseline; it does not isolate the causal effect of any single architecture change."
            )
        small_rows = load_rows(
            directory / "scale256_small28_seed142", "validation", frames=2, draws=1
        )
        if small_rows:
            small_scores = aggregate(small_rows, "common64_normalized_mse")
            small_vort = aggregate(small_rows, "common64_vorticity_relative_l2")
            if "Base/best.pt" in small_scores:
                doc.paragraph(
                    f"The matched 28-trajectory aligned source scores {small_scores['Base/best.pt']:.5f} MSE and {small_vort['Base/best.pt']:.5f} vorticity error. "
                    f"Increasing to 128 trajectories changes MSE by {100 * (scores['Base/best.pt'] / small_scores['Base/best.pt'] - 1):+.2f}% "
                    "under this equal-update-budget control. Thus the large improvement over the legacy model is not explained by data expansion alone."
                )
    matched_test = [
        r for r in test if r["seed"] == 142 and r["arm"] in ("Base/best.pt", "Legacy64")
    ]
    if {r["arm"] for r in matched_test} == {"Base/best.pt", "Legacy64"}:
        tm = aggregate(matched_test, "common64_normalized_mse")
        tv = aggregate(matched_test, "common64_vorticity_relative_l2")
        doc.table(
            ["Matched test baseline", "Common-64 MSE", "Common-64 vorticity"],
            [[label(a), f"{tm[a]:.5f}", f"{tv[a]:.5f}"] for a in ("Legacy64", "Base/best.pt")],
        )
        doc.paragraph(
            f"On the sealed test states for the primary seed, the redesigned frozen baseline reduces matched-grid MSE by {100 * (1 - tm['Base/best.pt'] / tm['Legacy64']):.1f}% "
            f"and vorticity error by {100 * (1 - tv['Base/best.pt'] / tv['Legacy64']):.1f}%. "
            "This is a one-source matched comparison, separate from the three-seed post-training contrasts."
        )
    doc.heading("4. Coherence objectives and matched post-training")
    doc.paragraph(
        "For a frozen source θ₀, each child minimizes L = MSE(x̂,x) + 0.1 L_native + λ |S|⁻¹ Σ(j∈S) s_j L_j, starting from θ₀. "
        "The fixed scale s_j is the ratio of median parameter-gradient norms of the retention objective and objective j over three training-only calibration batches. "
        "Clipping scales to [10⁻⁶,10⁶] prevents unbounded ratios. Combinations average active family contributions, so adding families does not mechanically multiply the auxiliary budget. "
        "Every arm uses 200 AdamW updates at 10⁻⁵, batch four, gradient clipping at norm one, the same minibatches and reconstruction noise, and validation-MSE selection every 50 updates including step zero. "
        "Data continuation has λ=0 and is essential for attributing incremental benefit."
    )
    doc.table(
        ["Term", "Implemented descriptor", "What it does not guarantee"],
        [
            [
                "A: distribution",
                "Marginal Wasserstein-2, pairwise sliced Wasserstein, and joint top-direction sliced Wasserstein on u,v,p.",
                "Correct location of a coherent structure.",
            ],
            [
                "B: cross-spectrum",
                "Graph-frequency inter-field coherence and cross-band coupling on a periodic torus embedding; 96 modes, 16 neighbors.",
                "A unique field or exact differential compatibility.",
            ],
            [
                "C: topology",
                "Self and pairwise fibered Betti curves, H0/H1, both filtration directions; five target quantiles and one line per pair.",
                "Metric shape, vortex strength, or accurate velocity derivatives.",
            ],
            [
                "PDE",
                "Sum of full-grid mean squared momentum, divergence and pressure-gauge residuals in physical units, all with unit internal weights; DNS instantaneous temporal labels.",
                "A universally optimal estimator or a label-free static constraint.",
            ],
        ],
    )
    doc.paragraph(
        "A/B/C operate on a 32×32 Fourier-low-pass raster, rather than aliasing-prone strided samples. The graph basis is persisted across arms and restarts. "
        "Topology uses periodic geometry, Gaussian smoothing σ=0.8 raster pixels and straight-through filtration sharpness 12. A compiled elder-rule pairing routine accelerates the existing estimator; forward values and gradients are checked against the original Python path. "
        "This is computational acceleration, not a changed topological loss. The coarse descriptor raster may miss high-frequency defects in a 256×256 reconstruction."
    )
    doc.paragraph(
        "The primary matrix is Data, PDE, A, B, C, AB, AC, BC and ABC, with λ∈{0.1,1} for every non-Data arm. "
        "Additional variants isolate A's marginal term (A_self), add B's existing band-energy term (B_energy), isolate C's self term (C_self), and augment A with full-grid vorticity-distribution matching (Aω and AωBC). "
        "For Aω, physical vorticity is differentiated before any coarse resampling, normalized by its training RMS, and its marginal loss is averaged with A. "
        "This kinematically informed descriptor uses no PDE residual, but it is not devoid of physical knowledge. The complete declared matrix contains 27 children."
    )
    doc.heading("4.1 What distribution coherence can certify")
    doc.paragraph(
        "For equally weighted scalar samples a and b, let W₂ denote their empirical Wasserstein distance and R_a, R_b their root-mean-square amplitudes. "
        "The exact finite-sample bound |E[a²]/2 − E[b²]/2| ≤ W₂(a,b)(R_a+R_b)/2 follows by pairing sorted samples, "
        "writing a²−b²=(a−b)(a+b), and applying Cauchy–Schwarz and the triangle inequality. "
        "Applied to physical vorticity, this bounds enstrophy discrepancy. Applied separately to u and v, it bounds kinetic-energy discrepancy by the sum of two such bounds. "
        "Field-normalized losses require multiplication by their physical normalization scales when interpreting W₂. "
        "This provides a direct moment-level rationale for distribution coherence, not merely a descriptor preference."
    )
    doc.paragraph(
        "The bound concerns amplitude statistics and becomes useful when the RMS amplitudes remain controlled; it does not constrain their spatial correspondence. "
        "A translated vorticity field can have W₂=0 and identical enstrophy while having large pointwise error. "
        "For the coarse A raster, the bound applies to the filtered fields, not automatically to discarded small scales. "
        "The full-grid Aω extension avoids that particular truncation for vorticity. "
        "Likewise, graph-band power and Betti curves characterize particular aspects of field organization without establishing the momentum equation or pressure compatibility. "
        "The paper therefore treats these certificates as a mechanistic justification and tests spatial fidelity and differential constraints separately."
    )
    doc.heading("4.2 Validation-driven Fourier extension")
    doc.paragraph(
        "Partial validation exposed a scale mismatch: the original graph spectrum retains 96 modes of a 32×32 raster, and its squared-magnitude coherence discards cross-field phase. "
        "We therefore added four explicitly exploratory runs before any test use: B_F and A+B_F+C, each at λ=0.1 and 1, in a separate post_fourier_v1 profile. "
        "These are not retroactively described as part of the prospectively declared 27-arm matrix. They use the same frozen parent, updates, retention term, learning rate and random schedules; the new family scale is calibrated on the same training-only batches."
    )
    doc.paragraph(
        "B_F averages two full-grid periodic FFT losses. Auto-power loss is mean squared log-power discrepancy across nonzero modes and fields, with powers clamped below at 10⁻¹² in model units. "
        "Phase-sensitive loss compares complex normalized cross-spectra, averaged over field pairs and modes where both reference powers exceed the absolute floor and 10⁻⁸ of that field's maximum reference modal power. "
        "Statistics use the four-sample ensemble, not pixel-wise phase alignment to the target. A+B_F+C substitutes this descriptor for graph-spectrum B while retaining the original A and C. "
        "There are no PDE coefficients or temporal-derivative labels in either new coherence objective."
    )
    doc.paragraph(
        "The kinematic rationale is direct: for physical velocity spectral covariance C(k)=E[Û(k)Û(k)*], expected divergence power at mode k is kᵀC(k)k. "
        "Its discrepancy is bounded by ||k||² times the Frobenius covariance discrepancy. For model-normalized fields, the known channel scales enter the wavevector factors. "
        "Matching only covariance magnitudes does not retain this implication, because incorrect relative velocity signs/phases can have the same magnitude coherence. "
        "A controlled equal-power sinusoidal example verifies that the new complex descriptor distinguishes such fields. "
        "The implemented floors, reference-support selection and finite ensemble make it a soft statistical objective, not an exact incompressibility constraint. Translation invariance and the need for state/observation fidelity remain."
    )
    doc.heading("5. Evaluation and falsifiable claims")
    doc.table(
        ["Analytic kinematic example", "Incompressible reference", "Wrong relative sign"],
        [
            ["Velocity (u,v)", "(sin(x+y), −sin(x+y))", "(sin(x+y), sin(x+y))"],
            ["Per-field modal powers", "Identical", "Identical"],
            ["Squared coherence magnitude", "1", "1"],
            ["Complex u-v coherence", "−1", "+1"],
            ["Divergence RMS", "0", "√2"],
        ],
    )
    doc.paragraph(
        "Primary metrics are normalized field MSE and full-grid vorticity relative L2. Secondary measures include vorticity correlation, velocity and gauge-adjusted pressure error, divergence RMS, pressure-Poisson defect, energy spectra, kinetic energy, enstrophy, palinstrophy, injection/dissipation and directional second/fourth-order velocity increments. "
        "These physical diagnostics are computed independently of the coherence estimators. A small derivative or Poisson defect indicates compatibility, not automatically agreement with the correct target field. "
        "Assisted momentum residuals are labeled separately from label-free spatial diagnostics."
    )
    doc.paragraph(
        "Checkpoint selection within an arm uses validation MSE. Across arms, the predeclared rule chooses minimum validation vorticity relative error subject to MSE ≤1.05 times Data MSE. "
        "PDE and coherence choices are made separately. The complete validation matrix and selected checkpoint hashes are frozen before test use. "
        "Within-arm checkpoint selection uses t=40.5 and 69.5 with one fixed reconstruction draw. Across-arm selection and test evaluation use t=40.5, 55 and 69.5 with two stochastic draws per trajectory. "
        "Frames and draws are averaged within each seed/trajectory cell; paired bootstrap resamples training seeds and held-out trajectories, not pixels or frames. "
        "With one training seed, intervals describe only held-out-trajectory uncertainty. Practical non-inferiority margins are 5% MSE and 10% vorticity-error degradation against PDE; even a passed margin is limited to this benchmark. "
        "Incremental benefit over Data is a separate contrast. Multiple secondary metrics are descriptive, not multiplicity-adjusted confirmatory claims."
    )
    shift = audit["negative_control_x_translation"]
    doc.paragraph(
        f"A quarter-domain periodic x-translation of training reference fields preserves every full-grid per-field histogram exactly and has mean energy-spectrum relative discrepancy {np.mean([r['energy_spectrum_relative_l1'] for r in shift]):.2g}, "
        f"yet mean vorticity relative error is {np.mean([r['vorticity_relative_l2'] for r in shift]):.3f}. "
        "This is an identifiability control, not a competing reconstruction algorithm: it changes sensor agreement and target structure placement. "
        "It does not assert that every joint graph descriptor is translation invariant. It demonstrates why descriptor reduction alone cannot establish better physics reconstruction."
    )
    doc.heading("6. Post-training results")
    no_ops = [
        p.parent.name
        for profile in ("post_v1", "post_fourier_v1")
        for p in (main / profile).glob("*/complete.json")
        if read(p)["selected_step"] == 0
    ]
    if no_ops:
        doc.paragraph(
            "Arms whose validation-selected checkpoint is the unchanged source: "
            + ", ".join(sorted(no_ops))
            + ". "
            "These are explicit no-op outcomes, not successful refinements. A no-op matching a PDE comparator does not establish a causal benefit from the coherence objective."
        )
    failure_history = main / "post_v1/C_self_w1/history.json"
    if failure_history.exists():
        history = read(failure_history)
        final = history[-1] if isinstance(history, list) else None
        if final and "validation_mse" in final:
            doc.paragraph(
                f"A concrete adverse result is self-topology at λ=1: the final update has validation MSE {final['validation_mse']:.4f}, "
                "although checkpoint selection safely retains step zero. Reporting only the selected checkpoint would conceal this training instability."
            )
    figures = validation_figures(val, output)
    if figures:
        doc.figure(
            figures[0],
            "Figure 3. Validation MSE–vorticity trade-off. Orange denotes PDE, black Data and teal coherence. Circles indicate λ=0.1 (or Data); triangles λ=1. Labels highlight controls and the lowest-vorticity eligible coherence arm. The full matrix identifies every arm in Figure 4.",
        )
        doc.figure(
            figures[1],
            "Figure 4. Independent physical-error changes relative to matched Data continuation. Negative values are improvements. F* marks the validation-driven Fourier extension; other rows belong to the predeclared 27-arm matrix. A dagger denotes a selected step-zero checkpoint (unchanged source), not a successful refinement. Results expose trade-offs rather than reducing physics to one score.",
        )
    if selection:
        doc.paragraph(
            f"Validation selected coherence {label(selection['candidate'])} and PDE {label(selection['reference'])}. "
            f"The best candidate in the predeclared 27-arm protocol is {label(selection['predeclared_candidate'])}. "
            f"The best eligible candidate restricted to the original seven family combinations is {label(selection['original_family_candidate']) if selection['original_family_candidate'] else 'absent'}. "
            "Selection among many validation arms is exploratory; held-out test contrasts are required for the principal claim."
        )
    if not test:
        doc.paragraph(
            "No new held-out test efficacy results are available in this report version. Neither practical comparability nor improvement over data-only continuation has been established for the expanded study."
        )
    else:
        common = [r for r in test if "normalized_mse" in r]
        metrics = (
            "normalized_mse",
            "vorticity_relative_l2",
            "divergence_rms",
            "pressure_poisson_rms",
            "energy_spectrum_relative_l1",
        )
        scores = {m: aggregate(common, m) for m in metrics}
        doc.table(
            [
                "Test arm",
                "MSE",
                "Vorticity",
                "Divergence",
                "Pressure defect",
                "Spectrum",
                "Steps by seed",
            ],
            [
                [
                    label(a),
                    *[f"{scores[m][a]:.4g}" for m in metrics],
                    "/".join(
                        str(v)
                        for _, v in sorted(
                            {r["seed"]: r["selected_step"] for r in common if r["arm"] == a}.items()
                        )
                    ),
                ]
                for a in scores[metrics[0]]
            ],
        )
        if selection:
            chosen, data_arm = selection["candidate"], selection["data"]
            doc.paragraph(
                f"Relative to Data, the selected Fourier arm changes mean divergence RMS by {100 * (scores['divergence_rms'][chosen] / scores['divergence_rms'][data_arm] - 1):+.1f}% "
                f"and pressure-Poisson defect by {100 * (scores['pressure_poisson_rms'][chosen] / scores['pressure_poisson_rms'][data_arm] - 1):+.1f}%. "
                "These secondary diagnostics are descriptive physical-compatibility measures. Their improvement does not imply uniform improvement in enstrophy, large-scale structure, or every turbulence statistic."
            )
            ens = aggregate(common, "enstrophy_relative_error")
            pal = aggregate(common, "palinstrophy_relative_error")
            doc.paragraph(
                f"The trade-off is visible in enstrophy: mean relative error is {ens[chosen]:.4f} for the Fourier arm versus {ens[data_arm]:.4f} for Data, "
                f"a {100 * (ens[chosen] / ens[data_arm] - 1):.1f}% increase. Palinstrophy relative error decreases from {pal[data_arm]:.2f} to {pal[chosen]:.2f}, "
                "but remains large. Cleaning derivative-sensitive small-scale artifacts and matching integral turbulence statistics are distinct objectives."
            )
        intervals = {}
        if selection:
            candidates = list(
                dict.fromkeys(
                    [
                        selection["candidate"],
                        selection["predeclared_candidate"],
                        selection["original_family_candidate"],
                    ]
                )
            )
            for candidate in [a for a in candidates if a is not None]:
                references = [selection["reference"], selection["data"]]
                if candidate == selection["candidate"]:
                    references.append("Base/best.pt")
                for reference in references:
                    for metric in metrics[:2]:
                        subset = [r for r in common if r["arm"] in (candidate, reference)]
                        if {r["arm"] for r in subset} == {candidate, reference}:
                            interval = paired_ratio_interval(subset, candidate, reference, metric)
                            intervals[f"{candidate}|{reference}|{metric}"] = interval
                            doc.paragraph(
                                f"{label(candidate)} versus {label(reference)}, {metric.replace('_', ' ')}: "
                                f"{100 * interval['relative_change']:+.2f}% relative change, 95% paired cluster interval "
                                f"[{100 * interval['low']:+.2f}%, {100 * interval['high']:+.2f}%], "
                                f"{interval['seeds']} training seeds and {interval['trajectories']} held-out trajectories. "
                                "Negative changes favor coherence."
                            )
        write_json(output / "test_intervals.json", intervals)
        if intervals:
            doc.figure(
                interval_figure(intervals, output),
                "Figure 5. Paired test uncertainty. Lines are 95% seed/trajectory cluster bootstrap intervals. Negative changes favor coherence; dashed lines mark the predeclared 5% MSE and 10% vorticity degradation margins. These are benchmark-specific comparisons, not universal equivalence claims.",
            )
        for path, caption in zip(
            reconstruction_figures(main, selection, output),
            (
                "Figure 6. Predesignated test example: first test trajectory, middle evaluation frame, first stochastic draw. All models share reference-based color limits; extreme reconstruction values can saturate. Black crosses mark velocity sensors. This example is not selected for favorable appearance.",
                "Figure 7. Held-out energy spectra and directional structure functions, averaged over 32 trajectories, three frames and two draws for the primary training seed. Curves are physical statistics, not coherence losses; no inertial-range scaling exponent is asserted.",
                "Figure 8. Descriptor losses and a separate vorticity-error characterization. The graph-spectrum descriptor is computed on fixed four-trajectory ensembles. Pixel quantiles are descriptive and are not used as independent statistical replicates.",
                "Figure 9. Primary-seed test error at full and common Fourier support, together with shell-resolved vorticity-error power. This separates large-scale state mismatch from high-frequency artifacts. Power below 10⁻⁷ is outside the displayed range. The dashed k=32 line is a scale reference, not an exact radial representation of the square common-grid filter.",
            ),
        ):
            doc.figure(path, caption)
        certificate_rows = []
        if selection:
            for name in dict.fromkeys(
                ["Base/best.pt", selection["data"], selection["reference"], selection["candidate"]]
            ):
                path = main / "characterization" / (name.replace("/", "_") + "_test.json")
                if not path.exists():
                    continue
                record = read(path)
                certs = [r["enstrophy_certificate"] for r in record["rows"]]
                certificate_rows.append(
                    [
                        label(name),
                        f"{np.mean([r['half_second_moment_error'] for r in certs]):.4g}",
                        f"{np.mean([r['wasserstein_bound'] for r in certs]):.4g}",
                        f"{np.mean([r['two_draw_pair_mse'] for r in record['two_draw_diagnostics']]):.4g}",
                        f"{np.mean([r['two_draw_mean_mse'] for r in record['two_draw_diagnostics']]):.4g}",
                    ]
                )
        if certificate_rows:
            doc.table(
                [
                    "Primary-seed test arm",
                    "Enstrophy absolute error",
                    "Mean W₂ bound",
                    "Draw-pair MSE",
                    "Two-draw mean MSE",
                ],
                certificate_rows,
            )
            doc.paragraph(
                "The empirical moment certificate is evaluated per prediction in physical units and then averaged. The inequality holds sample-wise; its mean is an upper bound on mean absolute enstrophy discrepancy, not a confidence interval. "
                "The two-draw quantities separately describe stochastic variation and the MSE of the paired sample mean. They do not establish calibrated reconstruction uncertainty."
            )
            reference_rows = read(main / "characterization/Base_best.pt_test.json")["rows"]
            doc.paragraph(
                f"For scale context, the stored test reference fields have mean divergence RMS {np.mean([r['target']['divergence_rms'] for r in reference_rows]):.3g} "
                f"and pressure-Poisson defect {np.mean([r['target']['pressure_poisson_rms'] for r in reference_rows]):.3g}. "
                "Reconstruction defects remain far larger. Comparative improvement should not be interpreted as satisfying the physical constraints to DNS accuracy."
            )
    doc.heading("7. Conclusions")
    if selection and test:
        candidate = selection["candidate"]
        pde = selection["reference"]
        data_arm = selection["data"]
        mi = intervals[f"{candidate}|{pde}|normalized_mse"]
        vi = intervals[f"{candidate}|{pde}|vorticity_relative_l2"]
        dm = intervals[f"{candidate}|{data_arm}|normalized_mse"]
        dv = intervals[f"{candidate}|{data_arm}|vorticity_relative_l2"]
        comparable = mi["high"] < 0.05 and vi["high"] < 0.10
        incremental = dm["high"] < 0.05 and dv["high"] < 0
        doc.paragraph(
            (
                "The selected exploratory Fourier term meets"
                if comparable
                else "The selected exploratory Fourier term does not establish"
            )
            + " the benchmark's joint practical non-inferiority criterion relative to PDE post-training: "
            f"the upper 95% interval endpoints are {100 * mi['high']:.2f}% for MSE and {100 * vi['high']:.2f}% for vorticity error, "
            "against degradation margins of 5% and 10%. This is non-inferiority within prespecified tolerances, not exact equivalence or proof that PDE is a universal optimum."
        )
        doc.paragraph(
            (
                "There is also evidence of incremental physical benefit"
                if incremental
                else "Incremental physical benefit is not jointly established"
            )
            + " beyond data-only continuation under the separate criterion of lower vorticity error and MSE within the 5% guardrail. "
            f"The paired vorticity-error change is {100 * dv['relative_change']:+.2f}% [{100 * dv['low']:+.2f}%, {100 * dv['high']:+.2f}%]. "
            "The full-grid and common-support comparisons should be read together: reducing high-frequency artifacts is a real improvement in spatial physical compatibility, but is not automatically better large-scale vortex localization."
        )
        bm = intervals[f"{candidate}|Base/best.pt|normalized_mse"]
        bv = intervals[f"{candidate}|Base/best.pt|vorticity_relative_l2"]
        doc.paragraph(
            f"Relative to the strengthened frozen Base itself, Fourier post-training changes MSE by {100 * bm['relative_change']:+.2f}% "
            f"[{100 * bm['low']:+.2f}%, {100 * bm['high']:+.2f}%] and vorticity error by {100 * bv['relative_change']:+.2f}% "
            f"[{100 * bv['low']:+.2f}%, {100 * bv['high']:+.2f}%]. "
            "This is a modest physical refinement, not the large MSE improvement achieved by redesigning and training the source model."
        )
        doc.paragraph(
            "The original A/B/C objectives and their combinations did not provide the same primary-seed validation improvement: the chosen original and predeclared checkpoints retain the unchanged source in all three repetitions. "
            "This negative result is retained, not folded into the exploratory term's outcome. The Fourier extension changes both spectral support and phase sensitivity; this experiment does not isolate which change causes its effect. "
            "A dedicated power-only/phase-only ablation and a new Reynolds-number benchmark are prospective follow-ups, not results of this study. "
            "The defensible message is therefore specific: strengthen and freeze the reconstruction baseline first, then assess physically motivated statistical objectives against both continued fitting and an explicitly assisted PDE comparator. Merely lowering coherence losses is insufficient."
        )
    else:
        doc.paragraph("Final efficacy conclusions await the frozen-choice held-out comparisons.")
    doc.heading("8. Limitations and reproducibility")
    doc.paragraph(
        "The study is restricted to one forcing, one Reynolds number, a periodic square, noiseless colocated velocity observations and paired dense training targets. "
        "It does not establish robustness to unseen Reynolds numbers, noisy sensors, irregular boundaries, three-dimensional turbulence or unpaired-reference learning. "
        "A 512×512 DNS refinement check is not a separately trained 512×512 reconstruction benchmark. Coarse coherence evaluation, small batch ensembles and eigenspace choices can affect descriptor sensitivity. "
        "Exact sensor clamping can introduce localized high-frequency defects; full-grid derivative metrics are deliberately retained to reveal them. "
        "Endpoint MSE alignment may reduce stochastic sample diversity. Two draws per state do not establish posterior calibration, coverage or multimodal fidelity; no such generative uncertainty claim is made. "
        "The source redesign changes multiple factors, so its aggregate improvement cannot be attributed solely to expanded data. A high-quality report can support a negative or mixed result; the hypothesis is not an entitlement to a positive conclusion."
    )
    doc.paragraph(
        "Only three independently initialized training seeds are used. A paired two-way bootstrap preserves the crossed trajectory/seed design, but three seeds provide limited information about the population of possible training outcomes. "
        "The exploratory Fourier hypothesis was informed by validation failures; the held-out test remains separate, but external replication is needed before generalizing the resulting claim."
    )
    doc.paragraph(
        "All code reuses the existing Kolmogorov solver, diffusion adapter, normalization, coherence families, physics operators and clustered analysis utilities. "
        "Large artifacts are stored in /scratch/zituoc/phycoflow-scaleup.lG3n7e because the home-directory user quota was insufficient; scratch retention is not guaranteed. "
        "The interrupted quota-limited file is preserved but excluded. Completed datasets, resolved configurations, RNG schedules, graph basis, checkpoint parent hashes, histories and per-sample evaluation records are retained. "
        "Training phases and post-training arms resume from optimizer states. CPU tests check exact continuation and immutable source weights; GPU tests check equality of staged and resident batches. Bitwise training reproducibility across GPU hardware is not asserted. No external paper submission or publication has been performed."
    )
    doc.paragraph(
        "Entrypoints under cases/kolmogorov are large_dataset.py (DNS), scale_audit.py (refinement), scale_experiment.py (native and alignment), "
        "scale_posttrain.py (the declared sweep), scale_selection.py (frozen validation choice), scale_evaluate.py (static errors), "
        "scale_characterize.py (descriptors and field examples), and scale_report.py (this manuscript). "
        "The source configuration is configs/canonical/scale256.yaml; plotting dependencies are recorded in configs/canonical/scale-requirements.txt. "
        "Run commands and durable artifact locations accompany the workspace study plan. Earlier pilot reports remain untouched."
    )
    regression = output / "regression-tests.xml"
    if regression.exists():
        suites = list(ET.parse(regression).getroot().iter("testsuite"))
        counts = {
            key: sum(int(s.attrib.get(key, 0)) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
        doc.paragraph(
            f"The recorded Kolmogorov regression run contains {counts['tests']} tests, {counts['failures']} failures, "
            f"{counts['errors']} errors and {counts['skipped']} skips. It checks numerical operators, observations, "
            "coherence gradients, resumed optimization, source immutability, selection separation and staged batches. "
            "A separate whole-repository check encountered two unrelated GL_RBF_CQ failures because optional pykeops was unavailable; whole-repository success is not claimed. "
            "Dataset and checkpoint SHA256 hashes, an archived source snapshot and package versions are recorded in provenance.json."
        )
    doc.heading("References")
    for reference in (
        "[1] Chandler and Kerswell. Invariant recurrent solutions embedded in a turbulent two-dimensional Kolmogorov flow. Journal of Fluid Mechanics (2013). [Author preprint](https://arxiv.org/abs/1207.4682).",
        "[2] Huang et al. DiffusionPDE: Generative PDE-Solving Under Partial Observation (2024). [Paper](https://arxiv.org/abs/2406.17763).",
        "[3] Amorós-Trepat et al. Guiding diffusion models to reconstruct flow fields from sparse data (2025). [Paper](https://arxiv.org/html/2510.19971v2).",
        "[4] Karras et al. Elucidating the Design Space of Diffusion-Based Generative Models (2022). [Paper](https://arxiv.org/abs/2206.00364).",
        "[5] Fang et al. Flow-OPD: On-Policy Distillation for Flow Matching Models (2026). [Paper, version 5](https://arxiv.org/abs/2605.08063v5).",
    ):
        doc.paragraph(reference)
    doc.finish()
    for split, rows in (("validation", val), ("test", test)):
        if not rows:
            continue
        with (output / f"{split}_per_sample.csv").open("w", newline="") as stream:
            keys = sorted(set().union(*(r.keys() for r in rows)))
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    print(output / "manuscript.pdf", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.directory, args.output)
