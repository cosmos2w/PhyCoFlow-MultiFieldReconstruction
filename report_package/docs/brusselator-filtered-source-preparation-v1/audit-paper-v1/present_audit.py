"""Render the authenticated complete audit without selecting a method."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAMES = ("MSE", "Data", "PDE", "A", "B", "C")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha(args.source / "receipt.json") != args.receipt_sha256:
        raise ValueError("collection receipt changed")
    receipt = json.loads((args.source / "receipt.json").read_text())
    for relative, digest in receipt["artifacts"].items():
        if sha(args.source / relative) != digest:
            raise ValueError("collection artifact changed")
    audit = json.loads((args.source / "analysis.json").read_text())
    summary = json.loads((args.source / "summary.json").read_text())
    if not audit["complete"] or receipt["combination_records"] != 42:
        raise ValueError("require the completed audited collection")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for name in (
        "analysis.json",
        "summary.json",
        "receipt.json",
        "objectives.csv",
        "combinations.csv",
        "pairwise.csv",
    ):
        shutil.copyfile(
            args.source / name,
            out / ("collection-receipt.json" if name == "receipt.json" else name),
        )
    shutil.copyfile(__file__, out / "present_audit.py")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for filtered, axis, label in zip(
        (False, True), axes, ("Raw endpoint", "Grid-32 filtered endpoint"), strict=True
    ):
        selected = [row for row in audit["rows"] if row["filtered"] is filtered]
        matrix = np.full((6, 6), np.nan)
        for i, left in enumerate(NAMES):
            for j, right in enumerate(NAMES):
                values = [
                    row["cosines"][left][right]
                    for row in selected
                    if row["cosines"][left][right] is not None
                ]
                if values:
                    matrix[i, j] = np.mean(values)
                axis.text(
                    j,
                    i,
                    f"{matrix[i, j]:+.2f}"
                    + (f"\nn={len(values)}" if len(values) < 3 else "")
                    if values
                    else "NA",
                    ha="center",
                    va="center",
                    fontsize=7,
                )
        picture = axis.imshow(
            np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap="coolwarm"
        )
        axis.set(
            xticks=range(6),
            yticks=range(6),
            xticklabels=NAMES,
            yticklabels=NAMES,
            title=label,
        )
    figure.colorbar(
        picture, ax=axes, shrink=0.8, label="Mean parameter-gradient cosine"
    )
    figure.savefig(out / "gradient_cosines.png", dpi=180)
    figure.savefig(out / "gradient_cosines.pdf")
    plt.close(figure)
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12
    story = []

    def paragraph(text):
        story.extend([Paragraph(text, styles["BodyText"]), Spacer(1, 7)])

    def table(rows, widths):
        value = Table(rows, colWidths=[w * inch for w in widths], repeatRows=1)
        value.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#deebec")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend([value, Spacer(1, 10)])

    story.append(
        Paragraph(
            "Brusselator: local gradients through a filtered source", styles["Title"]
        )
    )
    paragraph(
        "Three paired training batches compare raw and fixed grid-32 filtered endpoints at the same completed Align8_calls checkpoint. Each batch contains four distinct training ICs and one interior frame per IC. Eight-step reconstruction, source weights, sensor observations and native-loss draws are paired. No optimizer update or validation/test evaluation is performed."
    )
    story.append(
        Image(str(out / "gradient_cosines.png"), width=7.1 * inch, height=3.0 * inch)
    )
    paragraph(
        "Figure 1. Mean cosines over the three local probes. NA marks unavailable zero-gradient directions; a reduced available count is shown when necessary. Batch-level sign changes and all 216 matrix entries remain in the archive. These are local descent directions, not physical-reconstruction outcomes."
    )
    table(
        [["Objective", "Raw RMS norm", "Filtered RMS norm"]]
        + [
            [
                name,
                f"{summary['raw']['rms_norms'][name]:.5g}",
                f"{summary['filtered']['rms_norms'][name]:.5g}",
            ]
            for name in NAMES
        ],
        [2.3, 2.3, 2.3],
    )
    paragraph(
        "RMS-inactive objectives (threshold 1e-12): raw = "
        + (", ".join(summary["raw"]["inactive_objectives"]) or "none")
        + "; filtered = "
        + (", ".join(summary["filtered"]["inactive_objectives"]) or "none")
        + ". Exact sensor restoration and unchanged in-memory source weights passed the audit checks."
    )
    story.append(PageBreak())
    story.append(Paragraph("Combination activity and scope", styles["Title"]))
    paragraph(
        "Each family is scaled by its variant's three-batch RMS norm relative to Data, with the existing [1e-12, 1e12] scale bounds. A combination averages its scaled gradients. Cancellation is the combined norm divided by the mean separate norms. These diagnostic scales do not replace an optimizer calibration."
    )
    headers = [
        "Variant / group",
        "Rows",
        "Cancellation",
        "MSE cosine",
        "Data cosine",
        "PDE cosine",
    ]
    rows = [headers]

    def span(values):
        values = [value for value in values if value is not None]
        return "NA" if not values else f"{min(values):+.3f}, {max(values):+.3f}"

    for variant in ("raw", "filtered"):
        for group in ("A", "B", "C", "A+B", "A+C", "B+C", "A+B+C"):
            items = [
                item
                for item in summary["combinations"]
                if item["variant"] == variant
                and item["combination"] == group
                and item["available"]
            ]
            rows.append(
                [
                    f"{variant} / {group}",
                    f"{len(items)}/3",
                    span([item["cancellation_ratio"] for item in items]),
                    *[
                        span([item["cosines"][name] for item in items])
                        for name in ("MSE", "Data", "PDE")
                    ],
                ]
            )
    table(rows, [1.5, 0.4, 1.2, 1.2, 1.2, 1.2])
    paragraph(
        "Entries are minimum and maximum over available batch records, not uncertainty intervals. Unavailable family combinations and zero-norm directions remain explicit in all 42 exported records. A low cancellation ratio indicates local cancellation; a positive cosine does not establish useful training or held-out improvement."
    )
    paragraph(
        "Source provenance: Align8_calls spent all 5,500 updates and selected step 3,250 by validation MSE, with 23 checkpoint opportunities. This filtered-source direction was proposed after the completed sampler sensitivity results. The earlier raw Align32 trial still fails its three predeclared screens; this diagnostic neither changes that verdict nor promotes a source."
    )
    paragraph(
        "Information contract: A/B/C use paired dense training references and the archived auxiliary definitions. C uses hard forward topology with a straight-through gradient estimator; these probes are not a finite-difference validation of that estimator. PDE retains privileged paired temporal labels. The filter changes the endpoint while native retention stays on the original diffusion model."
    )
    paragraph(
        f"Verification: all {receipt['authenticated_inputs']} pinned inputs authenticate; training indices, frames, IDs and paired noise reconcile. All {receipt['available_combinations_independently_reconciled']} available combination records passed a separate matrix-arithmetic check. Gradients were computed once on CPU with two threads; no cross-device bitwise claim is made. Full dataset bytes were not rehashed by the collector. Runtime was {audit['seconds']:.1f} seconds, excluding the later collection/presentation."
    )
    paragraph(
        "Independent-source validation, authenticated filtered-source training integration, fair Data/PDE/coherence search, replication and separately locked fresh confirmation remain required. Local gradient activity cannot establish source competitiveness, combination benefit or unknown-PDE transfer."
    )

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(
            0.65 * inch, 0.35 * inch, "PhyCoFlow | Training-only local diagnostics"
        )
        canvas.drawRightString(7.85 * inch, 0.35 * inch, str(document.page))

    SimpleDocTemplate(
        str(out / "manuscript.pdf"),
        pagesize=(8.5 * inch, 11 * inch),
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.6 * inch,
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    receipt_out = {
        "collection_receipt_sha256": args.receipt_sha256,
        "confirmation_claim": False,
        "artifacts": {path.name: sha(path) for path in out.iterdir() if path.is_file()},
    }
    (out / "receipt.json").write_text(json.dumps(receipt_out, indent=2) + "\n")
    print(json.dumps({"output": str(out)}))


if __name__ == "__main__":
    main()
