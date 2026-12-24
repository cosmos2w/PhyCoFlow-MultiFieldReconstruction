"""Render only authenticated, completed KS residual validation cohorts."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from analyze import ENDPOINTS, METRICS, load_trial, sha


def render(result, out, *, engineering=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    if out.exists():
        raise FileExistsError("preserve existing reports")
    out.mkdir(parents=True)
    a = result["analysis"]
    prefix = "ENGINEERING FIXTURE — NOT SCIENTIFIC RESULTS. " if engineering else ""
    outcome = "passes" if a["development_screen"]["passed"] else "fails"
    title = prefix + "KS residual source: validation pilot"
    conclusion = f"Base {outcome} the recorded development screen: MSE and derivative-composite error must each be at most 1.05 times observation-only Fourier/cubic interpolation."
    caveat = "One selected source seed; validation data were used for checkpoint selection. This is a development heuristic, not confirmation or post-training evidence. Native and Base are both retained. Other physical trade-offs remain relevant even if the screen passes."
    figure, axes = plt.subplots(1, 2, figsize=(8, 2.7), constrained_layout=True)
    for ax, metric, label in zip(
        axes, ENDPOINTS, ("Normalized MSE", "Derivative composite")
    ):
        values = [a["comparisons"][arm][metric]["ratio"] for arm in ("Native", "Base")]
        if all(v is not None for v in values):
            ax.bar(["Native", "Base"], values, color=["#697D91", "#187B80"])
            ax.axhline(1, color="#555555", lw=1, label="Interpolation")
            ax.axhline(
                1.05, color="#AC613A", linestyle="--", lw=1, label="Screen limit"
            )
            ax.set_ylabel("Ratio of cohort means")
        else:
            ax.text(
                0.5,
                0.5,
                "Zero control mean: ratio undefined",
                ha="center",
                transform=ax.transAxes,
            )
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(out / "screen.png", dpi=180)
    figure.savefig(out / "screen.pdf")
    plt.close(figure)
    styles = getSampleStyleSheet()
    styles["Normal"].fontSize = 9
    styles["Normal"].leading = 13
    story = []
    md = ["# " + title, conclusion, caveat]

    def paragraph(s, style="Normal"):
        story.append(Paragraph(s, styles[style]))
        story.append(Spacer(1, 8))

    def table(rows, widths):
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DFE9ED")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey),
                ]
            )
        )
        story.append(t)

    paragraph(title, "Title")
    paragraph(conclusion)
    paragraph(caveat)
    story.append(Image(str(out / "screen.png"), width=492, height=166))
    paragraph(
        "The derivative composite averages relative temporal-derivative and curvature squared errors on full 401-by-256 trajectories. All 32 validation ICs and two draws are required; draws are averaged within IC before aggregation. Interpolation is deterministic despite repeated evaluation rows."
    )
    paragraph(
        "Checkpoint selection follows validation MSE, including raw/EMA candidates and step zero. Eight DDIM denoiser calls per generated trajectory; two draws use 16 calls per IC. Interpolation uses zero denoiser calls and still has computational cost. Inference latency is unmeasured."
    )
    cost_rows = [["Phase", "Spent updates", "Selected", "No-op", "Recorded seconds"]]
    for phase, c in result["completed"].items():
        cost_rows.append(
            [
                phase,
                c["steps"],
                c["selected_step"],
                str(c["noop"]),
                f"{c['seconds']:.1f}",
            ]
        )
    table(cost_rows, [90, 95, 70, 70, 167])
    paragraph(
        "Recorded phase timers include in-loop validation/checkpoint work; they exclude initial setup, final evaluation, calibration and unsaved interrupted work. They are neither full source costs nor GPU-hours. A selected no-op retains its spent updates."
    )
    story.append(PageBreak())
    paragraph("Full native-grid diagnostics", "Heading1")
    paragraph(
        prefix
        + "Lower error is preferable. Target residual/balance rows describe numerical reference floors, not method improvement. No physics endpoint was used to reselect checkpoints."
    )
    rows = [["Metric", "Interpolation", "Native", "Base"]]
    csv_rows = []
    for m in METRICS:
        vals = [a["means"][arm][m] for arm in ("Interpolation", "Native", "Base")]
        rows.append([m.replace("_", " "), *[f"{v:.5g}" for v in vals]])
        csv_rows.append([m, *vals])
    table(rows, [246, 82, 82, 82])
    paragraph("Descriptive paired uncertainty", "Heading2")
    for metric in ENDPOINTS:
        c = a["comparisons"]["Base"][metric]
        lo, hi = c["difference_ci95"]
        paragraph(
            f"{metric.replace('_', ' ')}: Base minus interpolation = {c['difference']:.6g}; paired IC-bootstrap 95% interval [{lo:.6g}, {hi:.6g}]."
        )
    paragraph(
        "Bootstrap: 10,000 resamples, seed 20260907. These intervals condition on one selected source and do not account for checkpoint-selection uncertainty or independent source variability. The screen uses cohort means; intervals do not create an additional pass criterion."
    )
    paragraph(
        "Sensor restoration is enforced by the residual adapter and covered by engineering tests; these metric JSON files do not contain a separate measured observation-error column. Raw per-IC/draw inputs, all metric differences/intervals and identities accompany this report."
    )
    SimpleDocTemplate(
        str(out / "manuscript.pdf"),
        pagesize=(612, 792),
        leftMargin=60,
        rightMargin=60,
        topMargin=40,
        bottomMargin=40,
    ).build(story)
    with (out / "metrics.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "Interpolation", "Native", "Base"])
        writer.writerows(csv_rows)
    md.extend(["| Metric | Interpolation | Native | Base |", "|---|---:|---:|---:|"])
    md.extend("| " + " | ".join(map(str, row)) + " |" for row in csv_rows)
    (out / "manuscript.md").write_text(
        "\n\n".join(md[:3]) + "\n\n" + "\n".join(md[3:]) + "\n"
    )
    (out / "analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    receipt = {
        "engineering_only": engineering,
        "confirmation_claim": False,
        "visual_inspection": "pending",
        "artifacts": {p.name: sha(p) for p in out.iterdir() if p.is_file()},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--lock-sha256", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if sha(args.lock) != args.lock_sha256:
        raise ValueError("report lock checksum mismatch")
    lock = json.loads(args.lock.read_text())
    result = load_trial(lock)
    result["report_lock_sha256"] = args.lock_sha256
    render(result, args.output)
    archive = args.output / "inputs"
    archive.mkdir()
    for path, digest in result["inputs"].items():
        # Retain metadata/code; large checkpoints and datasets remain at authenticated paths.
        if Path(path).suffix not in {".h5", ".pt"}:
            target = archive / (digest + Path(path).suffix)
            shutil.copyfile(path, target)
            if sha(target) != digest:
                raise ValueError("input changed during archival")
    shutil.copyfile(args.lock, args.output / "lock.json")
    implementation = args.output / "report-code"
    implementation.mkdir()
    for name in ("analyze.py", "report.py"):
        shutil.copyfile(Path(__file__).with_name(name), implementation / name)
    receipt_path = args.output / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["collection_complete"] = True
    receipt["artifacts"] = {
        str(p.relative_to(args.output)): sha(p)
        for p in args.output.rglob("*")
        if p.is_file() and p != receipt_path
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "development_screen": result["analysis"]["development_screen"],
            }
        )
    )


if __name__ == "__main__":
    main()
