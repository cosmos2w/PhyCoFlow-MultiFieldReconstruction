"""Render the package addendum from both original validation reports."""
import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parent
matched = root / "matched_post_training"
with (matched / "candidates.csv").open() as source:
    rows = list(csv.DictReader(source))
assert len(rows) == 49 and sum(int(r["spent_updates"]) for r in rows) == 14700
coherence = [r for r in rows if r["strategy"] == "coherence"]
assert len(coherence) == 21 and all(int(r["selected_step"]) == 0 for r in coherence)
pdf = Canvas(str(root / "Brusselator_addendum.pdf"), pagesize=(612, 792), invariant=1)
pdf.setTitle("PhyCoFlow | Filtered Brusselator validation")
ink, accent, muted = "#132D40", "#006B6C", "#405969"


def line(x, y, s, size=10.5, color=ink, bold=False, right=False):
    pdf.setFillColor(HexColor(color))
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    assert pdf.stringWidth(s) <= (x - 40 if right else 572 - x), s
    (pdf.drawRightString if right else pdf.drawString)(x, y, s)


def table(y, folder, pairs):
    result = json.loads((root / folder / "analysis.json").read_text())["analysis"]
    pdf.setFillColor(HexColor("#E3F1F0"))
    pdf.rect(40, y - 6, 532, 21, fill=1, stroke=0)
    line(46, y, "Comparison", 9, accent, True)
    line(359, y, "MSE change (%)", 9, accent, True, True)
    line(566, y, "v-gradient error change (%)", 9, accent, True, True)
    for i, (label, key) in enumerate(pairs, 1):
        line(46, y - 21 * i, label, 10)
        for x, metric in [(359, "normalized_mse"), (566, "v_gradient_error")]:
            effect = result["contrasts"][key][metric]
            mid = effect["relative_change_percent"]
            low, high = effect.get("relative_ci95_percent") or effect["relative_change_ci95_percent"]
            line(x, y - 21 * i, f"{mid:+.2f}  [{low:+.2f}, {high:+.2f}]", 10, right=True)


line(40, 749, "PHYCOFLOW     /     ADDENDUM TO V2                                      VALIDATION     /     8 SEP 2026", 9, accent, True)
line(40, 710, "Filtered Brusselator results", 25, ink, True)
line(40, 684, "The filtered model reduced MSE across four sources. The change in physical error remains uncertain.")
line(40, 669, "On source 142, all 21 coherence candidates kept the starting checkpoint.")
line(40, 632, "01    Filtered source replication", 14, accent, True)
line(40, 612, "For sources 143 to 146, each comparison applied the same filter to both models. Both MSE intervals")
line(40, 597, "favor the aligned model, while both intervals for the unobserved field's gradient include zero.")
table(564, "source_replication", [
    ("Aligned vs frozen", "Filtered8 versus Frozen8+Filter"),
    ("Aligned vs archived Data", "Filtered8 versus ArchivedData+Filter"),
])
line(40, 489, "02    Matched post-training on source 142", 14, accent, True)
line(40, 469, "Each of 49 candidates completed 300 updates. Validation MSE selected the checkpoint for each run.")
line(40, 454, "The selected coherence model tied the frozen baseline and the same-rate Data control exactly.")
table(422, "matched_post_training", [
    ("Coherence vs best Data", "Coherence strategy versus Data strategy"),
    ("Coherence vs selected PDE", "Coherence strategy versus PDE strategy"),
    ("Selected PDE vs best Data", "PDE strategy versus Data strategy"),
])
pdf.drawImage(str(matched / "physical-effects.png"), 98, 112, width=416, height=229,
              preserveAspectRatio=True, mask="auto")
line(40, 92, "Negative changes favor the first method. Brackets and bars show nominal 95% bootstrap intervals.", 9, muted)
line(40, 79, "The first study resamples sources and initial conditions. The second resamples 32 initial conditions", 9, muted)
line(40, 66, "and excludes source and selection uncertainty. PDE used paired time derivatives. Both studies use validation data.", 9, muted)
line(40, 36, "SAVED RESULTS     /     JOBS 18158333 AND 18186395", 8, accent, True)
line(572, 36, "SUPPLEMENT     1 / 1", 8, accent, True, True)
pdf.save()
