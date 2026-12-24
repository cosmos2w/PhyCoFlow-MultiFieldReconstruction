"""Render the two published Round 12 epoch-2000 tables, without model evaluation."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
# R12 epoch-2000 VALIDATION100 tables at main 2a12c803, ten-block intervals.
SOURCE = HERE / "validation_tradeoffs.csv"
CHECKPOINTS = (
    "FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12",
    "Senseiver_Progressive100_MemberMSE03_BaseShape_R12",
)
PANEL_MEASURES = (
    ("CH4", "CO", "T", "U_1", "p"),
    ("State", "Complete expanded Scale", "PH", "Event task", "Regional task"),
)


def main():
    with SOURCE.open(newline="") as stream:
        estimates = {
            (row["checkpoint"], row["measure"]): tuple(
                float(row[key]) for key in ("estimate", "ten_block_low", "ten_block_high")
            )
            for row in csv.DictReader(stream)
        }

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    fig.subplots_adjust(left=0.08, bottom=0.19, right=0.98, top=0.72, wspace=0.48)
    style = [("#255d82", "o", -0.14), ("#a85d1a", "D", 0.14)]
    for checkpoint, (color, marker, offset) in zip(CHECKPOINTS, style):
        for ax, measures in zip(axes, PANEL_MEASURES):
            for i, measure in enumerate(measures):
                v, lo, hi = estimates[checkpoint, measure]
                ax.errorbar(
                    v,
                    i + offset,
                    xerr=[[v - lo], [hi - v]],
                    fmt=marker,
                    ms=5.4,
                    lw=1.4,
                    capsize=2.3,
                    color=color,
                    zorder=3,
                )
    panels = [
        (
            "Native field retention",
            ["CH₄", "CO", "T", "U₁", "p"],
            "Pooled-member RMSE / own SOURCE",
            1,
            (0.947, 1.105),
            0.05,
        ),
        (
            "Observer and task scores",
            ["State", "Complete Scale", "Shape (PH)", "Event area", "Regional covariance"],
            "Child − own SOURCE (frozen units of each score)",
            0,
            (-2, 1),
            0.5,
        ),
    ]
    for ax, (title, labels, xlabel, null, domain, tick) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set_yticks(range(5), labels)
        ax.set_ylim(4.53, -0.53)
        ax.set_xlim(domain)
        ax.xaxis.set_major_locator(MultipleLocator(tick))
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.axvline(null, color="#555555", lw=1)
        ax.grid(axis="x", color="#e2e5e8", lw=0.6)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#858585")
    axes[0].axvline(1.05, ls="--", color="#525252", lw=1.3)
    legend = [
        Line2D([], [], marker=marker, color=color, ls="", label=label)
        for (color, marker, _), label in zip(style, ["FFM (4 members)", "Senseiver (1 member)"])
    ]
    legend.append(Line2D([], [], ls="--", color="#525252", label="Field point limit (1.05)"))
    fig.legend(handles=legend, loc="upper center", frameon=False, ncol=3)
    for suffix in ("png", "pdf"):
        fig.savefig(HERE / f"02_validation_tradeoffs.{suffix}", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
