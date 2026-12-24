"""Validation-only filtering controls with explicit observation-contract distinctions."""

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
from scale_report import Manuscript, savefig

DATA = "post_mechanism_v1/Data/Data/best.pt"
TRAINED = {
    "B_F anchor": "post_mechanism_v1/full_complex_p1_b0/B_fourier_w0.1/best.pt",
    "Power only": "post_mechanism_v1/power_only/B_fourier_w0.1/best.pt",
    "PDE": "post_v1/PDE_w1/best.pt",
    "ABC_F": "post_fourier_v1/ABC_fourier_w0.1/best.pt",
    "Original B": "post_v1/B_w0.1/best.pt",
}


def select_smoothing_controls(rows, *, data_arm="post_mechanism_v1/Data/Data/best.pt"):
    for row in rows:
        if (row["control"] == "identity" or row["control"].endswith("_clamped")) and row[
            "observation_rms_model_units"
        ] > 1e-12:
            raise ValueError("observation-preserving control violates its measurement contract")
    renamed = [{**r, "arm": r["arm"] + "::" + r["control"]} for r in rows]
    mse = aggregate(renamed, "normalized_mse")
    vort = aggregate(renamed, "vorticity_relative_l2")
    if data_arm + "::identity" not in mse:
        raise ValueError("matched Data identity control is required")
    maximum_mse = 1.05 * mse[data_arm + "::identity"]
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        result[arm] = {}
        controls = {r["control"] for r in rows if r["arm"] == arm}
        for mode in ("free", "clamped"):
            eligible = [
                c
                for c in controls
                if (c == "identity" or c.endswith("_" + mode))
                and mse[arm + "::" + c] <= maximum_mse
            ]
            result[arm][mode] = (
                min(eligible, key=lambda c: (vort[arm + "::" + c], c)) if eligible else None
            )
    return result


def build_report(run, output):
    run, output = Path(run), Path(output)
    loaded, records, common_keys = [], [], None
    for arm, smooth in [
        ("Base/best.pt", True),
        (DATA, True),
        *[(p, False) for p in TRAINED.values()],
    ]:
        path = (
            run
            / "structure_evaluation"
            / f"{arm.replace('/', '_')}_validation_smooth{int(smooth)}.json"
        )
        record = json.loads(path.read_text())
        identity = record["identity"]
        if (
            identity["checkpoint_hash"] != file_sha256(run / arm)
            or identity["split"] != "validation"
        ):
            raise ValueError("stale structure evaluation")
        for name, digest in identity["source_files"].items():
            if file_sha256(Path(__file__).with_name(name)) != digest:
                raise ValueError("structure operator provenance changed")
        rows = record["rows"]
        controls = {r["control"] for r in rows}
        if controls != {c[0] for c in identity["controls"]}:
            raise ValueError("incomplete smoothing controls")
        for control in controls:
            block = [r for r in rows if r["control"] == control]
            keys = {(r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in block}
            if (
                len(keys) != 192
                or len(block) != 192
                or (common_keys is not None and keys != common_keys)
            ):
                raise ValueError(
                    "structure comparison must contain exactly paired complete observations"
                )
            common_keys = keys
        loaded.extend(rows)
        records.append({"path": str(path), "sha256": file_sha256(path), "identity": identity})
    filter_rows = [r for r in loaded if r["arm"] in {"Base/best.pt", DATA}]
    selection = select_smoothing_controls(filter_rows)
    rows = [{**r, "arm": r["arm"] + "::" + r["control"]} for r in loaded]
    metrics = (
        "normalized_mse",
        "vorticity_relative_l2",
        "divergence_rms",
        "pressure_poisson_rms",
        "enstrophy_relative_error",
        "vortex_overlap_error_1sigma",
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
        "observation_rms_model_units",
    )
    titles = (
        "MSE",
        "Vorticity",
        "Divergence",
        "Pressure defect",
        "Enstrophy",
        "Overlap 1σ",
        "Overlap 2σ",
        "Tail contribution",
        "Sensor RMS",
    )
    summary = {m: aggregate(rows, m) for m in metrics}
    selected = {}
    for label, arm in (("Base", "Base/best.pt"), ("Data", DATA)):
        selected[label] = arm + "::identity"
        for mode in ("free", "clamped"):
            c = selection[arm][mode]
            if c is not None:
                selected[f"{label} {c}"] = arm + "::" + c
    selected.update({label: arm + "::identity" for label, arm in TRAINED.items()})
    output.mkdir(parents=True, exist_ok=True)
    reference = DATA + "::identity"
    comparisons = {}
    candidate = TRAINED["B_F anchor"] + "::identity"
    for name, ref in (
        ("Data", reference),
        ("Data_clamped", DATA + "::" + selection[DATA]["clamped"]),
    ):
        comparisons[name] = {
            m: paired_ratio_interval(rows, candidate, ref, m) for m in metrics[:-1]
        }
    matrix = np.array(
        [
            [100 * (summary[m][arm] / summary[m][reference] - 1) for m in metrics[:-1]]
            for arm in selected.values()
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-50, vmax=50, aspect="auto")
    ax.set_xticks(range(len(metrics) - 1), titles[:-1], rotation=35, ha="right")
    ax.set_yticks(range(len(selected)), list(selected))
    for i in range(len(selected)):
        for j in range(len(metrics) - 1):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(matrix[i, j]) > 35 else "black",
            )
    ax.set_title("Smoothing and trained methods: validation error change versus Data")
    fig.colorbar(im, ax=ax, label="Relative change (%) — negative is better")
    heat = savefig(fig, output, "smoothing_vs_training")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), constrained_layout=True)
    for label, arm, color in (("Base", "Base/best.pt", "#117A8B"), ("Data", DATA, "#CA6702")):
        for mode, style in (("free", "--"), ("clamped", "-")):
            for ax, metric in zip(
                axes,
                (
                    "vorticity_relative_l2",
                    "enstrophy_relative_error",
                    "observation_rms_model_units",
                ),
            ):
                ax.plot(
                    (8, 16, 32, 64),
                    [summary[metric][arm + f"::lp{c}_{mode}"] for c in (8, 16, 32, 64)],
                    style + "o",
                    color=color,
                    label=f"{label} {mode}",
                    ms=4,
                )
                ax.set_xscale("log", base=2)
                ax.set(xlabel="Axis cutoff", ylabel=metric.replace("_", " "))
    axes[0].legend(fontsize=7)
    curves = savefig(fig, output, "filter_tradeoffs")
    with (output / "validation_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output / "selection.json",
        {
            "selection": selection,
            "rule": "validation minimum vorticity within 5% of Data MSE; free/clamped separate",
        },
    )
    write_json(output / "comparisons.json", comparisons)
    write_json(output / "summary.json", summary)
    write_json(output / "provenance.json", records)
    paper = Manuscript(output)
    paper.paragraph("Physical refinement or spectral cleanup?", "TitlePaper")
    paper.paragraph("Kolmogorov smoothing and spatial-structure controls — primary validation only")
    paper.paragraph(
        "This supplement evaluates a cheap alternative to post-training: low-pass filtering of "
        "the frozen Base or matched Data continuation. Each sharp Fourier cutoff is tested both "
        "freely and with exact observed values restored afterward. The latter preserves the "
        "original observation contract; the former does not. Selection uses only validation "
        "vorticity under the same 5% MSE guardrail, separately for these two classes."
    )
    paper.heading("1. Complete controlled comparison")
    paper.figure(
        heat,
        "Figure 1. Selected free/clamped filters and unfiltered trained models. "
        "Negative error changes are favorable. Free filters change measured values and "
        "must not be interpreted as equivalent observation-consistent reconstructions. "
        "All rows use the same source seed 142 and 192 validation predictions.",
    )
    paper.figure(
        curves,
        "Figure 2. All four filter cutoffs. Restoring sensor values can reintroduce "
        "small-scale defects. Lower derivative error does not guarantee better integral "
        "statistics. These are inference-only transformations, not additional model training.",
    )
    paper.table(
        ["Method", "Vorticity", "Enstrophy", "Overlap 2σ", "Sensor RMS"],
        [
            [
                label,
                *[
                    f"{summary[m][arm]:.5f}"
                    for m in (
                        "vorticity_relative_l2",
                        "enstrophy_relative_error",
                        "vortex_overlap_error_2sigma",
                        "observation_rms_model_units",
                    )
                ],
            ]
            for label, arm in selected.items()
        ],
    )
    paper.heading("2. What post-training adds beyond the control")
    for name, values in comparisons.items():
        for metric in (
            "vorticity_relative_l2",
            "enstrophy_relative_error",
            "vortex_overlap_error_2sigma",
        ):
            r = values[metric]
            paper.paragraph(
                f"B_F anchor versus {name}, {metric}: "
                f"{100 * r['relative_change']:+.2f}% "
                f"[{100 * r['low']:+.2f}%, {100 * r['high']:+.2f}%]."
            )
    paper.paragraph(
        "Intervals are descriptive paired trajectory bootstrap intervals for a single source "
        "seed. They do not quantify between-training-seed uncertainty and are not fresh-test "
        "confirmation or multiplicity-adjusted superiority tests. All filter candidates are "
        "retained in the CSV; model rows are not chosen using these newly inspected metrics."
    )
    paper.heading("3. Independent spatial diagnostics and limits")
    paper.paragraph(
        "Signed vorticity-excursion overlap compares positive and negative spatial sets at "
        "thresholds of one and two training-only vorticity RMS. Error is one minus intersection "
        "over union, with zero for two empty sets. The tail contribution is the vorticity error "
        "in reference-defined two-RMS tail regions divided by total reference vorticity energy, "
        "then square-rooted; it is not conditional-tail RMSE. Thresholds were fixed before "
        "these evaluations. Low-pass common64 versions and reference-tail fractions are in the CSV."
    )
    paper.paragraph(
        "The purpose is to distinguish trained physical refinement from removal of small-scale "
        "artifacts and to retain competing trade-offs. Success against unfiltered Data alone "
        "does not establish that post-training is the best available refinement. Conversely, "
        "a free filter cannot establish superiority under the exact-observation contract. "
        "Gradient-matched mechanism tests, multiple seeds, fresh confirmation and robustness "
        "remain necessary before the canonical gate and subsequent systems are declared complete."
    )
    paper.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    build_report(**vars(parser.parse_args()))
