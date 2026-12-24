"""Paired factorial analysis and an explicitly staged scientific supplement."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_canonical import aggregate, paired_ratio_interval
from canonical_benchmark import file_sha256, write_json
from scale_mechanism import mechanism_matrix
from scale_opd_report import cached_rows
from scale_report import Manuscript, savefig

METRICS = (
    "normalized_mse",
    "vorticity_relative_l2",
    "common64_vorticity_relative_l2",
    "divergence_rms",
    "pressure_poisson_rms",
    "energy_spectrum_relative_l1",
    "enstrophy_relative_error",
    "palinstrophy_relative_error",
    "energy_dissipation_absolute_error",
)
TITLES = (
    "MSE",
    "Vorticity",
    "Vorticity\ncommon64",
    "Divergence",
    "Pressure\ndefect",
    "Spectrum",
    "Enstrophy",
    "Palinstrophy",
    "Dissipation\nabs. error",
)


def factor_contrasts(rows, metric):
    matrix = {k: v for k, v in mechanism_matrix().items() if k != "power_only"}
    by_arm = defaultdict(list)
    for row in rows:
        if row["arm"] in matrix:
            by_arm[row["arm"]].append(row)
    if set(by_arm) != set(matrix):
        raise ValueError("factor contrasts require the complete factorial matrix")
    expected = None
    for block in by_arm.values():
        keys = {(r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in block}
        if len(keys) != len(block) or (expected is not None and keys != expected):
            raise ValueError("factor contrasts require complete, exactly paired observations")
        expected = keys
    result = {}
    for factor, high in (
        ("support", "full"),
        ("coherence", "complex"),
        ("power", True),
        ("bands", True),
    ):
        collapsed = [
            {**row, "arm": "high" if matrix[arm][factor] == high else "low"}
            for arm, block in by_arm.items()
            for row in block
        ]
        result[factor] = paired_ratio_interval(collapsed, "high", "low", metric)
    return result


def build_report(runs, output, *, profile="post_mechanism_v1"):
    runs, output = [Path(run) for run in runs], Path(output)
    if profile not in {"post_mechanism_v1", "post_mechanism_gn_v1"}:
        raise ValueError("report supports only the two declared mechanism profiles")
    if len(set(runs)) != len(runs) or not runs:
        raise ValueError("provide distinct nonempty run paths")
    matrix = mechanism_matrix()
    rows, provenance = [], []
    data_path = "post_mechanism_v1/Data/Data/best.pt"
    paths = {arm: f"{profile}/{arm}/B_fourier_w0.1/best.pt" for arm in matrix}
    paths["Data"] = data_path
    for run in runs:
        loaded = cached_rows(run, list(paths.values()), "validation")
        inverse = {path: arm for arm, path in paths.items()}
        rows.extend({**r, "arm": inverse[r["arm"]]} for r in loaded)
        provenance.append(
            {
                "run": str(run),
                "checkpoints": {name: file_sha256(run / path) for name, path in paths.items()},
            }
        )
    if len({row["seed"] for row in rows}) != len(runs):
        raise ValueError("source seed identities must be distinct")
    summaries = {metric: aggregate(rows, metric) for metric in METRICS}
    contrasts = {metric: factor_contrasts(rows, metric) for metric in METRICS}
    arms = list(matrix)
    changes = np.array(
        [[100 * (summaries[m][arm] / summaries[m]["Data"] - 1) for m in METRICS] for arm in arms]
    )
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 7.3), constrained_layout=True)
    im = ax.imshow(changes, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    ax.set_xticks(range(len(METRICS)), TITLES, rotation=35, ha="right")
    ax.set_yticks(range(len(arms)), arms)
    for i in range(len(arms)):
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
    ax.set_title("Spectral mechanism matrix: validation error changes versus current Data")
    fig.colorbar(im, ax=ax, label="Relative change (%) — negative is better", shrink=0.75)
    heat = savefig(fig, output, "mechanism_ablation")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3), constrained_layout=True)
    labels = {
        "support": "Full versus restricted support",
        "coherence": "Complex versus magnitude",
        "power": "Power matching on versus off",
        "bands": "Cross-band coupling on versus off",
    }
    for ax, factor in zip(axes.flat, labels):
        for index, metric in enumerate(METRICS):
            r = contrasts[metric][factor]
            mean, lo, hi = [100 * r[k] for k in ("relative_change", "low", "high")]
            ax.plot([lo, hi], [index, index], color="#117A8B")
            ax.plot(mean, index, "o", color="#117A8B", ms=4)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_yticks(range(len(METRICS)), [s.replace("\n", " ") for s in TITLES])
        ax.invert_yaxis()
        ax.set(title=labels[factor], xlabel="Mean factor-level error change (%)")
    factors = savefig(fig, output, "factor_contrasts")

    with (output / "validation_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "factor_contrasts.json", contrasts)
    write_json(output / "validation_summary.json", summaries)
    write_json(output / "provenance.json", {"profile": profile, "runs": provenance})
    source_dir = Path(__file__).parent
    write_json(
        output / "source_snapshot.json",
        {
            name: source_dir.joinpath(name).read_text()
            for name in (
                "spectral_mechanism.py",
                "scale_mechanism.py",
                "scale_mechanism_run.py",
                "scale_mechanism_calibrate.py",
                "scale_mechanism_report.py",
                "structure_controls.py",
                "scale_structure_evaluate.py",
                "scale_mechanism_repeats.py",
            )
        },
    )

    paper = Manuscript(output)
    paper.paragraph("What drives spectral-coherence refinement?", "TitlePaper")
    paper.paragraph("Kolmogorov Stage-I mechanism study — interim validation supplement")
    paper.paragraph(
        f"Evidence status: complete 16-cell factorial plus power-only control for {len(runs)} "
        "source seed(s), with 32 validation trajectories, three frames and two draws per arm/seed. "
        "This is development-set evidence, not fresh held-out confirmation. Later family, "
        "PDE-tuning, robustness and cross-canonical gates are not certified by this report."
    )
    paper.heading("1. Scientific question and controlled design")
    paper.paragraph(
        "The historical Fourier extension changed spectral support, phase information, explicit "
        "power matching and cross-band treatment at once. The new 2×2×2×2 matrix varies these "
        "four choices in a single periodic Fourier representation. It does not isolate a graph "
        "versus Fourier basis effect. A separate power-only arm and the exact historical-loss "
        "anchor expose whether cross-field coherence adds value beyond matching power."
    )
    paper.paragraph(
        "Restricted support retains |kx|,|ky|<16, excluding the mean; full support retains all "
        "nonzero modes of the 256×256 FFT. Same-mode discrepancies compare either complex "
        "normalized cross-spectra or their squared magnitudes. Log modal powers use a 10⁻¹² "
        "floor. Cross-band coupling compares squared normalized energy covariances in fixed "
        "radial bands [0,4), [4,12), [12,infinity). The raw objective is one half each of enabled "
        "power, same-mode and band discrepancies; disabling a term does not renormalize the sum."
    )
    paper.paragraph(
        (
            "This report uses the same frozen historical Fourier family scale for every factor cell. "
            "It measures fixed-coefficient effects; gradient-size differences are intentional and "
            "must be interpreted alongside the separate per-arm gradient-matched sensitivity check."
        )
        if profile == "post_mechanism_v1"
        else (
            "This report is the gradient-budget sensitivity matrix. Each arm's fixed scale is "
            "calibrated against retention gradients on the same three historical training batches. "
            "It must not be conflated with the fixed-coefficient factorial."
        )
    )
    paper.paragraph(
        "All children start from the same immutable source within a seed, use paired dense "
        "reference fields without PDE labels in the coherence loss, and receive 200 endpoint "
        "updates at lambda=0.1. Endpoint MSE plus 0.1 native diffusion loss is retained. "
        "Eight-step DDIM inference, observation samples and noise schedules are matched. "
        "Validation MSE selects steps 0/50/100/150/200; step-zero selections are no-ops."
    )
    paper.heading("2. All-arm physical trade-offs")
    paper.figure(
        heat,
        "Figure 1. Relative error changes versus the current Data rerun. "
        "Negative is better. Colors saturate at ±30%; numbers are not clipped. "
        "The common64 column evaluates both fields at the same low-frequency support. "
        "Correlated physical diagnostics are not independent confirmations.",
    )
    paper.table(
        ["Arm", "MSE", "Vorticity", "Enstrophy", "Selected step(s)"],
        [
            [
                arm,
                f"{summaries['normalized_mse'][arm]:.6f}",
                f"{summaries['vorticity_relative_l2'][arm]:.5f}",
                f"{summaries['enstrophy_relative_error'][arm]:.5f}",
                "/".join(
                    str(
                        next(r["selected_step"] for r in rows if r["arm"] == arm and r["seed"] == s)
                    )
                    for s in sorted({r["seed"] for r in rows})
                ),
            ]
            for arm in ["Data", *arms]
        ],
    )
    paper.heading("3. Prespecified factor contrasts")
    paper.figure(
        factors,
        "Figure 2. Each contrast averages the eight cells at each factor level, "
        "then compares their errors. Intervals are descriptive 95% paired seed/trajectory "
        "cluster bootstrap intervals; frames and draws are averaged within clusters. "
        "With one seed they do not capture training-seed variation. These development "
        "contrasts are not multiplicity-adjusted confirmatory superiority claims.",
    )
    for factor, label in labels.items():
        r = contrasts["vorticity_relative_l2"][factor]
        paper.paragraph(
            f"{label}: full-grid vorticity-error change "
            f"{100 * r['relative_change']:+.3f}% "
            f"[{100 * r['low']:+.3f}%, {100 * r['high']:+.3f}%]."
        )
    anchor, power_only = "full_complex_p1_b0", "power_only"
    r = paired_ratio_interval(rows, anchor, power_only, "vorticity_relative_l2")
    design = (
        "This comparison holds the calibrated power coefficient fixed and adds the complex term. "
        if profile == "post_mechanism_v1"
        else "Each arm has its own training-only calibration scale. The raw power coefficient "
        "is the same, but the effective calibrated power coefficients are not held fixed. "
    )
    paper.paragraph(
        f"Historical-form complex-plus-power anchor versus power-only: vorticity change "
        f"{100 * r['relative_change']:+.3f}% [{100 * r['low']:+.3f}%, {100 * r['high']:+.3f}%]. "
        + design
        + "An effect near numerical-repeat variability is not established evidence of a phase mechanism."
    )
    paper.heading("4. Reproducibility and remaining gates")
    repeat_sources = [
        str(run.name)
        for run in runs
        if (run / "post_mechanism_repeat_v1/validation_rows.json").exists()
    ]
    repeat_status = (
        "Additional same-source/same-seed engineering repetitions and their validation rows "
        "are available for " + ", ".join(repeat_sources) + ". See the separate numerical audit. "
        if repeat_sources
        else "Same-source numerical repetitions remain pending for this cohort. "
    )
    paper.paragraph(
        "CPU loss/gradient and optimizer-path tests reproduce the historical anchor exactly; "
        "the full GPU historical Data/anchor reruns are not bitwise identical. Their selected "
        "validation MSE differs by less than 0.001%. Current Data is therefore the primary "
        "denominator. "
        + repeat_status
        + "Those repetitions do not count as independent training seeds."
    )
    paper.paragraph(
        "The small-ensemble statistics, the distinction between artifact suppression and "
        "correct structure localization, and enstrophy/dissipation trade-offs remain material. "
        "Smoothing controls and independently defined signed-vorticity overlap diagnostics are "
        "implemented separately. A/B/C contribution, matched PDE search, fresh confirmation "
        "trajectories, sensor/noise/Reynolds robustness, and the conditional Brusselator/KS "
        "extension remain stages of the active goal, not results implied by this supplement."
    )
    paper.finish()
    (output / "README.md").write_text(
        "# Stage-I spectral mechanism results\n\n"
        f"Profile: `{profile}`; source seeds: {sorted({r['seed'] for r in rows})}.\n\n"
        "Development/validation evidence only. See manuscript.pdf and manuscript.md. "
        "The overall scientific-validation goal remains incomplete.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="post_mechanism_v1")
    build_report(**vars(parser.parse_args()))
