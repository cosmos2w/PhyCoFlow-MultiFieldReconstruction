"""Frozen validation choices and a separate Figure 4 distillation comparison."""

from __future__ import annotations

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
from scale_opd import ROUTES, TEACHERS
from scale_report import Manuscript, savefig

PROFILE = "post_opd_gkd_v1"
ORDER = ("Base", "Data", "PDE", "A", "B", "C", "B_fourier", "AB", "AC", "BC", "ABC", "ABC_fourier")
METRICS = (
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
TITLES = (
    "MSE",
    "Vorticity",
    "Divergence",
    "Pressure defect",
    "Spectrum",
    "Enstrophy",
    "Palinstrophy",
    "S2 x",
    "S4 y",
)


def direct_path(arm):
    if arm in TEACHERS:
        return TEACHERS[arm]
    prefix = "post_fourier_v1" if arm == "ABC_fourier" else "post_v1"
    return f"{prefix}/{arm}_w0.1/best.pt"


def opd_path(arm):
    return f"{PROFILE}/{arm}/best.pt"


def cached_rows(run, names, split):
    """Require matching complete checkpoints and a full paired evaluation grid."""
    rows = []
    cfg = json.loads((run / "resolved_config.json").read_text())
    for name in names:
        if not (run / Path(name).parent / "complete.json").exists():
            raise ValueError(f"incomplete checkpoint: {run / name}")
        cache = run / "static_evaluation" / f"{name.replace('/', '_')}_{split}_s8_f3_d2.json"
        record = json.loads(cache.read_text())
        identity = record["identity"]
        if identity["checkpoint_sha256"] != file_sha256(run / name):
            raise ValueError(f"stale checkpoint metrics: {name}")
        if identity["config_hash"] != cfg["config_hash"] or identity["split"] != split:
            raise ValueError("evaluation identity mismatch")
        block = record["rows"]
        keys = {(r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in block}
        if len(keys) != 192 or len(block) != 192 or {r["arm"] for r in block} != {name}:
            raise ValueError("expected 32 trajectories x 3 frames x 2 draws")
        rows.extend(block)
    expected = None
    for name in names:
        keys = {
            (r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in rows if r["arm"] == name
        }
        if expected is not None and keys != expected:
            raise ValueError("comparison is not exactly paired")
        expected = keys
    return rows


def select_candidates(rows):
    mse = aggregate(rows, "normalized_mse")
    vort = aggregate(rows, "vorticity_relative_l2")
    eligible = {
        arm.split("/")[1]: arm
        for arm in mse
        if arm.startswith(PROFILE + "/")
        and mse[arm] <= 1.05 * mse["post_v1/Data/best.pt"]
        and {r["selected_step"] for r in rows if r["arm"] == arm} != {0}
    }
    result = {}
    for category, names in (
        ("single", ("A", "B", "C", "B_fourier")),
        ("combination", ("AB", "AC", "BC", "ABC", "ABC_fourier")),
    ):
        choices = sorted(set(names) & eligible.keys())
        result[category] = min(choices, key=lambda name: vort[eligible[name]]) if choices else None
    result["rule"] = "lowest validation vorticity among non-noop students within 5% of Data MSE"
    result["eligible"] = sorted(eligible)
    return result


def freeze_selection(run):
    names = ["post_v1/Data/best.pt", *map(opd_path, ORDER)]
    rows = cached_rows(run, names, "validation")
    result = select_candidates(rows)
    result["checkpoint_hashes"] = {name: file_sha256(run / name) for name in names}
    result["test_reuse_caveat"] = (
        "follow-up on previously used test corpus; no test-based selection"
    )
    destination = run / PROFILE / "selection.json"
    if destination.exists() and json.loads(destination.read_text()) != result:
        raise ValueError("OPD validation selection is frozen")
    write_json(destination, result)
    return result


def display(arm):
    return arm.replace("_fourier", "_F*")


def heatmap(rows, output):
    means = {metric: aggregate(rows, metric) for metric in METRICS}
    arrays = [
        np.array(
            [
                [100 * (means[m][fn(a)] / means[m][TEACHERS["Data"]] - 1) for m in METRICS]
                for a in ORDER
            ]
        )
        for fn in (direct_path, opd_path)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.0), constrained_layout=True)
    for ax, array, fn, title in zip(
        axes,
        arrays,
        (direct_path, opd_path),
        ("(a) Existing endpoint-loss post-training", "(b) On-policy direct-KL distillation"),
    ):
        mesh = ax.imshow(array, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
        ax.set_xticks(range(9), TITLES, rotation=40, ha="right", fontsize=9)
        ax.set_yticks(
            range(len(ORDER)),
            [
                display(a)
                + (" †" if {r["selected_step"] for r in rows if r["arm"] == fn(a)} == {0} else "")
                for a in ORDER
            ],
        )
        ax.set_title(title, fontsize=13)
        for i in range(len(ORDER)):
            for j in range(9):
                ax.text(
                    j,
                    i,
                    f"{array[i, j]:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(array[i, j]) > 20 else "black",
                )
    fig.colorbar(mesh, ax=axes, shrink=0.7, label="Error change vs existing Data continuation (%)")
    first = savefig(fig, output, "figure4_opd_comparison")
    panels = []
    for array, fn, suffix, title in zip(
        arrays,
        (direct_path, opd_path),
        ("a_direct", "b_opd"),
        ("(a) Existing endpoint-loss post-training", "(b) On-policy direct-KL distillation"),
    ):
        fig, ax = plt.subplots(figsize=(8.8, 5.8), constrained_layout=True)
        mesh = ax.imshow(array, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
        ax.set_xticks(range(9), TITLES, rotation=35, ha="right", fontsize=10)
        ax.set_yticks(
            range(len(ORDER)),
            [
                display(a)
                + (" †" if {r["selected_step"] for r in rows if r["arm"] == fn(a)} == {0} else "")
                for a in ORDER
            ],
        )
        ax.set_title(title)
        for i in range(len(ORDER)):
            for j in range(9):
                ax.text(
                    j,
                    i,
                    f"{array[i, j]:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if abs(array[i, j]) > 20 else "black",
                )
        fig.colorbar(mesh, ax=ax, shrink=0.8, label="Error change vs Data (%)")
        panels.append(savefig(fig, output, "figure4_" + suffix))
    differences = np.array(
        [
            [100 * (means[m][opd_path(a)] / means[m][direct_path(a)] - 1) for m in METRICS]
            for a in ORDER
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 6.3), constrained_layout=True)
    mesh = ax.imshow(differences, cmap="RdBu_r", vmin=-10, vmax=10, aspect="auto")
    ax.set_xticks(range(9), TITLES, rotation=35, ha="right")
    ax.set_yticks(range(len(ORDER)), list(map(display, ORDER)))
    for i in range(len(ORDER)):
        for j in range(9):
            ax.text(
                j,
                i,
                f"{differences[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(differences[i, j]) > 7 else "black",
            )
    ax.set_title("Direct comparison: OPD error / matched endpoint-loss error − 1")
    fig.colorbar(mesh, ax=ax, label="Error change (%) — negative favors OPD")
    second = savefig(fig, output, "figure4_opd_minus_direct")
    return first, second, *panels


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_interval_figure(intervals, arms, output):
    arms = [a for a in arms if a not in ("Data", "PDE")]
    if not arms:
        return None
    fig, axes = plt.subplots(
        1, len(arms), figsize=(5.25 * len(arms), 5.5), constrained_layout=True, squeeze=False
    )
    for ax, arm in zip(axes[0], arms):
        records = [
            next(
                r
                for r in intervals
                if r["arm"] == arm and r["reference"] == direct_path(arm) and r["metric"] == m
            )
            for m in METRICS
        ]
        point = np.array([r["relative_change"] for r in records]) * 100
        low = np.array([r["low"] for r in records]) * 100
        high = np.array([r["high"] for r in records]) * 100
        # Plot CI segments separately: percentile intervals need not contain the point estimate.
        ax.hlines(np.arange(9), low, high, color="#117A8B", lw=2)
        ax.plot(point, np.arange(9), "o", color="#117A8B", ms=5)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.set_yticks(range(9), TITLES, fontsize=12)
        ax.invert_yaxis()
        ax.set(
            title=f"{display(arm)}: OPD vs endpoint training",
            xlabel="Test error change (%) — negative favors OPD",
        )
        ax.tick_params(axis="x", labelsize=11)
        ax.grid(axis="x", alpha=0.15)
    return savefig(fig, output, "opd_test_physics_intervals")


def training_figure(run, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for arm in ("Data", "PDE", "B_fourier", "ABC", "ABC_fourier"):
        rows = json.loads((run / PROFILE / arm / "history.json").read_text())
        val = [r for r in rows if "validation_mse" in r]
        axes[0].plot(
            [r["step"] for r in val], [r["validation_mse"] for r in val], "o-", label=display(arm)
        )
        axes[1].semilogy(
            [r["step"] for r in rows], [max(r["teacher_kl"], 1e-12) for r in rows], alpha=0.7
        )
    axes[0].set(
        xlabel="Student optimizer updates",
        ylabel="Selection validation MSE",
        title="Checkpoint selection",
    )
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set(
        xlabel="Student optimizer updates",
        ylabel="Teacher transition KL / coordinate",
        title="Local imitation, not endpoint physics loss",
    )
    return savefig(fig, output, "opd_training")


def build_report(directory, output):
    output.mkdir(parents=True, exist_ok=True)
    primary = directory / "scale256_seed142"
    selection = json.loads((primary / PROFILE / "selection.json").read_text())
    chosen = list(
        dict.fromkeys(
            ["Data", "PDE", *[selection[k] for k in ("single", "combination") if selection[k]]]
        )
    )
    test_names = list(
        dict.fromkeys(["Base/best.pt", *map(direct_path, chosen), *map(opd_path, chosen)])
    )
    test_rows = []
    for seed in (142, 143, 144):
        run = directory / f"scale256_seed{seed}"
        if not (run / PROFILE / "followup_complete.json").exists():
            raise ValueError(
                f"finish fixed-choice follow-up for seed {seed} before claiming replication"
            )
        test_rows.extend(cached_rows(run, test_names, "test"))
    intervals = []
    for arm in chosen:
        for ref in dict.fromkeys([direct_path(arm), TEACHERS["Data"], TEACHERS["PDE"]]):
            for metric in METRICS:
                ci = paired_ratio_interval(test_rows, opd_path(arm), ref, metric)
                intervals.append({"arm": arm, "reference": ref, "metric": metric, **ci})
    names = list(dict.fromkeys([*map(direct_path, ORDER), *map(opd_path, ORDER)]))
    validation = cached_rows(primary, names, "validation")
    write_csv(output / "validation_rows.csv", validation)
    figures = heatmap(validation, output)
    training = training_figure(primary, output)
    metrics = {m: aggregate(validation, m) for m in METRICS}
    summary = []
    for arm in ORDER:
        for method, path in (("direct", direct_path(arm)), ("gkd", opd_path(arm))):
            summary.append(
                {
                    "arm": arm,
                    "method": method,
                    "selected_step": next(
                        r["selected_step"] for r in validation if r["arm"] == path
                    ),
                    **{m: metrics[m][path] for m in METRICS},
                }
            )
    write_csv(output / "validation_summary.csv", summary)
    paper = Manuscript(output)
    paper.styles["HeadingPaper"].keepWithNext = True
    paper.paragraph(
        "On-policy teacher distillation for sparse turbulence reconstruction", "TitlePaper"
    )
    paper.paragraph(
        "A controlled follow-up to the 256² Kolmogorov study — direct-KL trial; kl_only deferred."
    )
    paper.heading("Abstract")
    changes = {
        arm: {
            m: 100 * (metrics[m][opd_path(arm)] / metrics[m][direct_path(arm)] - 1) for m in METRICS
        }
        for arm in ORDER
    }
    paper.paragraph(
        "We compare local on-policy teacher distillation with the existing endpoint-loss refinement "
        "of an observation-conditioned diffusion model. Twelve student arms cover individual teachers, "
        "alternating specialist combinations, Data and PDE controls, and identical-source self-distillation. "
        "All use the same 256×256 corpus, frozen source and deterministic evaluation sampler. "
        f"For B_F*, OPD changes validation MSE by {changes['B_fourier'][METRICS[0]]:+.2f}% and "
        f"vorticity error by {changes['B_fourier'][METRICS[1]]:+.2f}% relative to its endpoint-trained teacher. "
        f"For ABC_F*, the corresponding changes versus joint endpoint-loss training are "
        f"{changes['ABC_fourier'][METRICS[0]]:+.2f}% and {changes['ABC_fourier'][METRICS[1]]:+.2f}%. "
        "Negative changes favor distillation. Results are evaluated as multi-metric trade-offs, not a single physics score."
    )
    for arm in chosen:
        if arm in ("Data", "PDE"):
            continue
        overview = [
            next(
                r
                for r in intervals
                if r["arm"] == arm and r["reference"] == direct_path(arm) and r["metric"] == metric
            )
            for metric in METRICS[:2]
        ]
        paper.paragraph(
            f"Across three training seeds and 32 reused test trajectories, {display(arm)} distillation "
            f"changes MSE by {100 * overview[0]['relative_change']:+.2f}% "
            f"(95% paired interval {100 * overview[0]['low']:+.2f}% to {100 * overview[0]['high']:+.2f}%) "
            f"and vorticity error by {100 * overview[1]['relative_change']:+.2f}% "
            f"({100 * overview[1]['low']:+.2f}% to {100 * overview[1]['high']:+.2f}%) "
            "versus the matched endpoint-loss method."
        )
    paper.heading("1. Motivation and experimental controls")
    paper.paragraph(
        "The initiating question is whether distribution (A), cross-spectrum (B) and topology (C) "
        "coherence post-training, alone or together, can match PDE-residual post-training while improving "
        "physical reconstruction. Here we change how specialist knowledge is transferred, not the DNS "
        "regime, sensor budget, baseline architecture or reconstruction task. Forecasting remains excluded. "
        "The corpus has 128 training, 32 validation and 32 test trajectories at 256²; observations provide "
        "32 paired u/v locations. Pressure and dense velocity are reconstructed jointly. The original "
        "manuscript and its full 31-arm validation sweep are preserved; this figure compares the matched subset."
    )
    paper.heading("2. Distillation method and departures from Flow-OPD")
    paper.paragraph(
        "Flow-OPD supplies the on-policy, frozen-teacher, local transition-matching framework "
        "[paper, Sec. 5](https://arxiv.org/html/2605.08063v5). Its "
        "[official trainer](https://github.com/CostaliyA/Flow-OPD/blob/main/scripts/train_sd3_opd_mix.py) "
        "contains a gkd branch that minimizes transition KL directly. We implement that branch's principle, "
        "not its PPO-style kl_only alternative. No reward or loss is differentiated through a full rollout."
    )
    paper.paragraph(
        "Existing endpoint-trained A/B/C/B_F* checkpoints at λ=0.1, PDE at λ=1, and Data continuation "
        "serve as frozen teachers. Student initialization and the anchor both use Base. Unlike the original "
        "paper, teachers were not trained with Flow-GRPO, the model is VP v-prediction rather than flow "
        "matching, and there is no merged/SFT cold start or aesthetic teacher. All trainable weights are "
        "updated, not LoRA adapters. Combination arms route one teacher per update in round-robin order: "
        "AB, AC, BC, ABC, or A/B_F*/C. The student has no artificial task label; every specialist addresses "
        "the same reconstruction. Thus this is balanced alternating distillation, not a claim to reproduce "
        "Flow-OPD's condition-based task routing or guaranteed conflict removal."
    )
    paper.paragraph(
        "The model's v-prediction parameterization is a denoising-network output, not the "
        "physical transverse velocity v. Likewise, diffusion timesteps index artificial noise "
        "levels rather than elapsed fluid-dynamical time. This remains static reconstruction."
    )
    paper.paragraph(
        "For each update, four training observations generate an eight-state stochastic DDIM rollout "
        "with η=0.7 under no-grad. Seven positive-variance transitions are saved. Let a=ᾱ(t), b=ᾱ(s)>a. "
        "The transition variance is q=η²(1−b)(1−a/b)/(1−a), and its mean is "
        "μ=√b x̂₀+√(1−b−q) ε̂. On each saved state, the student is recomputed with autograd and frozen "
        "teacher/anchor predictions are recomputed without it. The loss is mean((μstudent−μteacher)²)/(2q) "
        "+0.04 mean((μstudent−μBase)²)/(2q), averaged over transitions and unobserved coordinates. "
        "Observed coordinates are hard-conditioned and excluded from the Gaussian KL. The deterministic "
        "endpoint is not a KL target. No dense MSE, PDE or coherence loss is added to the student update."
    )
    paper.paragraph(
        "The induced coefficients on squared v-prediction differences are approximately 0.051, 0.111, "
        "0.202, 0.346, 0.645, 1.694 and 1306.34: the last positive-noise transition dominates the weighting. "
        "This is the exact Gaussian-transition weighting for this schedule, not uniform middle-time training. "
        "A future weighting/schedule ablation would be a new experiment, not silently folded into this one."
    )
    paper.paragraph(
        "At a fixed noisy state, the expected quadratic objective under balanced teacher routing is "
        "minimized by the weighted mean of teacher predictions and the anchor. This follows by setting "
        "the derivative of the sum of squared discrepancies to zero. Alternation therefore does not "
        "automatically implement Pareto optimization or eliminate incompatible teacher targets; its "
        "possible benefit must be established empirically as the student state distribution changes."
    )
    paper.paragraph(
        "Students receive 200 AdamW updates at 10⁻⁵, seven local backwards accumulated per update, "
        "gradient clipping at 1 and zero weight decay. The latter preserves exact zero-KL null invariance; "
        "existing direct-loss runs used weight decay 10⁻⁴. Three-teacher routing gives 67/67/66 updates. "
        "Validation MSE selects among steps 0/50/100/150/200 using two frames and one draw. "
        "All plotted validation metrics use three frames and two draws, 192 reconstructions per arm. "
        "Inference remains the original deterministic eight-step DDIM procedure. Equal student update "
        "counts do not include teacher acquisition cost and do not imply equal end-to-end compute."
    )
    paper.heading("3. Revised Figure 4: physical-error trade-offs")
    paper.paragraph(
        "These diagnostics are evaluated separately from the student KL objective; they are "
        "not statistically independent of one another. Spectrum and integral-energy measures "
        "also overlap with quantities targeted during teacher acquisition. Vorticity, divergence "
        "and pressure-Poisson defects provide complementary field and constraint checks."
    )
    paper.figure(
        figures[2],
        "Figure 4a (OPD revision). Existing endpoint-loss methods, relative to "
        "the same existing Data continuation. Negative values are improvements; colors saturate at ±30%. "
        "F* denotes the exploratory full-grid Fourier cross-spectrum term. Coherence teachers and "
        "direct combinations use λ=0.1; PDE uses λ=1. These lambdas are teacher-training weights, "
        "not student KL weights. Corresponding students are shown in panel b. "
        "Validation seed 142; no uncertainty implied by colors.",
    )
    paper.figure(
        figures[3],
        "Figure 4b (OPD revision). Direct-KL students, on the same error scale "
        "and Data denominator as panel a. † marks a selected step-zero source. "
        "The wide, side-by-side figure is also supplied as figure4_opd_comparison.pdf.",
    )
    paper.figure(
        figures[1],
        "Figure 4 difference panel. OPD versus the corresponding direct method, not versus "
        "a different denominator per method. For single arms this compares student to teacher; "
        "for combinations it compares alternating-teacher distillation to jointly summed endpoint losses.",
    )
    paper.table(
        ["Arm", "Direct MSE", "OPD MSE", "Direct vort.", "OPD vort.", "OPD step"],
        [
            [
                display(a),
                f"{metrics[METRICS[0]][direct_path(a)]:.6f}",
                f"{metrics[METRICS[0]][opd_path(a)]:.6f}",
                f"{metrics[METRICS[1]][direct_path(a)]:.5f}",
                f"{metrics[METRICS[1]][opd_path(a)]:.5f}",
                next(r["selected_step"] for r in validation if r["arm"] == opd_path(a)),
            ]
            for a in ORDER
        ],
    )
    paper.figure(
        training,
        "Training diagnostics. Selection MSE uses the fixed two-frame validation panel; "
        "it is not numerically identical to the three-frame Figure 4 MSE. Teacher KL reflects "
        "local imitation and is not itself evidence of better physical reconstruction.",
    )
    paper.heading("4. Frozen validation choice and replicated comparison")
    paper.paragraph(
        f"The prewritten rule selected single arm {selection['single']} and combination "
        f"{selection['combination']}: lowest validation vorticity among non-step-zero "
        "students within 5% of Data MSE. Selection was frozen before new test evaluation. "
        "The test corpus was previously used in the original study, so this follow-up is "
        "not a pristine independent confirmation. No test-based hyperparameter search is performed."
    )
    write_csv(output / "test_rows.csv", test_rows)
    write_csv(output / "paired_test_intervals.csv", intervals)
    paper.figure(
        test_interval_figure(intervals, chosen, output),
        "Figure 5. Three-seed test physics comparison. Dots show pooled mean error changes; "
        "segments are trajectory/seed-paired 95% bootstrap intervals. Negative favors OPD. "
        "Intervals crossing zero do not establish a reliable direction. These nine outcomes "
        "are not collapsed into a single physics score or adjusted for multiple comparisons.",
    )
    paper.table(
        ["OPD arm vs matched direct", "Test MSE change (95% CI)", "Test vorticity change (95% CI)"],
        [
            [
                display(arm),
                *[
                    next(
                        f"{100 * r['relative_change']:+.2f}% [{100 * r['low']:+.2f}, {100 * r['high']:+.2f}]"
                        for r in intervals
                        if r["arm"] == arm
                        and r["reference"] == direct_path(arm)
                        and r["metric"] == m
                    )
                    for m in METRICS[:2]
                ],
            ]
            for arm in chosen
        ],
    )
    paper.paragraph(
        "Intervals use a paired two-way cluster bootstrap over three training seeds and 32 "
        "test trajectories, averaging frames/draws within each cell. They are descriptive "
        "95% intervals, not multiplicity-adjusted guarantees. Three training seeds provide "
        "limited information about optimizer variability. Full nine-metric intervals are in the CSV."
    )
    per_seed = []
    for seed in (142, 143, 144):
        rows = [r for r in test_rows if r["seed"] == seed]
        means = {m: aggregate(rows, m) for m in METRICS}
        for arm in chosen:
            per_seed.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "opd_selected_step": next(
                        r["selected_step"] for r in rows if r["arm"] == opd_path(arm)
                    ),
                    "direct_selected_step": next(
                        r["selected_step"] for r in rows if r["arm"] == direct_path(arm)
                    ),
                    **{
                        m: 100 * (means[m][opd_path(arm)] / means[m][direct_path(arm)] - 1)
                        for m in METRICS
                    },
                }
            )
    write_csv(output / "test_per_seed_changes.csv", per_seed)
    paper.table(
        [
            "Seed / OPD arm",
            "MSE change vs direct",
            "Vorticity change vs direct",
            "OPD/direct steps",
        ],
        [
            [
                f"{r['seed']} / {display(r['arm'])}",
                f"{r[METRICS[0]]:+.2f}%",
                f"{r[METRICS[1]]:+.2f}%",
                f"{r['opd_selected_step']}/{r['direct_selected_step']}",
            ]
            for r in per_seed
        ],
    )
    paper.heading("5. Cost, safeguards and limitations")
    paper.paragraph(
        "The following costs are for primary seed 142. Wall-clock times are observational: "
        "some evaluation and verification jobs shared the machine. They are not a controlled "
        "throughput benchmark and do not establish a training-speed advantage."
    )
    paper.paragraph(
        "The primary BC run received SIGTERM after its update-150 checkpoint and was "
        "resumed with the saved optimizer state and deterministic update seeds. Recorded "
        "times exclude any interrupted work after the last saved checkpoint; therefore "
        "they are not an exact total-resource accounting of that interruption."
    )
    records = {
        arm: json.loads((primary / PROFILE / arm / "complete.json").read_text()) for arm in ORDER
    }
    paper.table(
        ["Student arm", "Student seconds", "Teacher acquisition seconds", "Teacher steps"],
        [
            [
                display(a),
                f"{records[a]['seconds']:.1f}",
                f"{sum(v['training_seconds'] or 0 for v in records[a]['identity']['teachers'].values() if v['path'] != 'Base/best.pt'):.1f}",
                ", ".join(
                    f"{display(k)}:{v['selected_step']}"
                    for k, v in records[a]["identity"]["teachers"].items()
                ),
            ]
            for a in ORDER
        ],
    )
    paper.paragraph(
        "Teacher acquisition costs are reused historical run times, summed per arm and excluding "
        "the shared native/aligned Base training. They must not be summed across arms without "
        "deduplicating reused teachers. Student runtime includes checkpoint validation but excludes "
        "initial validation/data loading, final physical evaluation and report generation. "
        "The unchanged-source null gives zero training loss and gradient; no-op selection is marked "
        "rather than called successful refinement. Parent checkpoint hashes are checked before/after "
        "training. Behavioral tests cover analytic KL, detached observation-only rollouts, frozen "
        "teachers, student gradients, null invariance, routing, exact resumption and selection guards."
    )
    paper.paragraph(
        "No universal superiority follows from a lower distillation loss. The comparison changes "
        "the student objective and gradient path and adds teacher acquisition; it is not an "
        "equal-total-compute benchmark. All fields belong to one forcing/Reynolds-number regime. "
        "The PDE teacher used privileged DNS time-derivative labels during its acquisition, whereas "
        "student distillation uses only observations and teacher outputs. Pressure-Poisson and "
        "divergence diagnostics require no DNS temporal derivative. Marginal enstrophy/palinstrophy "
        "errors assess integral amplitudes, not full-field accuracy. The large final-step KL weight "
        "and absence of a merged cold start limit generalization to other OPD designs. "
        "The user explicitly reserved PPO-style kl_only for a later trial; it is not run here."
    )
    paper.heading("6. What works better in this trial?")
    for arm in chosen:
        if arm in ("Data", "PDE"):
            continue
        comparisons = [
            r for r in intervals if r["arm"] == arm and r["reference"] == direct_path(arm)
        ]
        mse_ci = next(r for r in comparisons if r["metric"] == METRICS[0])
        vort_ci = next(r for r in comparisons if r["metric"] == METRICS[1])
        mse_winner = "OPD" if mse_ci["relative_change"] < 0 else "endpoint-loss training"
        vort_winner = "OPD" if vort_ci["relative_change"] < 0 else "endpoint-loss training"
        improved = sum(r["relative_change"] < 0 for r in comparisons)
        paper.paragraph(
            f"For {display(arm)}, {mse_winner} has the lower mean test MSE and {vort_winner} "
            f"has the lower mean test vorticity error. OPD changes MSE by "
            f"{100 * mse_ci['relative_change']:+.2f}% (95% interval "
            f"{100 * mse_ci['low']:+.2f}% to {100 * mse_ci['high']:+.2f}%) and vorticity error by "
            f"{100 * vort_ci['relative_change']:+.2f}% ("
            f"{100 * vort_ci['low']:+.2f}% to {100 * vort_ci['high']:+.2f}%). "
            f"It lowers {improved} of the nine mean errors, which describes trade-offs rather than "
            "constituting an aggregate quality score. Intervals overlapping zero do not establish "
            "a reliable direction of difference."
        )
        physical_rows = [
            next(r for r in comparisons if r["metric"] == m)
            for m in ("divergence_rms", "pressure_poisson_rms", "palinstrophy_relative_error")
        ]
        physical_text = "; ".join(
            f"{name} {100 * r['relative_change']:+.2f}% [{100 * r['low']:+.2f}%, {100 * r['high']:+.2f}%]"
            for name, r in zip(
                ("divergence", "pressure-Poisson defect", "palinstrophy error"), physical_rows
            )
        )
        paper.paragraph(
            f"The physical-constraint and gradient diagnostics for {display(arm)} show "
            f"the following OPD changes versus direct training: {physical_text}. "
            + (
                "All three descriptive intervals lie above zero, favoring endpoint-loss training. "
                if all(r["low"] > 0 for r in physical_rows)
                else "These outcomes retain their separate uncertainty intervals. "
            )
            + "These are more informative about the present trade-off than local teacher KL alone."
        )
    paper.paragraph(
        "This comparison supports conclusions only about the fixed direct-KL adaptation tested here. "
        "It does not rank all Flow-OPD variants, establish that lower KL means better physics, or "
        "resolve the deferred kl_only experiment. Changing teacher strength, cold start or the "
        "strongly nonuniform timestep weighting would require another explicitly labeled trial."
    )
    paper.heading("7. Reproducibility")
    paper.paragraph(
        "Protocol: docs/kolmogorov-opd-plan.md. Code: cases/kolmogorov/scale_opd.py, "
        "scale_opd_followup.py and scale_opd_report.py. Existing scale_evaluate.py supplies "
        "unchanged inference and physics diagnostics. Source/teacher hashes, settings, full "
        "histories, frozen selection and completion records accompany the figures. The original "
        "docs/kolmogorov-scaleup-results/manuscript.pdf remains unmodified. Large checkpoints "
        "remain in scratch and need a durable storage plan."
    )
    paper.finish()
    write_json(output / "selection.json", selection)
    write_json(output / "primary_training_records.json", records)
    archived = {}
    for seed in (142, 143, 144):
        run = directory / f"scale256_seed{seed}"
        paths = [
            run / "resolved_config.json",
            run / PROFILE / "protocol.json",
            run / PROFILE / "followup_complete.json",
            run / PROFILE / "replication_selection.json",
        ]
        paths += list((run / PROFILE).glob("*/history.json"))
        paths += list((run / PROFILE).glob("*/complete.json"))
        for arm in chosen:
            for teacher in ROUTES[arm]:
                parent = run / Path(TEACHERS[teacher]).parent
                paths += [parent / "complete.json", parent / "history.json"]
        for path in dict.fromkeys(paths):
            archived[str(path.relative_to(directory))] = json.loads(path.read_text())
    write_json(output / "experiment_records.json", archived)
    write_json(
        output / "results.json",
        {"validation_changes_vs_direct_percent": changes, "selection": selection},
    )
    source_dir = Path(__file__).parent
    write_json(
        output / "source_snapshot.json",
        {p.name: p.read_text() for p in source_dir.glob("scale_opd*.py")},
    )
    write_json(
        output / "provenance.json",
        {
            "protocol_text": (source_dir.parents[3] / "docs/kolmogorov-opd-plan.md").read_text(),
            "source_hashes": {p.name: file_sha256(p) for p in source_dir.glob("scale_opd*.py")},
            "checkpoints": {
                str(run / name): file_sha256(run / name)
                for run in [directory / f"scale256_seed{s}" for s in (142, 143, 144)]
                for name in test_names
            },
            "torch_version": __import__("torch").__version__,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    if args.select_only:
        print(json.dumps(freeze_selection(args.directory / "scale256_seed142"), indent=2))
    elif args.output is None:
        parser.error("--output is required to build the report")
    else:
        build_report(args.directory, args.output)
