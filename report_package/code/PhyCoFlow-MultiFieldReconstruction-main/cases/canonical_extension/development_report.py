"""Authenticated development paper; missing case/source cohorts remain missing."""

import csv
import json
import shutil
from pathlib import Path

from cases.canonical_extension.analysis import contrast_records, evaluation_means, trajectory_means
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import write_json


def load_cohorts(sources_root, selections_root, *, cases, seeds):
    sources_root, selections_root = Path(sources_root), Path(selections_root)
    cohorts = {}
    for case in cases:
        selection_path = selections_root / f"{case}.json"
        checksum = selection_path.with_suffix(".sha256.json")
        if not selection_path.exists() or not checksum.exists():
            raise ValueError("case cohort has no authenticated selection")
        if json.loads(checksum.read_text())["sha256"] != file_sha256(selection_path):
            raise ValueError("selection cohort checksum mismatch")
        selection = json.loads(selection_path.read_text())
        records, statuses, resolved = {}, {}, {}
        for seed in seeds:
            root = sources_root / case / f"seed{seed}"
            status_path = root / "development_v1/status.json"
            if not status_path.exists():
                raise ValueError("case/source cohort is not complete")
            status = json.loads(status_path.read_text())
            if (
                status.get("reason")
                or status.get("design_hash") != selection["design_hash"]
                or status["selection_sha256"] != file_sha256(selection_path)
            ):
                raise ValueError("case/source cohort has an unreleased or mismatched design")
            statuses[seed] = status
            resolved[seed] = json.loads((root / "resolved_config.json").read_text())
            for arm, entry in status["evaluations"].items():
                path = Path(entry["path"])
                if file_sha256(path) != entry["sha256"]:
                    raise ValueError("evaluation cohort checksum mismatch")
                record = json.loads(path.read_text())
                if (
                    not record["complete"]
                    or record["identity"]["case"] != case
                    or record["identity"]["source_seed"] != seed
                    or record["identity"]["split"] != "test"
                ):
                    raise ValueError("evaluation cohort scope mismatch")
                records.setdefault(arm, []).append(record)
        cohorts[case] = {
            "selection": selection,
            "records": records,
            "statuses": statuses,
            "resolved": resolved,
        }
    return cohorts


def build_development_report(
    sources_root,
    selections_root,
    output,
    *,
    cases=("ks", "brusselator"),
    seeds=(142, 143, 144, 145, 146),
    bootstrap_draws=20000,
    require_supplement=False,
):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("preserve existing development paper")
    cohorts = load_cohorts(sources_root, selections_root, cases=cases, seeds=seeds)
    from cases.canonical_extension.supplement_report import add_supplement, load_supplement

    supplementary = load_supplement(sources_root, cohorts, seeds) if require_supplement else None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from reportlab.platypus import PageBreak

    from cases.canonical_extension.data_report import ExtensionManuscript, savefig

    sources_root, selections_root = Path(sources_root), Path(selections_root)
    engineering = any(
        r["engineering_only"] for c in cohorts.values() for r in c["resolved"].values()
    )
    means, effects, missing, noops = {}, {}, {}, {}
    input_hashes = {}
    for path in (
        Path(__file__),
        Path(__file__).with_name("supplement_report.py"),
        Path(__file__).with_name("data_report.py"),
    ):
        input_hashes[str(path)] = file_sha256(path)
    for case, cohort in cohorts.items():
        means[case], effects[case], missing[case], noops[case] = {}, {}, {}, {}
        input_hashes[str(selections_root / f"{case}.json")] = file_sha256(
            selections_root / f"{case}.json"
        )
        for arm, records in cohort["records"].items():
            actual = sorted(r["identity"]["source_seed"] for r in records)
            if actual != sorted(seeds):
                missing[case][arm] = sorted(set(seeds) - set(actual))
                continue
            cells = {
                cell: values
                for record in records
                for cell, values in trajectory_means(record).items()
            }
            keys = next(iter(cells.values()))
            means[case][arm] = {
                key: float(np.mean([values[key] for values in cells.values()])) for key in keys
            }
            noops[case][arm] = {
                str(r["identity"]["source_seed"]): r["identity"]["selected_step"] for r in records
            }
        for arm in means[case]:
            effects[case][arm] = {}
            for reference in ("Data", "PDE"):
                if reference not in means[case] or arm == reference:
                    continue
                effects[case][arm][reference] = {
                    key: contrast_records(
                        cohort["records"], arm, reference, key, draws=bootstrap_draws
                    )
                    for key in means[case][arm]
                }
        for seed, status in cohort["statuses"].items():
            path = sources_root / case / f"seed{seed}" / "development_v1/status.json"
            input_hashes[str(path)] = file_sha256(path)
            for relative in ("resolved_config.json", "Native/history.json", "Base/history.json"):
                artifact = path.parents[1] / relative
                input_hashes[str(artifact)] = file_sha256(artifact)
            for entry in status["evaluations"].values():
                input_hashes[entry["path"]] = entry["sha256"]
    result = {
        "scope": "held-out development trajectories; no fresh confirmation",
        "engineering_only": engineering,
        "source_seeds": list(seeds),
        "cases": list(cases),
        "means": means,
        "effects": effects,
        "missing_source_cohorts": missing,
        "selected_steps": noops,
        "claims": {
            "fresh_confirmation": False,
            "PDE_noninferiority": False,
            "universal_three_term_necessity": False,
            "unknown_PDE_reliability": False,
        },
        "bootstrap_draws": bootstrap_draws,
        "bootstrap": "existing paired crossed source/IC percentile bootstrap, two-sided 95%; nominal exploratory intervals, not multiplicity-adjusted",
        "input_sha256": input_hashes,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", result)
    provenance = output / "provenance"
    provenance.mkdir()
    for case in cases:
        shutil.copy2(selections_root / f"{case}.json", provenance / f"{case}_selection.json")
    with (output / "means.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "arm", "metric", "mean"])
        for case, arms in means.items():
            for arm, values in arms.items():
                writer.writerows([case, arm, key, value] for key, value in values.items())
    with (output / "contrasts.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "arm",
                "reference",
                "metric",
                "relative_change",
                "low",
                "high",
                "absolute_difference",
                "difference_low",
                "difference_high",
                "relative_status",
            ]
        )
        for case, arms in effects.items():
            for arm, refs in arms.items():
                for ref, metrics in refs.items():
                    for metric, effect in metrics.items():
                        writer.writerow(
                            [
                                case,
                                arm,
                                ref,
                                metric,
                                *[
                                    effect[k]
                                    for k in (
                                        "relative_change",
                                        "low",
                                        "high",
                                        "absolute_difference",
                                        "difference_low",
                                        "difference_high",
                                        "relative_status",
                                    )
                                ],
                            ]
                        )
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(
        len(cases), 2, figsize=(10, 3.2 * len(cases)), squeeze=False, constrained_layout=True
    )
    for row, case in enumerate(cases):
        for seed in seeds:
            root = sources_root / case / f"seed{seed}"
            for col, phase in enumerate(("Native", "Base")):
                history = json.loads((root / phase / "history.json").read_text())
                axes[row, col].semilogy(
                    [v["step"] for v in history],
                    [v["best_validation_mse"] for v in history],
                    label=f"seed {seed}",
                )
                if phase == "Native" and seed == seeds[0]:
                    axes[row, col].axhline(
                        history[0]["interpolation_mse"],
                        color="black",
                        ls="--",
                        lw=0.7,
                        label="conditioning interpolation",
                    )
                axes[row, col].set(
                    title=f"{case}: {phase}", xlabel="Updates", ylabel="Best validation MSE"
                )
        axes[row, 0].legend(fontsize=6, frameon=False)
        axes[row, 1].legend(fontsize=6, frameon=False)
    learning = savefig(fig, output, "source_learning")
    fig, axes = plt.subplots(
        len(cases), 2, figsize=(10, 4.3 * len(cases)), squeeze=False, constrained_layout=True
    )
    for row, case in enumerate(cases):
        primary = "derivative_composite_error" if case == "ks" else "v_gradient_error"
        for col, (metric, ref) in enumerate((("normalized_mse", "Data"), (primary, "PDE"))):
            ax = axes[row, col]
            arms = [
                arm
                for arm in means[case]
                if arm not in {"Interpolation", "Native", "Base", ref}
                and ref in effects[case].get(arm, {})
            ]
            for j, arm in enumerate(arms):
                effect = effects[case][arm][ref][metric]
                if effect["relative_change"] is not None:
                    ax.plot(effect["relative_change"] * 100, j, "o", color="#167D8D", ms=4)
                    if effect["low"] is not None:
                        ax.plot(
                            [effect["low"] * 100, effect["high"] * 100],
                            [j, j],
                            color="#167D8D",
                            lw=1,
                        )
            ax.axvline(0, color="gray", lw=0.8)
            ax.set_yticks(range(len(arms)), arms, fontsize=7)
            ax.invert_yaxis()
            ax.set(
                title=f"{case}: {metric.replace('_', ' ')} / {ref}",
                xlabel="Relative error change (%)",
            )
            if not arms:
                ax.text(0.5, 0.5, "Comparison unavailable", transform=ax.transAxes, ha="center")
    contrasts = savefig(fig, output, "selected_contrasts")
    fig, axes = plt.subplots(
        len(cases), 1, figsize=(10, 4.5 * len(cases)), squeeze=False, constrained_layout=True
    )
    for row, case in enumerate(cases):
        keys = (
            [
                "normalized_mse",
                "temporal_derivative_error",
                "curvature_error",
                "energy_relative_error",
                "dissipation_relative_error",
                "spectrum_relative_error",
            ]
            if case == "ks"
            else [
                "normalized_mse",
                "u_gradient_error",
                "v_gradient_error",
                "reaction_rate_error",
                "mean_concentration_error",
                "spectrum_relative_error",
            ]
        )
        arms = [
            arm for arm in means[case] if arm not in {"Interpolation", "Native", "Base", "Data"}
        ]
        matrix = np.asarray(
            [
                [
                    100 * effects[case][arm]["Data"][key]["relative_change"]
                    if effects[case][arm]["Data"][key]["relative_change"] is not None
                    else np.nan
                    for key in keys
                ]
                for arm in arms
            ]
        )
        ax = axes[row, 0]
        if len(arms):
            im = ax.imshow(matrix, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
            for i in range(len(arms)):
                for j in range(len(keys)):
                    value = matrix[i, j]
                    ax.text(
                        j,
                        i,
                        "undefined" if not np.isfinite(value) else f"{value:+.2g}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if np.isfinite(value) and abs(value) > 20 else "black",
                    )
            fig.colorbar(im, ax=ax, label="Relative error change vs Data (%)")
        ax.set_xticks(range(len(keys)), [k.replace("_", "\n") for k in keys], fontsize=7)
        ax.set_yticks(range(len(arms)), arms, fontsize=7)
        ax.set_title(case)
    characterization = savefig(fig, output, "physical_characterization")
    paper = ExtensionManuscript(output)
    paper.paragraph("Coherence post-training for canonical sparse reconstruction", "TitlePaper")
    paper.paragraph(
        "KS and Brusselator | Development results and scientific limitations"
        if len(cases) > 1
        else f"{cases[0]} | Development results and scientific limitations"
    )
    if engineering:
        paper.paragraph(
            "ENGINEERING FIXTURES ONLY. These small tests verify the reporting pipeline and are not evidence of physical reconstruction performance."
        )
    paper.heading("Abstract and claim boundary")
    paper.paragraph(
        f"This report evaluates fixed-source diffusion post-training across {len(seeds)} initialization seeds and complete held-out development IC cohorts. We compare retained-data continuation, applicable data-driven coherence terms and explicit PDE supervision. We preserve single-family, paired and three-family candidates, selected zero-update checkpoints and unavailable source cohorts. These are development results: PDE comparability is not established as a fresh confirmatory claim. Nominal bootstrap intervals do not establish universal ABC necessity or reliability in an unknown-PDE system."
    )

    def fmt(effect):
        if effect["relative_change"] is None:
            return f"undefined ratio; difference {effect['absolute_difference']:+.3g}"
        point = f"{100 * effect['relative_change']:+.2f}%"
        return (
            point
            if effect["low"] is None
            else point + f" [{100 * effect['low']:+.2f}, {100 * effect['high']:+.2f}]"
        )

    for case, cohort in cohorts.items():
        candidate = cohort["selection"]["selection"].get("primary_candidate")
        primary = cohort["selection"]["selection"]["primary_metric"]
        if candidate in effects[case] and "Data" in effects[case][candidate]:
            e = effects[case][candidate]["Data"]
            text = f"{case}: validation-selected candidate {candidate}; held-out development MSE change versus Data {fmt(e['normalized_mse'])}; primary physical-error change {fmt(e[primary])}."
            if "PDE" in effects[case][candidate]:
                text += f" Versus PDE, primary physical-error change {fmt(effects[case][candidate]['PDE'][primary])}."
            paper.paragraph(text)
        else:
            paper.paragraph(
                f"{case}: no fully covered eligible primary coherence candidate; preserve this limitation rather than selecting another method on test outcomes."
            )
    paper.heading("1. Scientific design and information contracts")
    paper.paragraph(
        "The initiating PhyCoFlow objective is to improve sparse reconstruction with three data-driven post-training families, test comparability to explicit PDE supervision on canonical systems, and only then assess unknown-PDE applications using independently meaningful physical measurements. Reconstruction is not forecasting. Each IC is a split unit; time frames, grid points and diffusion draws are not independent ICs."
    )
    paper.paragraph(
        "Every arm starts from the same completed Base within a source seed. Native training uses conditional v-prediction; Base aligns the eight-step DDIM endpoint with dense training targets. Post-training retains endpoint MSE and 0.1 native loss. All children share update budgets, optimizer settings, sensor masks, sampled batches and denoising seeds. This is the repository endpoint-alignment recipe, not FlowOPD distillation. The original cross-field B is inapplicable to KS and is never relabeled as valid."
    )
    paper.table(
        ["Family", "KS", "Brusselator"],
        [
            ["A", "Self marginal distribution", "Self, mutual and joint distributions"],
            [
                "B / B_SF",
                "B_SF: equal lagged complex coherence and within-field band-energy coupling",
                "Equal full-complex u/v same-mode coherence and cross-band energy coupling; no added log-power term",
            ],
            [
                "C",
                "Self H0 on periodic spatial slices; no time wrap",
                "Self and mutual H0/H1 on a periodic spatial raster",
            ],
            [
                "PDE control",
                "Time derivative from reconstructed trajectory",
                "Explicitly privileged paired finite-difference time labels",
            ],
        ],
    )
    paper.paragraph(
        "Coherence uses paired dense training references in fixed training-normalized units; it is not sparse-only, label-free or PDE-supervised. Calibration uses training-only RMS parameter-gradient norms from frozen Base; outer combinations average calibrated families equally. Missing support and all-zero calibration gradients remain explicit. B_SF has known amplitude/DC/static-phase blind spots; its descriptors alone cannot certify physical correctness."
    )
    if not engineering:
        paper.paragraph(
            "Each production dataset contains 256 independent initial-condition realizations with 192/32/32 train/validation/development-test splits. KS has 256 spatial points on a periodic length-60 domain and 401 saved frames from t=50 to 150 (spacing 0.25). Its sparse contract observes every fourth time and spatial index, including time endpoints: 6,464 observations per trajectory. Brusselator has a 256 by 256 periodic length-20 square, A=1, B=3, Du=1 and Dv=0.1, with 241 frames from t=0 to 12. Each snapshot observes 128 u values and no v values. Evaluation covers all 32 held-out ICs, two draws and, for Brusselator, frames 1, 120 and 239."
        )
        paper.paragraph(
            "The conditional diffusion U-Net has base width 32, channel multipliers 1/2/4/4, one residual block per level and no attention. Native training uses 1,000 diffusion timesteps; reconstruction uses eight DDIM steps. Conditioning and exact observation restoration use only sparse measurements. The Brusselator snapshot model receives no physical-time input; this is a stated limitation of the fixed conditioning contract, not proof that all useful observation-side information has been exploited. Numerical generation and 512-resolution convergence checks are documented in the separate dataset report."
        )
    paper.story.append(PageBreak())
    paper.heading("2. Frozen sources and baseline strength")
    paper.figure(
        learning,
        "Figure 1. Full predeclared source-training learning curves, including step zero. Curves show best validation MSE under the raw/EMA checkpoint rule. The dashed conditioning-interpolation comparator is not a claim to be the strongest possible non-neural reconstruction baseline.",
    )
    paper.paragraph(
        "Production source budgets are 8,000 native updates and 1,500 endpoint-alignment updates, with five seeds 142--146. The release gate requires Base to beat observed-only conditioning interpolation by at least a factor of two. Passing this gate is neither proof of optimization convergence nor state-of-the-art reconstruction. Stronger deterministic controls and common-band comparisons must also be considered."
    )
    for case in cases:
        path = sources_root / case / "seed142/supplement_v1/FourierCubic_validation.json"
        if path.exists():
            digest = path.with_suffix(".sha256.json")
            if not digest.exists() or json.loads(digest.read_text())["sha256"] != file_sha256(path):
                raise ValueError("supplementary interpolation checksum mismatch")
            interp = evaluation_means(json.loads(path.read_text()))["normalized_mse"]
            basepath = sources_root / case / "seed142/development_v1/Base_validation.json"
            baseline = evaluation_means(json.loads(basepath.read_text()))["normalized_mse"]
            paper.paragraph(
                f"Important KS limitation: the observation-only Fourier-space/cubic-time control has validation MSE {interp:.6g}, versus {baseline:.6g} for current diffusion Base ({baseline / interp:.2f} times the interpolation error). This prevents calling the diffusion source competitive with the stronger deterministic control. A new source-strengthening trial is a separate design decision, not a silent change to this study."
            )
    paper.heading("3. Selection, replication and uncertainty")
    paper.paragraph(
        "Source 142 screens lambda = 0.01, 0.1 and 1.0 for every applicable arm, including PDE, with 300 matched updates and checkpoint selection every 50 updates by validation MSE. A weight is selected by validation physical error subject to the provisional 5% MSE heuristic relative to Data; a failed arm is retained at minimum MSE. Weights and representative roles are locked before test access and replicated without reselecting weights on sources 143--146. The heuristic is not an approved fresh-confirmation non-inferiority margin."
    )
    paper.paragraph(
        f"All reported relative contrasts use {bootstrap_draws:,} paired crossed source/IC bootstrap draws and the existing two-sided 95% percentile convention. Frames and diffusion draws are averaged within IC first. Intervals are nominal exploratory summaries, not multiplicity-adjusted tests or exact finite-source coverage. With one source they are conditional on that source; five sources still provide limited model-seed uncertainty."
    )
    paper.story.append(PageBreak())
    paper.heading("4. Matched post-training comparisons")
    paper.figure(
        contrasts,
        "Figure 2. Held-out development contrasts for all fully covered selected arms. Left: MSE versus Data continuation. Right: the case-specific physical endpoint versus PDE continuation. Negative is lower error. Missing comparisons are displayed as unavailable; crossing or not crossing zero does not constitute a fresh-confirmation verdict.",
    )
    rows = []
    for case, cohort in cohorts.items():
        for arm, choice in cohort["selection"]["selection"]["arms"].items():
            steps = noops[case].get(arm, {})
            rows.append(
                [
                    case + " " + arm,
                    f"{choice['weight']:g}",
                    "pass" if choice["mse_guard_passed"] else "FAIL",
                    ", ".join(f"{s}:{v}" for s, v in steps.items()) or "unavailable",
                ]
            )
    if rows:
        paper.table(
            ["Arm", "Selected lambda", "Validation MSE heuristic", "Selected updates by source"],
            rows,
        )
    paper.paragraph(
        "Zero-update selections are true no-ops and are not discarded. Entirely inactive specialists and source-cohort gaps are listed in analysis.json. No full-cohort confidence interval is computed by silently dropping a missing source. The highest-performing single term need not be the full combination; necessity of all three terms requires its own incremental test."
    )
    paper.story.append(PageBreak())
    paper.heading("5. Physics beyond MSE")
    paper.figure(
        characterization,
        "Figure 3. Native-grid physical characterization versus matched Data continuation, including adverse outcomes. Cell text is the untruncated percentage change; color saturates at +/-30%. Undefined ratios remain undefined and their absolute differences are retained in contrasts.csv. Spectrum overlap with a trained descriptor is not independent physical confirmation.",
    )
    paper.paragraph(
        "KS physical characterization includes temporal derivatives, curvature, spatial gradients, energy, production/dissipation, energy balance, mean field and native residual with its target discretization floor. Brusselator emphasizes gradients of the unobserved v field, alongside both fields' MSE, gradients/Laplacians, reaction rates, concentration means, positivity and paired residual/integral balances. Residuals using privileged time labels must not be described as label-free measurements."
    )
    paper.paragraph(
        "Matching marginal distributions, spectral relationships or topology does not guarantee correctly localized or evolving fields. Common-spatial-band checks and non-PDE smoothing controls are separate sensitivity analyses: they can expose grid-noise effects but cannot replace a failed native primary endpoint. No evidence in this report establishes forecasting skill, parameter-distribution transfer, a universal optimum for lambda, or reliable unknown-PDE reconstruction."
    )
    if supplementary is not None:
        result["supplement"] = add_supplement(
            paper, output, cohorts, supplementary, seeds, bootstrap_draws=bootstrap_draws
        )
        result["input_sha256"].update(result["supplement"]["input_sha256"])
    else:
        paper.paragraph(
            "Supplementary reconstruction examples and complete smoothing/common-band source cohorts are not included in this report version. Their absence is not evidence that the associated sensitivity checks passed."
        )
    paper.heading("7. Reproducibility and next claim gate")
    paper.paragraph(
        "The companion analysis.json records input hashes, all means, signed/relative contrasts, selected updates, missing cohorts and explicit false confirmation flags. means.csv and contrasts.csv retain numerical detail beyond the plotted metrics; provenance contains locked selections. The separate numerical/data report retains failed KS dt=0.025 and successful dt=0.00625 audits as well as the Brusselator refinement checks."
    )
    paper.paragraph(
        "Fresh-confirmation endpoint definitions, tolerances and ordered claim gates require a separate approved lock before fresh IC release. A favorable development point estimate is not sufficient. The current KS stronger-interpolation limitation must remain visible in any PhyCoFlow paper, even if coherence post-training improves the chosen diffusion model."
    )
    paper.finish(
        title="Coherence post-training for canonical sparse reconstruction: development evidence"
    )
    write_json(output / "analysis.json", result)
    result["pdf_sha256"] = file_sha256(output / "manuscript.pdf")
    write_json(
        output / "receipt.json",
        {
            "pdf_sha256": result["pdf_sha256"],
            "analysis_sha256": file_sha256(output / "analysis.json"),
            "engineering_only": engineering,
            "confirmation_claim": False,
        },
    )
    return result
