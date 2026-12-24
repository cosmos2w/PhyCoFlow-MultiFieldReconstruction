"""Authenticated supplementary controls and prospectively fixed reconstruction examples."""

import json
from pathlib import Path

import numpy as np

from cases.canonical_extension.analysis import contrast_records, trajectory_means
from cases.canonical_extension.data import file_sha256


def load_supplement(sources_root, cohorts, seeds):
    records, inputs, paths = {}, {}, {}
    for case, cohort in cohorts.items():
        records[case], paths[case] = {}, {}
        filter_hashes = set()
        for seed in seeds:
            status_path = Path(sources_root) / case / f"seed{seed}/supplement_v1/status.json"
            if not status_path.exists():
                raise ValueError("supplementary case/source cohort is not complete")
            status = json.loads(status_path.read_text())
            if (
                status.get("complete") is not True
                or status["case"] != case
                or status["source_seed"] != seed
                or status["main_selection_sha256"] != cohort["statuses"][seed]["selection_sha256"]
            ):
                raise ValueError("supplementary source/selection scope mismatch")
            filter_hashes.add(status["filter_selection_sha256"])
            inputs[str(status_path)] = file_sha256(status_path)
            for arm, entry in status["evaluations"].items():
                path = Path(entry["path"])
                if file_sha256(path) != entry["sha256"]:
                    raise ValueError("supplementary evaluation checksum mismatch")
                record = json.loads(path.read_text())
                identity = record["identity"]
                reference = next(
                    r for r in cohort["records"]["Data"] if r["identity"]["source_seed"] == seed
                )
                expected_rows = {
                    (r["source_seed"], r["trajectory_id"], r["frame"], r["draw"])
                    for r in reference["rows"]
                }
                actual_rows = {
                    (r["source_seed"], r["trajectory_id"], r["frame"], r["draw"])
                    for r in record["rows"]
                }
                if (
                    record.get("complete") is not True
                    or identity["case"] != case
                    or identity["source_seed"] != seed
                    or identity["split"] != "test"
                    or any(
                        identity[key] != reference["identity"][key]
                        for key in ("dataset_sha256", "normalization_sha256", "sensor_protocol")
                    )
                    or actual_rows != expected_rows
                    or len(record["rows"]) != len(expected_rows)
                ):
                    raise ValueError("supplementary evaluation coverage or scope mismatch")
                example = path.with_suffix(".examples.npz")
                if file_sha256(example) != record["examples_sha256"]:
                    raise ValueError("supplementary example checksum mismatch")
                inputs[str(path)] = entry["sha256"]
                inputs[str(example)] = record["examples_sha256"]
                records[case].setdefault(arm, []).append(record)
                paths[case][(seed, arm)] = example
        if len(filter_hashes) != 1:
            raise ValueError("supplementary source cohorts changed filter selection")
    return records, inputs, paths


def add_supplement(paper, output, cohorts, loaded, seeds, *, bootstrap_draws):
    import matplotlib.pyplot as plt
    from reportlab.platypus import PageBreak

    from cases.canonical_extension.data_report import savefig

    records, inputs, paths = loaded
    result = {
        "means": {},
        "effects": {},
        "missing_source_cohorts": {},
        "example_figures": {},
        "input_sha256": inputs,
        "confirmation_claim": False,
    }
    fig, axes = plt.subplots(
        len(cohorts), 2, figsize=(10, 3.6 * len(cohorts)), squeeze=False, constrained_layout=True
    )
    for row, case in enumerate(cohorts):
        means, effects, missing = {}, {}, {}
        primary = "derivative_composite_error" if case == "ks" else "v_gradient_error"
        for arm, arm_records in records[case].items():
            actual = sorted(r["identity"]["source_seed"] for r in arm_records)
            if actual != sorted(seeds):
                missing[arm] = sorted(set(seeds) - set(actual))
                continue
            cells = {k: v for record in arm_records for k, v in trajectory_means(record).items()}
            means[arm] = {
                k: float(np.mean([v[k] for v in cells.values()]))
                for k in next(iter(cells.values()))
            }
        for arm, values in means.items():
            if arm == "Data":
                continue
            effects[arm] = {
                key: contrast_records(records[case], arm, "Data", key, draws=bootstrap_draws)
                for key in values
                if key in ("normalized_mse", primary)
                or (key.startswith("common") and key.endswith(primary))
            }
        result["means"][case], result["effects"][case] = means, effects
        result["missing_source_cohorts"][case] = missing
        for col, metric in enumerate(("normalized_mse", primary)):
            ax = axes[row, col]
            arms = [arm for arm in means if arm != "Data"]
            for j, arm in enumerate(arms):
                effect = effects[arm][metric]
                if effect["relative_change"] is None:
                    continue
                ax.plot(100 * effect["relative_change"], j, "o", ms=4)
                if effect["low"] is not None:
                    ax.plot([100 * effect["low"], 100 * effect["high"]], [j, j], lw=1)
            ax.axvline(0, color="gray", lw=0.7)
            ax.set_yticks(range(len(arms)), arms, fontsize=7)
            ax.invert_yaxis()
            ax.set(title=f"{case}: {metric.replace('_', ' ')}", xlabel="Change versus Data (%)")
    figure = savefig(fig, output, "supplementary_physics")
    paper.story.append(PageBreak())
    paper.heading("6. Stronger controls and spatial-resolution sensitivities")
    paper.figure(
        figure,
        "Figure 4. Supplementary native-grid comparisons versus matched Data continuation, including the deterministic observation-preserving smoothing control and KS Fourier/cubic interpolation when available. Error bars are nominal paired development intervals. These controls are not coherence specialists; favorable filtered metrics cannot replace the native primary endpoint.",
    )
    rows = []
    for case, means in result["means"].items():
        primary = "derivative_composite_error" if case == "ks" else "v_gradient_error"
        keys = [primary] + sorted(
            k for k in means["Data"] if k.startswith("common") and k.endswith(primary)
        )
        for arm, values in means.items():
            for key in keys:
                ratio = values[key] / means["Data"][key] if means["Data"][key] > 0 else None
                rows.append(
                    [
                        case,
                        arm,
                        key.replace("_error", ""),
                        f"{values[key]:.5g}",
                        "undefined" if ratio is None else f"{ratio:.4g}",
                    ]
                )
    paper.table(["Case", "Method", "Physical endpoint", "Mean error", "Error / Data"], rows)
    paper.paragraph(
        "Both reconstruction and reference are projected to the same spatial Fourier grid for common-band measurements; KS time is never periodic. Coarsening can create a nonzero reference PDE residual through nonlinear closure, so raw residuals across grids must be interpreted with their reference floors. Native and common-band means, residual floors, tail-power fractions and signed control contrasts are retained in analysis.json. No resolution is selected by test performance."
    )
    for case, cohort in cohorts.items():
        chosen = cohort["selection"]["selection"].get("primary_candidate")
        arm_order = list(dict.fromkeys(["Data", "PDE", chosen, "Data+Smoothing", "FourierCubic"]))
        arms = [a for a in arm_order if a is not None and (seeds[0], a) in paths[case]]
        arrays = {}
        for arm in arms:
            with np.load(paths[case][(seeds[0], arm)], allow_pickle=False) as archive:
                arrays[arm] = dict(archive)
        first = arrays["Data"]
        tags = [k.removesuffix("_target") for k in first if k.endswith("_target")]
        ids = sorted({t.split("_f")[0] for t in tags})
        result["example_figures"][case] = []
        for identifier in ids:
            candidates = [t for t in tags if t.startswith(identifier + "_f")]
            candidates.sort(key=lambda t: -1 if t.endswith("fall") else int(t.rsplit("_f", 1)[1]))
            tag = candidates[len(candidates) // 2]
            field = 0 if case == "ks" else 1
            target = first[tag + "_target"][field]
            for arm in arms:
                if not np.array_equal(arrays[arm][tag + "_target"], first[tag + "_target"]):
                    raise ValueError("fixed supplementary example targets do not match")
            predictions = [arrays[a][tag + "_prediction"][field] for a in arms]
            vmin = min(float(v.min()) for v in [target, *predictions])
            vmax = max(float(v.max()) for v in [target, *predictions])
            error_max = max(float(np.abs(v - target).max()) for v in predictions)
            fig, axes = plt.subplots(
                2, len(arms) + 1, figsize=(12, 4.6), constrained_layout=True, squeeze=False
            )
            for col, (name, values) in enumerate(zip(["Target", *arms], [target, *predictions])):
                im = axes[0, col].imshow(
                    values, origin="lower", aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax
                )
                err = axes[1, col].imshow(
                    np.abs(values - target),
                    origin="lower",
                    aspect="auto",
                    cmap="magma",
                    vmin=0,
                    vmax=max(error_max, 1e-15),
                )
                axes[0, col].set_title(name, fontsize=8)
                axes[1, col].set_xlabel("Spatial index")
                for ax in axes[:, col]:
                    ax.tick_params(labelsize=6)
            axes[0, 0].set_ylabel("Saved time index" if case == "ks" else "Spatial index")
            axes[1, 0].set_ylabel("Absolute error")
            fig.colorbar(im, ax=axes[0, :], label="Physical field value", shrink=0.8)
            fig.colorbar(err, ax=axes[1, :], label="Physical absolute error", shrink=0.8)
            image = savefig(fig, output, f"{case}_{tag}_reconstruction")
            result["example_figures"][case].append(image.name)
            paper.story.append(PageBreak())
            paper.heading(f"Fixed example: {case}, {tag}, source {seeds[0]}")
            paper.figure(
                image,
                "Prospectively fixed first-two-IC examples, sampling draw zero; the middle of the declared evaluation frames for Brusselator, and the full KS trajectory. KS displays u; Brusselator displays the unobserved v field. Shared color limits and absolute-error scales within each figure include every displayed method. Axes use grid indices and field colors use physical units. Examples were not selected by reconstruction quality.",
            )
    return result
