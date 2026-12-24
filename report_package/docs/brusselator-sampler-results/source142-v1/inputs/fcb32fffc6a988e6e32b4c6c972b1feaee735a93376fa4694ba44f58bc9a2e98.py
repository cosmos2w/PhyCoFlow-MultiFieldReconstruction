"""Read-only, selection-conditional stress evidence; never evaluate or choose models."""

import json
import math
from itertools import product
from pathlib import Path

import h5py
import numpy as np
from analyze_canonical import aggregate
from canonical_benchmark import file_sha256
from confirmation_statistics import paired_effect

METADATA = {
    "arm",
    "seed",
    "trajectory",
    "frame",
    "draw",
    "selected_step",
    "native_grid",
    "sensor_layout",
    "sensor_count",
    "noise_std_training_units",
    "layout_seed",
}


def collect_stress(root, *, manifest_sha256, audit_path, audit_sha256, engineering_only=False):
    """Authenticate a previously completed audit and caches; no write/evaluation fallback."""
    root = Path(root).resolve()
    verified = {}

    def verify(path, digest):
        path = Path(path).resolve()
        if file_sha256(path) != digest:
            raise ValueError(f"stress evidence hash mismatch: {path}")
        verified[str(path)] = digest

    def read(path):
        return json.loads(Path(path).read_text())

    verify(audit_path, audit_sha256)
    audit = read(audit_path)
    if (
        audit["status"] != "complete_cache_and_provenance_audit_passed"
        or audit["fresh_confirmation_evaluated"]
    ):
        raise ValueError("completed development audit required")
    verify(root / "manifest.json", manifest_sha256)
    if audit["manifest_sha256"] != manifest_sha256:
        raise ValueError("stress audit must bind the supplied manifest")
    for name in ("progress", "complete"):
        verify(root / f"{name}.json", audit[f"{name}_sha256"])
    manifest, progress, complete = (
        read(root / f"{name}.json") for name in ("manifest", "progress", "complete")
    )
    if not isinstance(engineering_only, bool):
        raise TypeError("explicit Boolean engineering label required")
    if not engineering_only:
        conditions = [
            {
                "name": "canonical",
                "sensors": 32,
                "layout": "on_reference",
                "noise_std": 0.0,
                "layout_seed": 2027,
            }
        ]
        conditions.extend(
            {
                "name": f"n{n}_{layout}_noise{round(100 * noise):02d}",
                "sensors": n,
                "layout": layout,
                "noise_std": noise,
                "layout_seed": 20270017,
            }
            for n, layout, noise in product(
                [16, 32, 64], ["on_reference", "off_reference"], [0.0, 0.01, 0.05]
            )
        )
        if (
            manifest["conditions"] != conditions
            or [source["seed"] for source in manifest["sources"]] != [142, 143, 144, 145, 146]
            or manifest["selected_labels"]
            != [
                "Base",
                "Data",
                "A",
                "B",
                "C",
                "AB",
                "AC",
                "BC",
                "ABC",
                "PDE_assisted",
                "PDE_static",
            ]
            or manifest["expected_total_rows"] != 200640
            or manifest["expected_rows_per_checkpoint_condition_source"] != 192
            or len(audit["metrics"]) != 67
        ):
            raise ValueError(
                "production requires the complete frozen five-source, 19-condition design"
            )
    for path, digest in {
        **manifest["runtime_files"],
        **manifest["dataset_hashes"],
        manifest["selection_path"]: manifest["selection_sha256"],
        manifest["protocol_path"]: manifest["protocol_sha256"],
    }.items():
        verify(path, digest)
    rows_by_condition = {condition["name"]: [] for condition in manifest["conditions"]}
    expected_blocks = [
        (source["seed"], condition["name"])
        for source in manifest["sources"]
        for condition in manifest["conditions"]
    ]
    if (
        [(r["seed"], r["condition"]) for r in progress["completed_conditions"]] != expected_blocks
        or len(set(expected_blocks)) != len(expected_blocks)
        or manifest["status"] != "fixed_before_production_stress_outcomes"
        or complete["status"] != "completed_development_stress_evaluation"
        or complete["manifest_sha256"] != manifest_sha256
        or complete["condition_source_blocks"] != len(expected_blocks)
        or audit["condition_source_blocks"] != len(expected_blocks)
        or any(
            record["fresh_confirmation_evaluated"] or record["scientific_goal_complete"]
            for record in (manifest, complete)
        )
    ):
        raise ValueError("stress requires complete unique development blocks and matching status")
    completed = {
        (record["seed"], record["condition"]): record for record in progress["completed_conditions"]
    }
    cells_by_condition = {name: [] for name in rows_by_condition}
    for source in manifest["sources"]:
        seed, run = source["seed"], Path(source["run"])
        verify(run / "resolved_config.json", source["resolved_config_sha256"])
        resolved = read(run / "resolved_config.json")
        cfg = resolved["config"]
        with h5py.File(source["dataset"], "r") as data:
            if not data.attrs.get("complete") or json.loads(data["metadata/json"][()]).get(
                "role"
            ) in ("confirmation_only", "regime_confirmation_only"):
                raise ValueError("stress report requires completed development data")
            ids = list(map(int, data["splits/validation"][:]))
            frames = list(
                map(
                    int,
                    np.linspace(1, data["fields"].shape[1] - 2, cfg["evaluation_snapshots"]).astype(
                        int
                    ),
                )
            )
            grid = json.loads(data.attrs["grid_shape"])[0]
        cells = list(product([seed], ids, frames, range(cfg["evaluation_draws"])))
        if (
            not ids
            or len(cells) != len(set(cells))
            or len(cells) != manifest["expected_rows_per_checkpoint_condition_source"]
            or cfg["seed"] != seed
        ):
            raise ValueError("stress sampling design does not match source configuration")
        if not engineering_only and (
            ids != list(range(128, 160))
            or frames != [1, 30, 59]
            or grid != 256
            or any(
                cfg[key] != value
                for key, value in {
                    "batch_size": 4,
                    "sampling_steps": 8,
                    "evaluation_draws": 2,
                    "sensor_lattice": 64,
                }.items()
            )
        ):
            raise ValueError("stress production sampling design changed")
        if set(source["checkpoints"]) != set(manifest["selected_labels"]):
            raise ValueError("stress requires all frozen selected labels")
        checkpoints = {info["path"]: info["sha256"] for info in source["checkpoints"].values()}
        for info in source["checkpoints"].values():
            verify(run / info["path"], info["sha256"])
            if not (run / info["path"]).with_name("complete.json").is_file():
                raise ValueError("stress checkpoint is not complete")
        for condition in manifest["conditions"]:
            name = condition["name"]
            folder = root / f"seed{seed}" / name
            record = completed[(seed, name)]
            expected_files = {
                "protocol.json",
                *(path.replace("/", "_") + ".json" for path in checkpoints),
            }
            if (
                set(record["artifacts"]) != expected_files
                or {p.name for p in folder.iterdir()} != expected_files
            ):
                raise ValueError("stress cache files are incomplete or ambiguous")
            for filename, digest in record["artifacts"].items():
                verify(folder / filename, digest)
            protocol = read(folder / "protocol.json")
            required_protocol = {
                "dataset": source["dataset"],
                "dataset_sha256": manifest["dataset_hashes"][source["dataset"]],
                "config_hash": resolved["config_hash"],
                "checkpoints": checkpoints,
                "split": "validation",
                "sensors": condition["sensors"],
                "layout": condition["layout"],
                "noise_std_training_units": condition["noise_std"],
                "layout_seed": condition["layout_seed"],
                "sampling_steps": cfg["sampling_steps"],
                "snapshots": cfg["evaluation_snapshots"],
                "draws": cfg["evaluation_draws"],
                "reference_lattice": cfg["sensor_lattice"],
                "audit_sha256": file_sha256(Path(source["dataset"]).parent / "dns_audit.json"),
            }
            if any(protocol.get(key) != value for key, value in required_protocol.items()):
                raise ValueError("stress protocol differs from frozen source or condition")
            for filename, digest in protocol["source_files"].items():
                verify(Path(__file__).with_name(filename), digest)
            cells_by_condition[name].extend(cells)
            for label, info in source["checkpoints"].items():
                cache = read(folder / (info["path"].replace("/", "_") + ".json"))
                if cache["identity"] != {
                    "protocol_sha256": file_sha256(folder / "protocol.json"),
                    "checkpoint": info["path"],
                }:
                    raise ValueError("stress cache identity mismatch")
                block = cache["rows"]
                if len(block) != len(cells) or {
                    tuple(row[k] for k in ("seed", "trajectory", "frame", "draw")) for row in block
                } != set(cells):
                    raise ValueError("stress rows require complete unique paired sampling cells")
                required = {
                    "arm": info["path"],
                    "seed": seed,
                    "selected_step": info["selected_step"],
                    "native_grid": grid,
                    "sensor_layout": condition["layout"],
                    "sensor_count": condition["sensors"],
                    "noise_std_training_units": condition["noise_std"],
                    "layout_seed": condition["layout_seed"],
                }
                for row in block:
                    if (
                        any(row.get(key) != value for key, value in required.items())
                        or set(row) - METADATA != set(audit["metrics"])
                        or any(
                            isinstance(row[key], bool)
                            or not isinstance(row[key], (int, float))
                            or not math.isfinite(row[key])
                            for key in audit["metrics"]
                        )
                    ):
                        raise ValueError(
                            "stress row condition, step or finite metric schema mismatch"
                        )
                rows_by_condition[name].extend(
                    {**row, "arm": label, "checkpoint_path": row["arm"]} for row in cache["rows"]
                )
            if record["rows"] != len(cells) * len(checkpoints):
                raise ValueError("stress completed block count mismatch")
    total = sum(map(len, rows_by_condition.values()))
    if not total == manifest["expected_total_rows"] == complete["rows"] == audit["rows"]:
        raise ValueError("stress total row count mismatch")
    return {
        "manifest": manifest,
        "audit": audit,
        "complete": complete,
        "rows_by_condition": rows_by_condition,
        "expected_cells": cells_by_condition,
        "verified_files": verified,
        "engineering_only": engineering_only,
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
    }


def summarize_stress(evidence, *, draws=20000):
    """All metrics and all matched Data contrasts; no claim gates or recipe selection."""
    manifest = evidence["manifest"]
    labels, metrics = manifest["selected_labels"], evidence["audit"]["metrics"]
    seeds = [source["seed"] for source in manifest["sources"]]
    if "Data" not in labels or len(set(labels)) != len(labels):
        raise ValueError("stress summary requires distinct labels including matched Data")
    conditions = {}
    for condition in manifest["conditions"]:
        name = condition["name"]
        rows, cells = evidence["rows_by_condition"][name], evidence["expected_cells"][name]
        if {row["arm"] for row in rows} != set(labels):
            raise ValueError("stress summary requires every frozen arm")
        steps = {}
        for label in labels:
            steps[label] = {}
            for seed in seeds:
                values = {
                    row["selected_step"]
                    for row in rows
                    if row["arm"] == label and row["seed"] == seed
                }
                if len(values) != 1 or any(
                    not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in values
                ):
                    raise ValueError(
                        "stress requires one nonnegative checkpoint step per source and arm"
                    )
                steps[label][str(seed)] = next(iter(values))
        contrasts = {}
        for label in labels:
            if label == "Data":
                continue
            contrasts[label] = {
                metric: paired_effect(
                    rows,
                    label,
                    "Data",
                    metric,
                    expected_cells=cells,
                    draws=draws,
                    relative=not metric.endswith("vorticity_correlation"),
                )
                for metric in metrics
            }
        conditions[name] = {
            "condition": condition,
            "contrasts": contrasts,
            "selected_steps": steps,
            "means": {metric: aggregate(rows, metric) for metric in metrics},
            "per_source_means": {
                str(seed): {
                    metric: aggregate([r for r in rows if r["seed"] == seed], metric)
                    for metric in metrics
                }
                for seed in seeds
            },
        }
        print(f"Summarized stress {name}: {len(rows)} rows, {len(metrics)} metrics", flush=True)
    return {
        "conditions": conditions,
        "metrics": metrics,
        "labels": labels,
        "source_seeds": seeds,
        "expected_cells": evidence["expected_cells"],
        "bootstrap_draws": draws,
        "bootstrap_seed": 202709,
        "engineering_only": evidence["engineering_only"],
        "verified_files": evidence["verified_files"],
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
        "interpretation": "Development-only, selection-conditional descriptive crossed-bootstrap intervals; no new selection or confirmatory gates",
    }


def render_stress_report(summary, output):
    """Render all supplied conditions; the pinned collector authenticates production inputs."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from canonical_benchmark import write_json
    from reportlab.platypus import PageBreak
    from scale_report import Manuscript, savefig

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("preserve the existing stress report; choose a new version")
    if not summary["engineering_only"] and (
        summary["source_seeds"] != [142, 143, 144, 145, 146]
        or len(summary["conditions"]) != 19
        or summary["bootstrap_draws"] != 20000
        or len(summary["metrics"]) != 67
    ):
        raise ValueError("production report requires complete five-source stress and 20,000 draws")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "report.json", summary)
    with (output / "means.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "source", "arm", "metric", "mean", "selected_step"])
        for name, block in summary["conditions"].items():
            for source, values in {"all": block["means"], **block["per_source_means"]}.items():
                for metric, arms in values.items():
                    for arm, value in arms.items():
                        writer.writerow(
                            [
                                name,
                                source,
                                arm,
                                metric,
                                value,
                                "mixed/listed_in_report"
                                if source == "all"
                                else block["selected_steps"][arm][source],
                            ]
                        )
    fields = [
        "candidate_mean",
        "reference_mean",
        "absolute_difference",
        "difference_low",
        "difference_high",
        "relative_change",
        "low",
        "high",
        "relative_status",
    ]
    with (output / "contrasts.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "candidate", "reference", "metric", *fields])
        for name, block in summary["conditions"].items():
            for label, metrics in block["contrasts"].items():
                for metric, effect in metrics.items():
                    writer.writerow([name, label, "Data", metric, *[effect[key] for key in fields]])
    names = list(summary["conditions"])
    pretty = [
        "Canonical (original layout)"
        if name == "canonical"
        else name.replace("_reference", "").replace("_noise", " / noise ").replace("_", " / ") + "%"
        for name in names
    ]
    metrics = [
        "normalized_mse",
        "vorticity_relative_l2",
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
        "common64_vorticity_relative_l2",
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
    ]
    titles = [
        "MSE",
        "Native vorticity",
        "Enstrophy",
        "Dissipation abs.",
        "Common-64 vorticity",
        "Vortex overlap",
        "Vorticity tail",
    ]
    focus = [
        label for label in ("B", "ABC", "PDE_assisted", "PDE_static") if label in summary["labels"]
    ]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    def effect(name, label, metric):
        return summary["conditions"][name]["contrasts"][label][metric]

    def value(result, key="relative_change"):
        return np.nan if result[key] is None else 100 * result[key]

    def heatmap(ax, columns, heading):
        array = np.array(
            [[value(effect(name, label, metric)) for label, metric, _ in columns] for name in names]
        )
        limit = max(1.0, float(np.nanmax(np.abs(array))) if np.isfinite(array).any() else 1.0)
        im = ax.imshow(
            array,
            aspect="auto",
            cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd"),
            vmin=-limit,
            vmax=limit,
        )
        ax.set_yticks(range(len(names)), pretty, fontsize=7)
        ax.set_xticks(
            range(len(columns)),
            [title for _, _, title in columns],
            rotation=30,
            ha="right",
            fontsize=7,
        )
        ax.set_title(heading)
        for i, name in enumerate(names):
            for j, (label, metric, _) in enumerate(columns):
                result = effect(name, label, metric)
                marker = (
                    "*"
                    if result["low"] is not None and (result["high"] < 0 or result["low"] > 0)
                    else ""
                )
                ax.text(
                    j,
                    i,
                    (f"{array[i, j]:+.1f}{marker}" if np.isfinite(array[i, j]) else "undef."),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white"
                    if np.isfinite(array[i, j]) and abs(array[i, j]) > 0.65 * limit
                    else "black",
                )
        return im

    fig, axes = plt.subplots(1, 2, figsize=(13, 7.8), constrained_layout=True)
    for ax, label in zip(axes, ("B", "ABC")):
        im = heatmap(
            ax,
            [(label, metric, title) for metric, title in zip(metrics, titles)],
            label + " versus matched Data",
        )
        fig.colorbar(im, ax=ax, shrink=0.55, label="Error change (%)")
    coherence = savefig(fig, output, "coherence_stress")

    def forest(selected_metrics, selected_titles, filename):
        fig, axes = plt.subplots(1, 2, figsize=(11, 8), constrained_layout=True)
        colors = ["#117A8B", "#CC7A00", "#6D597A", "#BA3D42"]
        for ax, metric, title in zip(axes, selected_metrics, selected_titles):
            for j, label in enumerate(focus):
                y = np.arange(len(names)) + (j - (len(focus) - 1) / 2) * 0.17
                for i, name in enumerate(names):
                    result = effect(name, label, metric)
                    if result["low"] is not None:
                        ax.plot(
                            [value(result, "low"), value(result, "high")],
                            [y[i], y[i]],
                            color=colors[j],
                            linewidth=0.7,
                        )
                ax.plot(
                    [value(effect(name, label, metric)) for name in names],
                    y,
                    "o",
                    ms=2.5,
                    color=colors[j],
                    label=label,
                )
            ax.axvline(0, color="black", lw=0.7)
            ax.set_yticks(range(len(names)), pretty, fontsize=7)
            ax.invert_yaxis()
            ax.set_title(title)
            ax.set_xlabel("Error change versus matched Data (%)")
            ax.grid(axis="x", alpha=0.15)
        axes[0].legend(fontsize=7, loc="best")
        return savefig(fig, output, filename)

    accuracy = forest(metrics[:2], titles[:2], "field_accuracy")
    integral = forest(metrics[2:4], titles[2:4], "integral_tradeoffs")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for ax, metric, title in zip(
        axes.flat, [*metrics[4:], "pressure_relative_l2"], [*titles[4:], "Pressure relative L2"]
    ):
        im = heatmap(ax, [(label, metric, label) for label in focus], title)
        fig.colorbar(im, ax=ax, shrink=0.6, label="Error change (%)")
    support = savefig(fig, output, "support_and_pressure")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        [
            "sensor_noisy_rms_model_units",
            "sensor_clean_rms_model_units",
            "measurement_noise_rms_model_units",
        ],
        ["Mismatch to observed sensors", "Mismatch to clean sensors", "Realized measurement noise"],
    ):
        for label in summary["labels"]:
            ax.plot(
                range(len(names)),
                [summary["conditions"][name]["means"][metric][label] for name in names],
                ".-",
                ms=3,
                lw=0.7,
                label=label,
            )
        ax.set_xticks(range(len(names)), [str(i) for i in range(len(names))], fontsize=6)
        ax.set_xlabel("Condition index (table below)")
        ax.set_ylabel("RMS, training-normalized units")
        ax.set_title(title, fontsize=8)
    observation = savefig(fig, output, "observation_consistency")

    paper = Manuscript(output)
    paper.paragraph("Frozen-model robustness of coherence post-training", "TitlePaper")
    if summary["engineering_only"]:
        paper.paragraph("Engineering fixture — synthetic/tiny evidence, not a scientific result.")
    paper.paragraph(
        "Development-only sensor stress in 256 × 256 Kolmogorov sparse reconstruction; not fresh confirmation. "
        "Every observation condition uses the same frozen selected diffusion checkpoints. No stress-data retraining, checkpoint replacement, or new recipe search is performed."
    )
    paper.heading("1. Design and interpretation")
    paper.paragraph(
        f"This report retains {len(names)} conditions, {len(summary['source_seeds'])} source models, {len(summary['labels'])} methods and all {len(summary['metrics'])} computed metrics. "
        "The production design has 32 development trajectories, three interior frames and two diffusion draws per source. "
        "Canonical uses the original observation seed; the 18 stress conditions cross 16/32/64 paired velocity sensors, on/off the reference lattice, and 0/1/5% noise in training-standard-deviation units. Pressure is unobserved."
    )
    paper.paragraph(
        "First average frames and diffusion draws within source–trajectory cells, then average sources and trajectories equally. "
        f"Intervals are two-sided 95% paired crossed source/trajectory percentile intervals ({summary['bootstrap_draws']:,} draws, seed 202709). "
        "They are descriptive, selection-conditional and not multiplicity-protected; five source models do not guarantee interval coverage. "
        "Negative error changes favor the candidate. Correlation uses signed differences, and zero denominators retain differences with undefined ratios."
    )
    paper.figure(
        coherence,
        "Figure 1. B and ABC across every condition. Numbers are percent error changes versus condition-matched Data. A star means the ordinary descriptive interval excludes zero in either direction; it is not a confirmatory gate. Color scales are separate and symmetric, with no clipped extremes.",
    )
    paper.story.append(PageBreak())
    paper.heading("2. Field reconstruction: MSE and native vorticity")
    for label in ("B", "ABC"):
        mse_values = [value(effect(name, label, "normalized_mse")) for name in names]
        vort_values = [value(effect(name, label, "vorticity_relative_l2")) for name in names]
        if all(np.isfinite(mse_values)) and all(np.isfinite(vort_values)):
            paper.paragraph(
                f"Across the complete condition list, {label}'s MSE point changes range from "
                f"{min(mse_values):+.2f}% to {max(mse_values):+.2f}%; native-vorticity error changes range from "
                f"{min(vort_values):+.2f}% to {max(vort_values):+.2f}%. These are descriptive ranges, "
                "not a pooled effect or a robustness gate; the condition-specific uncertainty is shown below."
            )
    paper.paragraph(
        "Observation stress can change both the baseline difficulty and the incremental post-training effect. Compare methods within the same condition; do not pool conditions or interpret a smaller percentage alone as lower absolute error. The complete absolute means, source means and intervals are exported in means.csv and contrasts.csv."
    )
    paper.figure(
        accuracy,
        "Figure 2. B, ABC and both PDE controls versus matched Data. Points show ratios of pooled errors minus one; lines show ordinary 95% paired intervals. Every condition is retained, including uncertainty or degradation. PDE-assisted and snapshot-only PDE are separate comparators, not an assumed upper bound.",
    )
    paper.story.append(PageBreak())
    paper.heading("3. Integral physics and tradeoffs")
    integral_counts = []
    for label in focus:
        effects = [effect(name, label, "enstrophy_relative_error") for name in names]
        lower = sum(item["high"] is not None and item["high"] < 0 for item in effects)
        higher = sum(item["low"] is not None and item["low"] > 0 for item in effects)
        integral_counts.append(f"{label}: {lower} lower-error and {higher} higher-error intervals")
    paper.paragraph(
        f"For enstrophy, the ordinary interval excludes zero in the following counts out of {len(names)} conditions: "
        + "; ".join(integral_counts)
        + ". The remaining intervals include zero. These repeated, correlated conditions are not independent replications."
    )
    paper.paragraph(
        "Enstrophy and dissipation test integrated derivative-sensitive quantities beyond MSE. A favorable native-vorticity error does not guarantee favorable integral errors. All signs and intervals are shown; this development stress analysis neither applies nor changes the separately approved fresh-confirmation guardrail."
    )
    paper.figure(
        integral,
        "Figure 3. Enstrophy relative error and dissipation absolute error, each expressed as percentage change in its mean error. 'Absolute error' names the dissipation metric; the plotted change can be negative. Error reductions are not proof of an exact energy budget or dynamical forecast skill.",
    )
    paper.story.append(PageBreak())
    paper.heading("4. Common support, structures and pressure")
    paper.paragraph(
        "Common-64 vorticity separates shared resolved support from the native high-frequency tail. Vortex overlap uses the fixed source-training RMS threshold; tail error and pressure accuracy remain separate diagnostics. These correlated diagnostics are not independent confirmations. No universal physical improvement is inferred from favorable entries alone."
    )
    paper.figure(
        support,
        "Figure 4. All conditions for shared-support vorticity, vortex localization, vorticity tails and pressure. Stars have the same descriptive meaning as Figure 1. Each panel has its own explicitly labeled symmetric color scale. Full-resolution and common-support quantities are not interchangeable.",
    )
    paper.story.append(PageBreak())
    paper.heading("5. Observation consistency and limitations")
    paper.paragraph(
        "Reconstruction hard-clamps the supplied observations. Thus zero mismatch to noisy sensors is an imposed consistency property, not recovery of the clean field. Clean-sensor mismatch equals the realized observation noise. Positions/noise and diffusion draws are paired across methods; off-reference positions and nested sensor counts are implementation-tested, not independently identifiable from scalar metric caches."
    )
    paper.figure(
        observation,
        "Figure 5. Absolute sensor diagnostics for every method (overlapping curves are retained). The horizontal condition index follows the complete table below. Noise is expressed in source-training normalization units, not percent of each target snapshot.",
    )
    paper.table(
        ["Index / condition", "Sensors / layout", "Noise std. / layout seed"],
        [
            [
                f"{i}" + (" (canonical)" if name == "canonical" else ""),
                f"{block['condition']['sensors']} / {block['condition']['layout']}",
                f"{block['condition']['noise_std']} / {block['condition']['layout_seed']}",
            ]
            for i, (name, block) in enumerate(summary["conditions"].items())
        ],
    )
    paper.story.append(PageBreak())
    paper.heading("6. Frozen steps and scope of evidence")
    paper.table(
        ["Method", "Selected step by source (source: step)"],
        [
            [
                label,
                "; ".join(
                    f"{seed}: {step}"
                    for seed, step in summary["conditions"][names[0]]["selected_steps"][
                        label
                    ].items()
                ),
            ]
            for label in summary["labels"]
        ],
    )
    paper.paragraph(
        "Any zero-step selection is retained as a no-op, not a successful refinement. The main development final-checkpoint sensitivity and matched-coefficient deletion and ensemble-size controls are separate reports; they do not become alternate stress checkpoints. "
        "The first three source models participated in method selection; two additional sources are a limited replication. The full per-source metric export exposes all five sources without outlier deletion."
    )
    paper.paragraph(
        "Here B is the current calibrated full-complex spectral relation plus cross-band energy-covariance objective (no explicit log-power component), not the historical exploratory B_F* variant. ABC directly averages the enabled calibrated A/B/C losses under its selected total weight; it is not FlowOPD specialist distillation. "
        "Frozen diffusion sampling and data supervision are unchanged across observation conditions."
    )
    paper.paragraph(
        "This report is a robustness diagnostic on already-used development states. It does not establish the fresh usefulness, PDE non-inferiority or incremental ABC claims; it does not demonstrate universal ABC necessity, 512-grid reconstruction, forecast accuracy or success in unknown-PDE systems. "
        "The separate untouched 64-trajectory confirmation must use the approved locked ordered analysis before deciding whether to extend training to Brusselator and KS."
    )
    paper.finish()
