"""Complete crossed-source smoothing evidence; development diagnostics, not confirmation."""

import hashlib
import json
import math
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import torch
from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_metrics import periodic_resample, static_measures
from structure_controls import structure_measures

from phycoflow_reconstruction.data.normalization import FieldNormalizer


def verified_structure_rows(runs, checkpoints):
    """Read existing complete validation caches; never create missing evaluations."""
    runs = [Path(run).resolve() for run in runs]
    if not runs or len(set(runs)) != len(runs) or not checkpoints:
        raise ValueError("distinct nonempty source runs and checkpoint requests required")
    if any(not isinstance(value, bool) for value in checkpoints.values()):
        raise ValueError("explicit Boolean smoothing choice required")
    source_files = {
        name: file_sha256(Path(__file__).with_name(name))
        for name in (
            "scale_structure_evaluate.py",
            "structure_controls.py",
            "scale_metrics.py",
            "physical_metrics.py",
            "scale_model.py",
        )
    }
    rows, provenance, all_cells, seeds = [], [], set(), set()
    common_cfg, metric_keys = None, None
    reference_fractions = {}
    for run in runs:
        resolved = json.loads((run / "resolved_config.json").read_text())
        cfg = resolved["config"]
        scientific_cfg = {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}}
        if cfg["seed"] in seeds or (common_cfg is not None and scientific_cfg != common_cfg):
            raise ValueError("distinct seeds with the same scientific configuration required")
        common_cfg = scientific_cfg
        seeds.add(cfg["seed"])
        dataset = PROJECT / cfg["dataset"]
        stat = dataset.stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            resolved["dataset_size"],
            resolved["dataset_mtime_ns"],
        ):
            raise ValueError("source dataset identity changed")
        audit_path = dataset.parent / "dns_audit.json"
        rms = json.loads(audit_path.read_text())["vorticity_train_rms"]
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError("positive finite training-only structure threshold required")
        with h5py.File(dataset, "r") as handle:
            n, m = json.loads(handle.attrs["grid_shape"])
            dataset_metadata = json.loads(handle["metadata/json"][()])
            if n != m or not handle.attrs.get("complete", False):
                raise ValueError("completed square DNS required")
            trajectories = list(map(int, handle["splits/validation"][:]))
            frames = np.linspace(
                1, handle["fields"].shape[1] - 2, cfg["evaluation_snapshots"]
            ).astype(int)
        cells = set(
            product([cfg["seed"]], trajectories, map(int, frames), range(cfg["evaluation_draws"]))
        )
        if not cells:
            raise ValueError("complete nonempty validation sampling required")
        all_cells.update(cells)
        if metric_keys is None:
            reference = torch.zeros(1, 3, n, n, dtype=torch.float64)
            normalizer = FieldNormalizer.identity(3)
            metrics = static_measures(reference, reference, normalizer)
            common = min(64, n)
            metrics.update(
                {
                    f"common{common}_{key}": value
                    for key, value in static_measures(
                        periodic_resample(reference, common),
                        periodic_resample(reference, common),
                        normalizer,
                    ).items()
                }
            )
            metrics.update(structure_measures(reference, reference, train_vorticity_rms=rms))
            metric_keys = set(metrics) | {"observation_rms_model_units"}
        for name, smoothing in checkpoints.items():
            path = (run / name).resolve()
            if not path.is_relative_to(run) or not path.with_name("complete.json").exists():
                raise ValueError("completed checkpoint inside the declared run required")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            step = checkpoint["step"]
            if (
                checkpoint["config_hash"] != resolved["config_hash"]
                or not isinstance(step, int)
                or step < 0
            ):
                raise ValueError("checkpoint configuration/step mismatch")
            completion = json.loads(path.with_name("complete.json").read_text())
            if "post_hash" in completion:
                protocol = json.loads((path.parent.parent / "protocol.json").read_text())
                source_hash = file_sha256(run / "Base/best.pt")
                if (
                    hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
                    != completion["post_hash"]
                    or completion["source_hash"] != source_hash
                    or checkpoint["source_hash"] != source_hash
                    or protocol["source_hash"] != source_hash
                    or protocol["config_hash"] != resolved["config_hash"]
                    or step
                    != (
                        completion["selected_step"]
                        if path.name == "best.pt"
                        else completion["steps"]
                    )
                ):
                    raise ValueError("post-training checkpoint/source/completion mismatch")
            del checkpoint
            controls = [["identity", None, False]]
            if smoothing:
                controls += [
                    [f"lp{cutoff}_{'clamped' if clamp else 'free'}", cutoff, clamp]
                    for cutoff in (8, 16, 32, 64)
                    if cutoff <= n // 2
                    for clamp in (False, True)
                ]
            identity = {
                "checkpoint_hash": file_sha256(path),
                "config_hash": resolved["config_hash"],
                "audit_hash": file_sha256(audit_path),
                "split": "validation",
                "controls": controls,
                "source_files": source_files,
            }
            cache = (
                run
                / "structure_evaluation"
                / f"{name.replace('/', '_')}_validation_smooth{int(smoothing)}.json"
            )
            record = json.loads(cache.read_text())
            if record["identity"] != identity:
                raise ValueError("structure evaluation provenance mismatch")
            block = record["rows"]
            expected = {(control[0], *cell) for control in controls for cell in cells}
            observed = {
                (r["control"], r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in block
            }
            if observed != expected or len(observed) != len(block):
                raise ValueError("complete unique paired structure-control cells required")
            metadata = {"arm", "control", "seed", "trajectory", "frame", "draw", "selected_step"}
            for row in block:
                if row["arm"] != name or row["selected_step"] != step:
                    raise ValueError("structure row checkpoint/step mismatch")
                if set(row) != metadata | metric_keys or any(
                    isinstance(row[key], bool)
                    or not isinstance(row[key], (int, float))
                    or not math.isfinite(row[key])
                    for key in metric_keys
                ):
                    raise ValueError("complete finite structure metric schema required")
                sensor = row["observation_rms_model_units"]
                if sensor < 0 or (
                    (row["control"] == "identity" or row["control"].endswith("_clamped"))
                    and sensor > 1e-12
                ):
                    raise ValueError("observation-preserving control violates sensor contract")
                for metric in metric_keys:
                    if metric.endswith("reference_vorticity_tail_fraction"):
                        key = (row["trajectory"], row["frame"], metric)
                        value = row[metric]
                        if not 0 <= value <= 1 or (
                            key in reference_fractions
                            and not math.isclose(
                                value, reference_fractions[key], rel_tol=0, abs_tol=1e-12
                            )
                        ):
                            raise ValueError(
                                "paired reference tail regions differ across controls or sources"
                            )
                        reference_fractions[key] = value
            rows.extend(block)
            provenance.append(
                {
                    "run": str(run),
                    "checkpoint": name,
                    "checkpoint_sha256": identity["checkpoint_hash"],
                    "evaluation": str(cache),
                    "evaluation_sha256": file_sha256(cache),
                    "audit_sha256": identity["audit_hash"],
                    "reference_grid": n,
                    "reynolds": dataset_metadata["Re"],
                    "identity": identity,
                }
            )
    return rows, provenance, all_cells


def build_cohort_report(
    runs, output, *, data_arm="post_mechanism_v1/Data/Data/best.pt", trained=None
):
    """Report a shared filter choice and every requested complete-source method."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze_canonical import aggregate, paired_ratio_interval
    from reportlab.platypus import PageBreak
    from scale_report import Manuscript, savefig
    from scale_smoothing_report import select_smoothing_controls

    focus = "B_relF_v1 (GN)"
    if trained is None:
        trained = {
            "B_F* (fixed scale)": "post_mechanism_v1/full_complex_p1_b0/B_fourier_w0.1/best.pt",
            "Power only (fixed scale)": "post_mechanism_v1/power_only/B_fourier_w0.1/best.pt",
            "PDE (historical)": "post_v1/PDE_w1/best.pt",
            "ABC_F* (historical)": "post_fourier_v1/ABC_fourier_w0.1/best.pt",
            focus: "post_mechanism_gn_v1/full_complex_p0_b1/B_fourier_w0.1/best.pt",
        }
    if (
        focus not in trained
        or len(set(trained.values()) | {data_arm, "Base/best.pt"}) != len(trained) + 2
    ):
        raise ValueError(
            "distinct Data/Base/trained paths including the declared focus are required"
        )
    output = Path(output)
    checkpoints = {"Base/best.pt": True, data_arm: True, **{p: False for p in trained.values()}}
    loaded, provenance, cells = verified_structure_rows(runs, checkpoints)
    selection = select_smoothing_controls(
        [r for r in loaded if r["arm"] in {"Base/best.pt", data_arm}], data_arm=data_arm
    )
    rows = [{**r, "arm": r["arm"] + "::" + r["control"]} for r in loaded]
    metadata = {"arm", "control", "seed", "trajectory", "frame", "draw", "selected_step"}
    all_metrics = sorted(set(rows[0]) - metadata)
    summary = {metric: aggregate(rows, metric) for metric in all_metrics}
    common_metric = next(
        k for k in all_metrics if k.startswith("common") and k.endswith("_vorticity_relative_l2")
    )
    metrics = [
        "normalized_mse",
        "vorticity_relative_l2",
        common_metric,
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
        "divergence_rms",
        "pressure_poisson_rms",
    ]
    titles = [
        "MSE",
        "Vorticity",
        "Common-support vorticity",
        "Enstrophy",
        "Dissipation",
        "Vortex overlap 2σ",
        "Tail contribution",
        "Divergence",
        "Pressure defect",
    ]
    selected = {}
    for label, arm in (("Base", "Base/best.pt"), ("Data", data_arm)):
        selected[label] = arm + "::identity"
        for mode in ("free", "clamped"):
            control = selection[arm][mode]
            if control is not None:
                selected[f"{label}: {control}"] = arm + "::" + control
    selected.update({label: arm + "::identity" for label, arm in trained.items()})
    references = {
        "Data": data_arm + "::identity",
        "Data clamped": data_arm + "::" + selection[data_arm]["clamped"],
    }

    def contrast(candidate, reference, metric):
        a, b = summary[metric][candidate], summary[metric][reference]
        record = {"candidate_mean": a, "reference_mean": b}
        if b == 0:
            return {
                **record,
                "relative_change": None,
                "low": None,
                "high": None,
                "status": "ratio undefined: zero reference mean",
            }
        return {
            **record,
            **paired_ratio_interval(rows, candidate, reference, metric),
            "status": "descriptive",
        }

    comparisons = {
        label: {
            ref_label: {metric: contrast(arm + "::identity", ref, metric) for metric in metrics}
            for ref_label, ref in references.items()
        }
        for label, arm in trained.items()
    }
    source_seeds = sorted({cell[0] for cell in cells})
    per_seed = {}
    for seed in source_seeds:
        subset = [row for row in rows if row["seed"] == seed]
        per_seed[str(seed)] = {metric: aggregate(subset, metric) for metric in all_metrics}
    evidence = {
        "source_seeds": source_seeds,
        "cells_per_method": len(cells),
        "selection": selection,
        "trained": trained,
        "focus": focus,
        "records": provenance,
        "fresh_confirmation_evaluated": False,
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "scale_smoothing_cohort.py",
                "scale_smoothing_report.py",
                "scale_report.py",
                "analyze_canonical.py",
            )
        },
        "interval_policy": "2000 paired crossed source/trajectory draws, seed 202709; descriptive after development selection",
        "original_B_scope": "Original B has a separate single-source supplement; not pooled into this cohort",
    }
    manifest = output / "provenance.json"
    if manifest.exists() and json.loads(manifest.read_text()) != evidence:
        raise ValueError("cohort evidence changed; preserve the previous report")
    write_json(manifest, evidence)
    write_json(
        output / "selection.json",
        {
            "selection": selection,
            "source_seeds": source_seeds,
            "rule": "shared minimum validation vorticity within 5% Data MSE, free/clamped separate",
        },
    )
    write_json(output / "comparisons.json", comparisons)
    write_json(output / "summary.json", summary)
    write_json(output / "per_source_summary.json", per_seed)
    with (output / "validation_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    matrix = np.array(
        [
            [
                100 * (summary[m][arm] / summary[m][references["Data"]] - 1)
                if summary[m][references["Data"]]
                else np.nan
                for m in metrics
            ]
            for arm in selected.values()
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 5.3), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.85")
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-30, vmax=30, aspect="auto")
    ax.set_xticks(range(len(metrics)), titles, rotation=40, ha="right")
    ax.set_yticks(range(len(selected)), list(selected))
    for i in range(len(selected)):
        for j in range(len(metrics)):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:+.1f}" if np.isfinite(value) else "n/a",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(value) > 22 else "black",
            )
    ax.set_title("Cohort mean error change versus matched Data (%)")
    fig.colorbar(im, ax=ax, label="Negative is better; color saturates at ±30%")
    heat = savefig(fig, output, "cohort_error_tradeoffs")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True, constrained_layout=True)
    for ax, (ref_label, values) in zip(axes, comparisons[focus].items()):
        for i, metric in enumerate(metrics):
            r = values[metric]
            if r["relative_change"] is None:
                ax.text(0, i, "undefined ratio", fontsize=7)
            else:
                ax.hlines(i, 100 * r["low"], 100 * r["high"], color="#117A8B", lw=2)
                ax.plot(100 * r["relative_change"], i, "o", color="#117A8B", ms=4)
        ax.axvline(0, ls="--", color="0.4", lw=0.8)
        ax.set(
            title=f"{focus} versus {ref_label}",
            xlabel="Error change (%)",
            ylim=(len(metrics) - 0.5, -0.5),
        )
    axes[0].set_yticks(range(len(metrics)), titles)
    forest = savefig(fig, output, "selected_B_contrasts")

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.1), constrained_layout=True)
    cutoffs = sorted(
        {int(r["control"].split("_")[0][2:]) for r in rows if r["control"] != "identity"}
    )
    for label, arm, color in (("Base", "Base/best.pt", "#117A8B"), ("Data", data_arm, "#CA6702")):
        for mode, style in (("free", "--"), ("clamped", "-")):
            for ax, metric, title in zip(
                axes,
                [
                    "vorticity_relative_l2",
                    "enstrophy_relative_error",
                    "observation_rms_model_units",
                ],
                ["Vorticity error", "Enstrophy error", "Sensor discrepancy"],
            ):
                ax.plot(
                    cutoffs,
                    [summary[metric][arm + f"::lp{c}_{mode}"] for c in cutoffs],
                    style + "o",
                    color=color,
                    ms=4,
                    label=f"{label} {mode}",
                )
                ax.set_xscale("log", base=2)
                ax.set(title=title, xlabel="Axis cutoff")
    axes[0].legend(frameon=False, fontsize=7)
    curves = savefig(fig, output, "cohort_filter_tradeoffs")

    paper = Manuscript(output)
    paper.paragraph("Physical structures or spectral cleanup?", "TitlePaper")
    paper.paragraph(
        "A crossed-source validation study of spectral post-training and sensor-preserving filters."
    )
    cfg = json.loads((Path(provenance[0]["run"]) / "resolved_config.json").read_text())["config"]
    paper.paragraph(
        f"Kolmogorov snapshots on a {provenance[0]['reference_grid']} × {provenance[0]['reference_grid']} grid, "
        f"Re={provenance[0]['reynolds']:g}, with {cfg['sensors']} colocated velocity-sensor locations; "
        f"pressure is unmeasured. Sampling uses {cfg['sampling_steps']} denoising steps. "
        f"The post-training budget is {cfg['post_steps']} updates per recipe. No forecasting is evaluated."
    )
    paper.paragraph(
        f"Source seeds {', '.join(map(str, source_seeds))}; {len(cells)} paired predictions per method/control. "
        "These are development results, not fresh-test confirmation. Each source-trajectory cell averages "
        "its frames and diffusion draws before equal-weight aggregation. Pixels and draws are not independent source models."
    )
    paper.paragraph(
        "Choose one shared free and one shared clamped filter for each of Base and Data, minimizing validation "
        "vorticity error within 5% of unfiltered Data MSE. Clamped filters restore every observed value; "
        "free filters change the observation contract. All candidate cutoffs remain in the CSV."
    )
    paper.figure(
        heat,
        "Figure 1. Selected filters and the complete requested trained cohort. Negative changes favor the row method. "
        "Color saturates at ±30%; printed values are untruncated. Gray n/a cells mean a zero comparator, not missing measurements. "
        "Historical PDE/ABC_F* settings are not the ongoing matched Stage-II search.",
    )
    paper.story.append(PageBreak())
    paper.heading("1. What the selected spectral variant adds")
    paper.figure(
        forest,
        "Figure 2. Paired crossed source/trajectory percentile intervals (2,000 draws; 95%). "
        "Intervals condition on the already selected B design and filters and do not account for selection uncertainty. "
        "With few source models they are approximate descriptive intervals, not multiplicity-adjusted superiority tests.",
    )
    paper.paragraph(
        "B_relF_v1 uses full Fourier support, complex same-mode relationships and cross-band energy covariance, "
        "without explicit log-power matching. GN denotes the Stage-I gradient-calibrated recipe at lambda=0.1. "
        "It is not a claim that this is the final Stage-II-selected weight. Paired dense training references remain required."
    )
    paper.paragraph(
        "The historical PDE arm uses DNS-assisted instantaneous temporal derivatives, not snapshot-only constraints. "
        "The B_F* anchor and B_relF_v1 change multiple descriptor components at once. "
        "These rows alone cannot isolate the effects of power matching or cross-band relationships; "
        "the separately reported factorial ablations address that question."
    )
    for ref_label in references:
        parts = []
        for metric, title in zip(metrics, titles):
            r = comparisons[focus][ref_label][metric]
            if r["relative_change"] is not None:
                parts.append(f"{title} {100 * r['relative_change']:+.2f}%")
        paper.paragraph(f"{focus} versus {ref_label}: " + "; ".join(parts) + ".")
    paper.paragraph(
        "A better vorticity score does not imply better integral quantities or spatial localization. "
        "Beating unfiltered Data does not establish superiority over cheap observation-consistent filtering; "
        "conversely, mixed filter comparisons do not prove that the trained model only smooths. "
        "Every unfavorable endpoint and source remains in the exported evidence."
    )
    paper.story.append(PageBreak())
    paper.heading("2. Filter trade-offs and reproducibility")
    paper.figure(
        curves,
        "Figure 3. All available cutoffs, pooled with equal source-trajectory weights. "
        "Restoring sparse observations can reintroduce fine-scale defects. These are inference-only transformations, "
        "not new trained models. Sensor discrepancy is reported in normalized model units.",
    )
    paper.paragraph(
        "Signed-vorticity excursion overlap compares positive/negative regions at one and two training-only RMS thresholds. "
        "Error is one minus intersection-over-union, with zero for two empty regions. The tail contribution uses reference-defined "
        "two-RMS regions and total reference vorticity energy; it is not conditional-tail RMSE. Common-support results "
        "apply the same Fourier restriction to prediction and reference. Thresholds are unchanged across sources and controls."
    )
    paper.paragraph(
        "Original graph B was evaluated in the earlier single-source supplement and is not pooled here as if it had "
        "a complete crossed-source cohort. The complete-case reader rejects missing controls/cells, mismatched checkpoints, "
        "changed audited thresholds, incomplete/nonfinite metrics and inconsistent reference-tail regions. Legacy cache "
        "identities bind their five named implementation modules; they are not a complete runtime/environment attestation."
    )
    paper.paragraph(
        "provenance.json binds every source cache/checkpoint/audit and reporting source. summary.json and per_source_summary.json "
        "retain all measured quantities, including diagnostics not plotted; validation_rows.csv retains all control-level rows. "
        "comparisons.json provides absolute means and descriptive intervals. Undefined zero-reference ratios remain explicit. "
        "The main fresh confirmation, wider robustness tests and conditional subsequent systems remain separate and incomplete."
    )
    paper.finish()
    return evidence


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(4)
    build_cohort_report(**vars(parser.parse_args()))
