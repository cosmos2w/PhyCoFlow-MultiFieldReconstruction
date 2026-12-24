"""Descriptive fixed-coefficient deletion effects; no retuning or necessity gate."""

import math
from numbers import Integral
from pathlib import Path

from analyze_canonical import aggregate
from confirmation_statistics import paired_effect, paired_sensitivity

METADATA = {"arm", "seed", "trajectory", "frame", "draw", "selected_step", "native_grid"}
PRIMARY_METRICS = (
    "normalized_mse",
    "vorticity_relative_l2",
    "enstrophy_relative_error",
    "energy_dissipation_absolute_error",
)


def summarize_deletions(rows, names, *, expected_cells, selection_seeds, final_step, draws=20000):
    """Compare ABC with every fixed-coefficient deletion on exactly paired cells."""
    rows, cells = list(rows), list(expected_cells)
    if (
        set(names) != {"Base", "Data", "ABC", "A", "B", "C", "AB", "AC", "BC"}
        or len(set(names.values())) != 9
    ):
        raise ValueError("all six deletions and distinct Base/Data/ABC anchors required")
    if not isinstance(final_step, Integral) or isinstance(final_step, bool) or final_step <= 0:
        raise ValueError("positive integer fixed final step required")
    paths = {
        "selected": names,
        "final": {
            label: path if label == "Base" else str(Path(path).with_name("last.pt"))
            for label, path in names.items()
        },
    }
    if not rows or {row["arm"] for row in rows} != {
        path for stage in paths.values() for path in stage.values()
    }:
        raise ValueError("complete selected/final deletion checkpoint set required")
    metrics = sorted(set(rows[0]) - METADATA)
    if not set(PRIMARY_METRICS) <= set(metrics) or any(
        set(row) - METADATA != set(metrics)
        or any(
            not isinstance(row[key], (int, float))
            or isinstance(row[key], bool)
            or not math.isfinite(row[key])
            for key in metrics
        )
        for row in rows
    ):
        raise ValueError("complete finite common metric schema required")
    common = [
        key
        for key in metrics
        if key.startswith("common") and key.endswith("_vorticity_relative_l2")
    ]
    if len(common) != 1:
        raise ValueError("one common-support vorticity diagnostic required")
    plotted = [*PRIMARY_METRICS, common[0]]
    seeds = sorted({cell[0] for cell in cells})
    if (
        not selection_seeds
        or len(set(selection_seeds)) != len(selection_seeds)
        or not set(selection_seeds) <= set(seeds)
    ):
        raise ValueError("retain the complete original source-selection cohort")
    cohorts = {"selection": sorted(selection_seeds)}
    additional = sorted(set(seeds) - set(selection_seeds))
    if additional:
        cohorts["additional"] = additional
    contrasts, steps = {}, {}
    for stage, mapping in paths.items():
        steps[stage], contrasts[stage] = {}, {}
        for label, path in mapping.items():
            steps[stage][label] = {}
            for seed in seeds:
                selected_steps = {
                    row["selected_step"]
                    for row in rows
                    if row["seed"] == seed and row["arm"] == path
                }
                if len(selected_steps) != 1 or any(
                    not isinstance(step, Integral) or isinstance(step, bool) or step < 0
                    for step in selected_steps
                ):
                    raise ValueError("one nonnegative checkpoint step per source required")
                step = next(iter(selected_steps))
                if stage == "final" and label != "Base" and step != final_step:
                    raise ValueError(
                        "all final anchors and deletions must share the fixed final step"
                    )
                steps[stage][label][str(seed)] = int(step)
            if label != "ABC":
                contrasts[stage][label] = {
                    metric: paired_effect(
                        rows, mapping["ABC"], path, metric, expected_cells=cells, draws=draws
                    )
                    for metric in plotted
                }
    removed = {"A": "BC", "B": "AC", "C": "AB"}
    sensitivity = {
        family: {
            metric: paired_sensitivity(
                rows,
                paths["final"]["ABC"],
                paths["final"][subset],
                metric,
                expected_cells=cells,
                source_cohorts=cohorts,
                draws=draws,
            )
            for metric in PRIMARY_METRICS
        }
        for family, subset in removed.items()
    }
    return {
        "paths": paths,
        "metrics": metrics,
        "plotted_metrics": plotted,
        "means": {metric: aggregate(rows, metric) for metric in metrics},
        "per_source_means": {
            str(seed): {
                metric: aggregate([row for row in rows if row["seed"] == seed], metric)
                for metric in metrics
            }
            for seed in seeds
        },
        "source_seeds": seeds,
        "source_cohorts": cohorts,
        "steps": steps,
        "contrasts": contrasts,
        "removal_sensitivity": sensitivity,
        "removed_families": removed,
        "expected_cells": sorted(cells),
        "rows_per_checkpoint": len(cells),
        "bootstrap_draws": draws,
        "primary_checkpoint": "last.pt",
        "secondary_checkpoint": "best.pt",
        "final_step": int(final_step),
        "fresh_confirmation_evaluated": False,
        "necessity_claim_established": False,
        "scientific_goal_complete": False,
        "interpretation": "ABC minus each fixed-coefficient comparator; negative error change favors ABC. Development-only descriptive effects, not independent optimized recipes or a necessity claim.",
    }


def render_deletion_report(summary, output, *, abc_weight, engineering_only=False):
    """Render all fixed-coefficient contrasts without selecting favorable deletions."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from canonical_benchmark import write_json
    from reportlab.platypus import PageBreak
    from scale_report import Manuscript, savefig

    output = Path(output)
    if (output / "manuscript.pdf").exists() or (output / "report.json").exists():
        raise FileExistsError("preserve existing deletion report")
    if not isinstance(engineering_only, bool):
        raise TypeError("explicit Boolean engineering flag required")
    if isinstance(abc_weight, bool) or not math.isfinite(abc_weight) or abc_weight <= 0:
        raise ValueError("positive finite ABC weight required")
    if not engineering_only and (
        summary["source_seeds"] != [142, 143, 144, 145, 146]
        or summary["rows_per_checkpoint"] != 960
        or summary["final_step"] != 200
    ):
        raise ValueError("complete five-source production deletion design required")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    metrics = summary["plotted_metrics"]
    titles = [
        "MSE",
        "Native vorticity",
        "Enstrophy",
        "Dissipation abs.",
        metrics[-1].split("_")[0].replace("common", "Common-") + " vorticity",
    ]
    labels = ["Data", "Base", "A", "B", "C", "AB", "AC", "BC"]

    def pct(effect, key="relative_change"):
        return np.nan if effect[key] is None else 100 * effect[key]

    fig, axes = plt.subplots(1, 5, figsize=(10, 4.2), constrained_layout=True)
    for ax, metric, title in zip(axes, metrics, titles):
        for i, label in enumerate(labels):
            effect = summary["contrasts"]["final"][label][metric]
            point, lo, hi = [pct(effect, key) for key in ("relative_change", "low", "high")]
            if np.isfinite(point):
                ax.plot(point, i, "o", color="#117A8B", ms=3)
            if np.isfinite([lo, hi]).all():
                ax.plot([lo, hi], [i, i], color="#117A8B", lw=0.8)
            else:
                ax.text(
                    0.02, i, "ratio CI undefined", transform=ax.get_yaxis_transform(), fontsize=5
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color=".6", lw=0.6)
        ax.set(title=title, xlabel="ABC error change (%)")
    primary = savefig(fig, output, "final_deletions")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for ax, metric, title in zip(axes, PRIMARY_METRICS[:2], titles[:2]):
        for stage, marker in (("selected", "o"), ("final", "^")):
            ax.plot(
                range(len(labels)),
                [pct(summary["contrasts"][stage][label][metric]) for label in labels],
                marker + "-",
                lw=0.7,
                ms=4,
                label=stage,
            )
        ax.axhline(0, color=".6", lw=0.6)
        ax.set_xticks(range(len(labels)), labels)
        ax.set(title=title, xlabel="Comparator", ylabel="ABC error change (%)")
        ax.legend(frameon=False)
    stopping = savefig(fig, output, "deletion_stopping")
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.3), constrained_layout=True)
    for ax, metric, title in zip(axes.flat, PRIMARY_METRICS, titles[:4]):
        for family, subset in summary["removed_families"].items():
            result = summary["removal_sensitivity"][family][metric]
            ax.plot(
                range(len(summary["source_seeds"])),
                [pct(result["per_source"][str(seed)]) for seed in summary["source_seeds"]],
                "o-",
                ms=3,
                lw=0.8,
                label=f"ABC vs {subset} (remove {family})",
            )
        ax.axhline(0, color=".6", lw=0.6)
        ax.set_xticks(range(len(summary["source_seeds"])), summary["source_seeds"])
        ax.set(title=title, xlabel="Source seed", ylabel="ABC error change (%)")
    axes.flat[0].legend(frameon=False, fontsize=6)
    sources = savefig(fig, output, "removal_sources")
    for filename, grouped in (
        ("all_metrics.csv", {"all": summary["means"]}),
        ("source_metrics.csv", summary["per_source_means"]),
    ):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source", "stage", "method", "checkpoint", *summary["metrics"]])
            for seed, means in grouped.items():
                for stage, mapping in summary["paths"].items():
                    for label, path in mapping.items():
                        writer.writerow(
                            [
                                seed,
                                stage,
                                label,
                                path,
                                *[means[metric][path] for metric in summary["metrics"]],
                            ]
                        )
    paper = Manuscript(output)
    paper.paragraph("What changes when a coherence family is removed?", "TitlePaper")
    paper.paragraph(
        "Engineering fixture — not scientific efficacy evidence"
        if engineering_only
        else "Five-source Kolmogorov fixed-coefficient deletion supplement"
    )
    paper.paragraph(
        f"Development-only evidence; not a necessity claim. Shared ABC lambda = {abc_weight:g}; each retained family keeps its original calibrated coefficient lambda/3. Singles use total weight {abc_weight / 3:g}; pairs use {2 * abc_weight / 3:g}. No subset recalibration or new weight selection is performed."
    )
    paper.paragraph(
        f"Primary checkpoints use the same final step {summary['final_step']}; selected checkpoints are a separate stopping sensitivity. The cohort has {len(summary['source_seeds'])} source labels and {summary['rows_per_checkpoint']} paired predictions per checkpoint. Base is the unchanged source, not a final-step continuation. Dense paired reference states and native diffusion retention remain in the training objective."
    )
    paper.heading("1. Fixed-final physical effects")
    paper.figure(
        primary,
        "Figure 1. ABC compared with Data, Base and every deletion. Negative error change favors ABC. AB removes C, AC removes B and BC removes A. Ratios use comparator means; undefined ratio intervals are not evidence of benefit.",
    )
    paper.paragraph(
        f"Intervals use {summary['bootstrap_draws']:,} paired crossed source/trajectory bootstrap draws, seed 202709, with frames and diffusion draws averaged within cells. These approximate 95% intervals are descriptive, selection-conditional and not multiplicity-adjusted. Five-source coverage is not guaranteed; no source is excluded."
    )
    paper.story.append(PageBreak())
    paper.heading("2. Stopping and source sensitivity")
    paper.figure(
        stopping,
        "Figure 2. Selected ABC versus selected comparators and final ABC versus final comparators. Different stopping rules are not mixed. Lines identify each rule across categorical comparators; they are not dose-response curves.",
    )
    paper.figure(
        sources,
        "Figure 3. Fixed-final one-family removals, source by source. Lines identify recipes, not time. All source-cohort and leave-one-source-out intervals for these removals are retained in report.json.",
    )
    paper.paragraph(
        "All selected steps, including zero-update choices, and every static metric remain in the numerical supplement. This diagnostic holds retained coefficients fixed but cannot hold optimizer dynamics or gradient clipping fixed. It is an ablation of the training procedure, not an additive decomposition of reconstruction error or proof of universal synergy. Independently selected single/pair recipes, structures/extremes, robustness and fresh confirmation require their separate evidence. No fresh confirmation result is used here."
    )
    paper.finish()
    write_json(
        output / "report.json",
        {**summary, "abc_weight": abc_weight, "engineering_only": engineering_only},
    )


def collect_deletion_rows(runs, selection_path, *, engineering_only=False):
    """Read completed controls only; verify retained coefficients and their lineage."""
    import hashlib
    import json
    from tempfile import TemporaryDirectory

    import h5py
    import torch
    from canonical_benchmark import PROJECT, file_sha256
    from scale_family_report import freeze_validation_selection, verified_validation_rows
    from scale_family_run import candidate_grid
    from scale_metrics import static_measures

    from phycoflow_reconstruction.data.normalization import FieldNormalizer

    if not isinstance(engineering_only, bool):
        raise TypeError("explicit Boolean engineering flag required")
    runs, selection_path = [Path(run).resolve() for run in runs], Path(selection_path).resolve()
    evidence = json.loads(selection_path.read_text())
    selection = evidence["selection"]
    if (
        selection["status"] != "selected_on_validation_only"
        or evidence["fresh_confirmation_evaluated"] is not False
    ):
        raise ValueError("verified development-only selection required")
    selection_runs = [Path(row["run"]).resolve() for row in evidence["source_manifests"]]
    if not runs or len(set(runs)) != len(runs) or not set(selection_runs) <= set(runs):
        raise ValueError("distinct sources retaining the full selection cohort required")
    with TemporaryDirectory(prefix="phycoflow-deletion-report-") as temporary:
        verified = freeze_validation_selection(selection_runs, temporary, selection["b_definition"])
    if verified != evidence:
        raise ValueError("complete frozen selection evidence changed")
    abc = selection["groups"]["ABC"]
    if abc is None:
        raise ValueError("no eligible ABC; withhold the deletion diagnostic")
    selection_hash = file_sha256(selection_path)
    grid = candidate_grid(selection["b_definition"])
    subsets = ("A", "B", "C", "AB", "AC", "BC")
    children = {
        arm: {
            "weight": abc["weight"] * len(arm) / 3,
            "checkpoint": f"post_family_deletion_v1/{arm}_w{abc['weight'] * len(arm) / 3:g}/best.pt",
        }
        for arm in subsets
    }
    names = {
        "Base": "Base/best.pt",
        "Data": grid["Data"]["checkpoint"],
        "ABC": abc["checkpoint"],
        **{arm: row["checkpoint"] for arm, row in children.items()},
    }
    anchor_names = [
        names["Base"],
        *[
            str(Path(names[label]).with_name(which))
            for label in ("Data", "ABC")
            for which in ("best.pt", "last.pt")
        ],
    ]
    checkpoint_names = anchor_names + [
        str(Path(row["checkpoint"]).with_name(which))
        for row in children.values()
        for which in ("best.pt", "last.pt")
    ]
    donor_cfg = json.loads((selection_runs[0] / "resolved_config.json").read_text())["config"]
    donor_matrix = json.loads((selection_runs[0] / "post_family_v1/matrix.json").read_text())
    source_paths = {
        Path(__file__).resolve(),
        *(
            Path(__file__).with_name(name).resolve()
            for name in set(donor_matrix["source_files"])
            | {
                "scale_family_deletion.py",
                "confirmation_statistics.py",
                "canonical_benchmark.py",
                "scale_family_report.py",
                "scale_family_selection.py",
                "analyze_canonical.py",
                "scale_report.py",
                "scale_evaluate.py",
                "scale_metrics.py",
                "physical_metrics.py",
            }
        ),
    }
    package = PROJECT / "src/phycoflow_reconstruction"
    source_paths.update((package / "coherence").rglob("*.py"))
    source_paths.update(
        package / name
        for name in (
            "contracts.py",
            "data/normalization.py",
            "data/observations.py",
            "models/generative/diffusion_pde.py",
        )
    )
    source_hashes = {str(path): file_sha256(path) for path in sorted(source_paths)}
    sources, seeds = [], []
    for run in runs:
        resolved_path = run / "resolved_config.json"
        resolved = json.loads(resolved_path.read_text())
        cfg = resolved["config"]
        seeds.append(cfg["seed"])
        if {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}} != {
            k: v for k, v in donor_cfg.items() if k not in {"seed", "cpu_storage"}
        }:
            raise ValueError("same scientific configuration required")
        source_hash = file_sha256(run / names["Base"])
        matrix_path = run / "post_family_v1/matrix.json"
        matrix = json.loads(matrix_path.read_text())
        if matrix != {
            **donor_matrix,
            "source_hash": source_hash,
            "config_hash": resolved["config_hash"],
        }:
            raise ValueError("same frozen family matrix and matching source required")
        dataset = PROJECT / cfg["dataset"]
        stat = dataset.stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            resolved["dataset_size"],
            resolved["dataset_mtime_ns"],
        ):
            raise ValueError("source dataset identity changed")
        with h5py.File(dataset, "r") as handle:
            train_ids = set(map(int, handle["splits/train"][:]))
            n, m = json.loads(handle.attrs["grid_shape"])
            if not handle.attrs.get("complete", False) or n != m:
                raise ValueError("completed square DNS required")
        donor = run / "post_family_v1/coherence"
        donor_paths = [donor / "protocol.json", donor / "calibration.json"]
        donor_protocol, donor_calibration = [json.loads(path.read_text()) for path in donor_paths]
        donor_hashes = {str(path): file_sha256(path) for path in donor_paths}
        scales = donor_calibration["scales"]
        if (
            set(scales) != {"A", "B", "C"}
            or any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in scales.values())
            or not donor_calibration["training_trajectory_ids"]
            or not set(donor_calibration["training_trajectory_ids"]) <= train_ids
        ):
            raise ValueError("positive finite training-only donor calibration required")
        if (
            donor_calibration["source_hash"] != source_hash
            or donor_calibration["post_hash"]
            != hashlib.sha256(json.dumps(donor_protocol, sort_keys=True).encode()).hexdigest()
        ):
            raise ValueError("donor calibration/source/protocol mismatch")
        directory = run / "post_family_deletion_v1"
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        _, anchors, _ = verified_validation_rows([run], anchor_names)
        implementation = file_sha256(Path(__file__).with_name("scale_family_deletion.py"))
        protocol_doc = PROJECT.parents[1] / "docs/kolmogorov-family-deletion-protocol.md"
        expected = {
            "status": "fixed_before_deletion_updates",
            "selection_path": manifest["selection_path"],
            "selection_sha256": selection_hash,
            "selection_seeds": selection["seeds"],
            "seed": cfg["seed"],
            "abc_candidate": abc["candidate"],
            "abc_weight": abc["weight"],
            "b_definition": selection["b_definition"],
            "source_hash": source_hash,
            "resolved_config_sha256": file_sha256(resolved_path),
            "matrix_sha256": file_sha256(matrix_path),
            "donor_calibration_sha256": file_sha256(donor_paths[1]),
            "donor_protocol_sha256": file_sha256(donor_paths[0]),
            "implementation_sha256": implementation,
            "protocol_sha256": file_sha256(protocol_doc),
            "raw_family_coefficients": {k: abc["weight"] * v / 3 for k, v in scales.items()},
            "children": children,
            "anchors": anchors,
            "primary_checkpoint": "last.pt",
            "secondary_checkpoint": "best.pt",
            "fresh_confirmation_evaluated": False,
        }
        if manifest != expected:
            raise ValueError("fixed-coefficient deletion manifest changed")
        protocol = json.loads((directory / "protocol.json").read_text())
        expected_protocol = {
            **donor_protocol,
            "settings": {
                **donor_protocol["settings"],
                "fixed_coefficient_deletion": {
                    "abc_weight": abc["weight"],
                    "family_profile": "post_family_v1/coherence",
                    "donor_hashes": donor_hashes,
                    "implementation_sha256": implementation,
                    "rule": "subset weight = ABC weight * number of retained families / 3",
                    "primary_checkpoint": "last.pt",
                    "calibration": "reuse unchanged donor scales; no subset recalibration",
                },
            },
        }
        if protocol != expected_protocol or protocol["settings"]["steps"] != cfg["post_steps"]:
            raise ValueError("fixed-coefficient deletion protocol changed")
        post_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        calibration = json.loads((directory / "calibration.json").read_text())
        if calibration != {
            **donor_calibration,
            "post_hash": post_hash,
            "donor_calibration_sha256": file_sha256(donor_paths[1]),
            "policy": "copied original training-only calibration; no subset recalibration",
        }:
            raise ValueError("retained calibration changed")
        for arm, child in children.items():
            path = run / child["checkpoint"]
            completion = json.loads(path.with_name("complete.json").read_text())
            for key, value in {
                "post_hash": post_hash,
                "source_hash": source_hash,
                "arm": arm,
                "weight": child["weight"],
                "steps": cfg["post_steps"],
            }.items():
                if completion[key] != value:
                    raise ValueError("deletion completion/weight/source mismatch")
            for which in ("best.pt", "last.pt"):
                state = torch.load(path.with_name(which), map_location="cpu", weights_only=True)
                if (
                    state["config_hash"] != resolved["config_hash"]
                    or state["source_hash"] != source_hash
                    or state["step"]
                    != completion["selected_step" if which == "best.pt" else "steps"]
                ):
                    raise ValueError("deletion checkpoint lineage/step mismatch")
                del state
        sources.append(
            {
                "run": str(run),
                "manifest_sha256": file_sha256(manifest_path),
                "protocol_sha256": file_sha256(directory / "protocol.json"),
                "calibration_sha256": file_sha256(directory / "calibration.json"),
                "reference_grid": n,
                "manifest": manifest,
            }
        )
    if not engineering_only and (
        sorted(seeds) != [142, 143, 144, 145, 146]
        or selection["seeds"] != [142, 143, 144]
        or selection["b_definition"] != "full_complex_p0_b1"
        or donor_cfg["post_steps"] != 200
        or any(row["reference_grid"] != 256 for row in sources)
    ):
        raise ValueError(
            "production deletion report requires the frozen five-source 256-grid design"
        )
    rows, provenance, cells = verified_validation_rows(runs, checkpoint_names)
    for source in sources:
        n = source["reference_grid"]
        reference = torch.zeros(1, 3, n, n, dtype=torch.float64)
        metric_keys = set(static_measures(reference, reference, FieldNormalizer.identity(3)))
        metric_keys |= {f"common{min(64, n)}_{key}" for key in list(metric_keys)}
        metric_keys |= {
            f"assisted_{key}_rms"
            for key in ("momentum_u", "momentum_v", "divergence", "pressure_gauge")
        }
        seed = source["manifest"]["seed"]
        if any(
            set(row) - METADATA != metric_keys or row["native_grid"] != n
            for row in rows
            if row["seed"] == seed
        ):
            raise ValueError("complete static metric schema and reference grid required")
    if not engineering_only and len(cells) != 960:
        raise ValueError("complete production validation cells required")
    if file_sha256(selection_path) != selection_hash or any(
        file_sha256(Path(path)) != digest for path, digest in source_hashes.items()
    ):
        raise ValueError("reporting source or selection changed during collection")
    receipt = {
        "selection_path": str(selection_path),
        "selection_sha256": selection_hash,
        "selection": selection,
        "sources": sources,
        "validation_provenance": provenance,
        "engineering_only": engineering_only,
        "final_step": donor_cfg["post_steps"],
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
        "source_files": source_hashes,
    }
    return rows, names, cells, receipt


if __name__ == "__main__":
    import argparse
    import json

    import torch
    from canonical_benchmark import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--selection-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows, names, cells, evidence = collect_deletion_rows(args.runs, args.selection_path)
    summary = summarize_deletions(
        rows,
        names,
        expected_cells=cells,
        selection_seeds=evidence["selection"]["seeds"],
        final_step=evidence["final_step"],
    )
    render_deletion_report(
        summary, args.output, abc_weight=evidence["selection"]["groups"]["ABC"]["weight"]
    )
    write_json(args.output / "verified_evidence.json", evidence)
    write_json(args.output / "validation_rows.json", rows)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("source_seeds", "rows_per_checkpoint", "primary_checkpoint")
            }
        )
    )
