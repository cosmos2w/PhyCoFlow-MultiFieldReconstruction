"""Collect authenticated development evidence for the shared selected-method report."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from canonical_benchmark import PROJECT, file_sha256, write_json
from scale_family_report import freeze_validation_selection, verified_validation_rows
from scale_family_run import candidate_grid
from scale_selected_report import render_selected_report, summarize_selected
from scale_smoothing_cohort import verified_structure_rows
from scale_structure_evaluate import evaluate_controls


def run_selected_report(
    runs,
    selection_path,
    output,
    *,
    evaluate_validation=False,
    cpu_storage=False,
    engineering_only=False,
):
    selection_path, output = Path(selection_path).resolve(), Path(output).resolve()
    evidence = json.loads(selection_path.read_text())
    if (
        evidence["selection"]["status"] != "selected_on_validation_only"
        or evidence["fresh_confirmation_evaluated"] is not False
    ):
        raise ValueError("a complete development-only selection is required")
    if not isinstance(engineering_only, bool):
        raise ValueError("engineering-only flag must be explicit Boolean")  # noqa: TRY004
    if any(
        (output / name).exists()
        for name in ("report.json", "manuscript.pdf", "verified_evidence.json")
    ):
        raise FileExistsError("preserve existing selected report; choose a new output")
    selected = evidence["selection"]
    runs = [Path(run).resolve() for run in runs]
    selection_runs = [Path(row["run"]).resolve() for row in evidence["source_manifests"]]
    if not set(selection_runs) <= set(runs):
        raise ValueError("retain every original method-selection source")
    with TemporaryDirectory(prefix="phycoflow-selected-selection-") as temporary:
        verified = freeze_validation_selection(selection_runs, temporary, selected["b_definition"])
    if verified != evidence:
        raise ValueError("selection differs from the complete verified development matrix")
    configurations = [
        json.loads((run / "resolved_config.json").read_text())["config"] for run in runs
    ]
    seeds = sorted(cfg["seed"] for cfg in configurations)
    if len(set(seeds)) != len(seeds):
        raise ValueError("distinct source seeds required")
    if not engineering_only and (
        seeds != [142, 143, 144, 145, 146]
        or selected["seeds"] != [142, 143, 144]
        or selected["b_definition"] != "full_complex_p0_b1"
    ):
        raise ValueError("production report requires the frozen five-source design")
    donor_matrix = json.loads((selection_runs[0] / "post_family_v1/matrix.json").read_text())
    donor_cfg = json.loads((selection_runs[0] / "resolved_config.json").read_text())["config"]
    for run, cfg in zip(runs, configurations):
        if {k: v for k, v in cfg.items() if k not in {"seed", "cpu_storage"}} != {
            k: v for k, v in donor_cfg.items() if k not in {"seed", "cpu_storage"}
        }:
            raise ValueError("same scientific configuration required across sources")
        matrix = json.loads((run / "post_family_v1/matrix.json").read_text())
        if {k: v for k, v in matrix.items() if k not in {"source_hash", "config_hash"}} != {
            k: v for k, v in donor_matrix.items() if k not in {"source_hash", "config_hash"}
        }:
            raise ValueError("same frozen family matrix required across sources")
    grid = candidate_grid(selected["b_definition"])
    names = sorted(
        {"Base/best.pt"}
        | {
            str(Path(path).with_name(which))
            for path in [
                grid["Data"]["checkpoint"],
                *[row["checkpoint"] for row in selected["groups"].values() if row is not None],
            ]
            for which in ("best.pt", "last.pt")
        }
    )
    _, static_provenance, static_cells = verified_validation_rows(runs, names)
    source_paths = {
        Path(__file__).resolve(),
        *(
            Path(__file__).with_name(name).resolve()
            for name in set(donor_matrix["source_files"])
            | {
                "scale_selected_report.py",
                "confirmation_statistics.py",
                "canonical_benchmark.py",
                "scale_family_report.py",
                "scale_family_selection.py",
                "analyze_canonical.py",
                "scale_report.py",
                "scale_structure_evaluate.py",
                "scale_smoothing_cohort.py",
                "structure_controls.py",
                "scale_metrics.py",
                "physical_metrics.py",
                "scale_evaluate.py",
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
    hashes = {str(path): file_sha256(path) for path in sorted(source_paths)}
    selection_hash = file_sha256(selection_path)
    if evaluate_validation:
        for run in runs:
            evaluate_controls(
                run, names, split="validation", smoothing=False, cpu_storage=cpu_storage
            )
    rows, provenance, cells = verified_structure_rows(runs, dict.fromkeys(names, False))
    if set(cells) != set(static_cells):
        raise ValueError("static and structure validation cells disagree")
    if file_sha256(selection_path) != selection_hash or any(
        file_sha256(Path(path)) != digest for path, digest in hashes.items()
    ):
        raise ValueError("selection or reporting implementation changed during collection")
    summary = summarize_selected(rows, selected, expected_cells=cells)
    if not engineering_only and (
        summary["rows_per_checkpoint"] != 960
        or any(row["reference_grid"] != 256 for row in provenance)
    ):
        raise ValueError("production report requires complete 256-grid validation evidence")
    receipt = {
        "selection_path": str(selection_path),
        "selection_sha256": selection_hash,
        "source_runs": [str(run) for run in runs],
        "source_seeds": seeds,
        "static_provenance": static_provenance,
        "structure_provenance": provenance,
        "source_files": hashes,
        "engineering_only": engineering_only,
        "fresh_confirmation_evaluated": False,
        "scientific_goal_complete": False,
    }
    render_selected_report(summary, selected, output, engineering_only=engineering_only)
    write_json(output / "validation_rows.json", rows)
    write_json(output / "verified_evidence.json", receipt)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--selection-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--evaluate-validation", action="store_true")
    parser.add_argument("--cpu-storage", action="store_true")
    args = parser.parse_args()
    result = run_selected_report(
        args.runs,
        args.selection_path,
        args.output,
        evaluate_validation=args.evaluate_validation,
        cpu_storage=args.cpu_storage,
    )
    print(
        json.dumps(
            {key: result[key] for key in ("source_seeds", "rows_per_checkpoint", "focus_label")}
        )
    )
