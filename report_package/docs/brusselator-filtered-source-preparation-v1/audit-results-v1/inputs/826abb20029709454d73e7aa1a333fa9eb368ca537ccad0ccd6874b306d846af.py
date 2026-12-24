"""Separate smoothing-selection lock and complete supplementary source cohorts."""

import hashlib
import json
import math
from pathlib import Path

from cases.canonical_extension.analysis import evaluation_means
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.supplement_evaluation import evaluate_supplement
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_extension.training_data import CanonicalData


def authenticated(path):
    path = Path(path)
    checksum = path.with_suffix(".sha256.json")
    if (
        not path.exists()
        or not checksum.exists()
        or json.loads(checksum.read_text())["sha256"] != file_sha256(path)
    ):
        raise ValueError("supplement requires an authenticated selection/evaluation checksum")
    return json.loads(path.read_text())


def run_supplement_source(
    experiment, settings, main_selection_path, filter_selection_path, *, screen
):
    selection = authenticated(main_selection_path)
    main_path = experiment.output / "development_v1/status.json"
    if not main_path.exists():
        raise ValueError("complete primary development evaluation before supplementary release")
    main = json.loads(main_path.read_text())
    if main.get("reason") or main["selection_sha256"] != file_sha256(main_selection_path):
        raise ValueError("supplementary cohort has no matched primary selection")
    case = experiment.data.case
    files = [
        Path(__file__).with_name(n)
        for n in (
            "supplement_study.py",
            "supplement_evaluation.py",
            "supplement.py",
            "analysis.py",
            "metrics.py",
            "auxiliary.py",
        )
    ]
    archive = {str(p): p.read_text() for p in files}
    code_hash = hashlib.sha256(json.dumps(archive, sort_keys=True).encode()).hexdigest()
    identity = {
        "case": case,
        "main_selection_sha256": file_sha256(main_selection_path),
        "settings": settings,
        "dataset_sha256": experiment.data.dataset_sha256,
        "normalization_sha256": experiment.data.normalizer.digest(),
        "source_code_hash": code_hash,
    }
    directory = experiment.output / "supplement_v1"
    protocol = directory / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("supplement protocol identity changed")
    if not protocol.exists():
        write_json(protocol, identity)
        write_json(directory / "sources.json", archive)

    def evaluate(checkpoint, label, split, *, mode="raw", grid=None, exp=experiment):
        path = directory / f"{label}_{split}.json"
        return evaluate_supplement(
            exp,
            checkpoint,
            path,
            split=split,
            mode=mode,
            grid=grid,
            common_grids=settings["common_grids"][case],
            draws=settings["draws"],
            batch_size=experiment.cfg["batch_size"],
        )

    data_record = evaluate("post_v1/Data/best.pt", "Data", "validation")
    control = evaluation_means(data_record)
    primary = "derivative_composite_error" if case == "ks" else "v_gradient_error"
    filter_selection_path = Path(filter_selection_path)
    if screen:
        choices = []
        for grid in settings["smooth_grids"][case]:
            values = evaluation_means(
                evaluate(
                    "post_v1/Data/best.pt",
                    f"Data+Smoothing_g{grid}",
                    "validation",
                    mode="smooth",
                    grid=grid,
                )
            )
            choices.append(
                {
                    "grid": grid,
                    "means": values,
                    "mse_guard_passed": values["normalized_mse"]
                    <= (1 + settings["mse_tolerance"]) * control["normalized_mse"],
                }
            )
        eligible = [r for r in choices if r["mse_guard_passed"]]
        chosen = (
            min(
                eligible,
                key=lambda r: (r["means"][primary], r["means"]["normalized_mse"], r["grid"]),
            )
            if eligible
            else min(choices, key=lambda r: (r["means"]["normalized_mse"], r["grid"]))
        )
        filter_record = {
            "identity": identity,
            "split": "validation",
            "source_seed": experiment.cfg["seed"],
            "source_Data_sha256": file_sha256(experiment.output / "post_v1/Data/best.pt"),
            "selected_grid": chosen["grid"],
            "mse_guard_passed": chosen["mse_guard_passed"],
            "choices": choices,
            "coherence_specialist": False,
            "test_evaluated_before_lock": False,
        }
        if filter_selection_path.exists():
            if authenticated(filter_selection_path) != filter_record:
                raise ValueError("frozen smoothing selection changed")
        else:
            write_json(filter_selection_path, filter_record)
            write_json(
                filter_selection_path.with_suffix(".sha256.json"),
                {"sha256": file_sha256(filter_selection_path)},
            )
    else:
        filter_record = authenticated(filter_selection_path)
        if filter_record["identity"] != identity:
            raise ValueError("smoothing replication identity differs from selection")
    chosen_grid = filter_record["selected_grid"]
    names = list(
        dict.fromkeys(
            [
                "Base",
                "Data",
                "PDE",
                *[
                    selection["selection"].get(k)
                    for k in (
                        "primary_candidate",
                        "best_single",
                        "best_proper_subset",
                        "full_combination",
                    )
                ],
            ]
        )
    )
    evaluations, unavailable = {}, []
    for name in names:
        if name is None:
            continue
        if name not in main["evaluations"]:
            unavailable.append(name)
            continue
        original_path = Path(main["evaluations"][name]["path"])
        if file_sha256(original_path) != main["evaluations"][name]["sha256"]:
            raise ValueError("primary evaluation checksum changed")
        original = json.loads(original_path.read_text())
        extra = evaluate(original["identity"]["checkpoint"], name, "test")
        if len(original["rows"]) != len(extra["rows"]):
            raise ValueError("supplement native replay coverage mismatch")
        for a, b in zip(original["rows"], extra["rows"]):
            if any(
                a[key] != b[key] for key in ("source_seed", "trajectory_id", "frame", "draw")
            ) or any(
                not math.isclose(value, b["metrics"][key], rel_tol=1e-6, abs_tol=1e-12)
                for key, value in a["metrics"].items()
            ):
                raise ValueError("supplement native replay disagrees with primary metrics")
        path = directory / f"{name}_test.json"
        evaluations[name] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
    evaluate("post_v1/Data/best.pt", "Data+Smoothing", "test", mode="smooth", grid=chosen_grid)
    path = directory / "Data+Smoothing_test.json"
    evaluations["Data+Smoothing"] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
    if case == "ks" and settings["include_fourier_cubic"]:
        # The previously measured deterministic control is explicitly CPU-based.
        source_data = experiment.data
        dataset = CanonicalData(
            source_data.path,
            case=case,
            device="cpu",
            engineering_only=source_data.engineering_only,
            audit_path=None
            if source_data.engineering_only
            else source_data.path.parent / "ks_audit.json",
            audit_sha256=source_data.audit_sha256,
            temporal_ratio=source_data.protocol.temporal_downsample_ratio,
            spatial_ratio=source_data.protocol.spatial_downsample_ratio,
        )
        try:
            cpu = CanonicalExperiment(experiment.cfg, dataset, experiment.output)
            evaluate("Base/best.pt", "FourierCubic", "validation", mode="fourier_cubic", exp=cpu)
            evaluate("Base/best.pt", "FourierCubic", "test", mode="fourier_cubic", exp=cpu)
            path = directory / "FourierCubic_test.json"
            evaluations["FourierCubic"] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
        finally:
            dataset.close()
    result = {
        "complete": True,
        "case": case,
        "source_seed": experiment.cfg["seed"],
        "selected_filter_grid": chosen_grid,
        "filter_selection_sha256": file_sha256(filter_selection_path),
        "main_selection_sha256": file_sha256(main_selection_path),
        "evaluations": evaluations,
        "unavailable_roles": unavailable,
        "confirmation_claim": False,
        "scope": "supplementary development sensitivities, not replacement primary endpoints",
    }
    write_json(directory / "status.json", result)
    return result
