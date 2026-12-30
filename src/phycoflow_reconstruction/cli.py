"""Shared command-line routing used by the thin launchers in each case.

The CLI resolves paths relative to the active case, validates configs before
work begins, and lazily imports training code so dataset validation stays fast.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import yaml

from .config import load_config, validate_config
from .data.factory import open_field_dataset
from .data.manifest import manifest_from_batch
from .data.sensor_protocols import build_observation_batch
from .data.validation import validate_dataset
from .training.common import sensor_protocol_from_config


def _evaluation_sample_limit(value: str) -> int | None:
    if value.lower() == "all":
        return None
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer or 'all'") from error
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer or 'all'")
    return count


def _resolve_dataset_path(config: dict[str, Any], case_dir: Path) -> Path:
    path = Path(config["dataset"]["path"])
    return path.resolve() if path.is_absolute() else (case_dir / path).resolve()


def _load_case_config(
    path: Path,
    case_dir: Path,
    case_name: str,
    overrides: list[str],
    *,
    validate_stage: bool = True,
) -> dict[str, Any]:
    config = load_config(path, overrides)
    config.setdefault("case", case_name)
    if config["case"] != case_name:
        raise ValueError(
            f"launcher case {case_name!r} does not match config case {config['case']!r}"
        )
    if config.get("stage") == "post_training":
        source_run = config.get("source_run")
        if source_run:
            source_path = Path(source_run)
            source_path = (
                source_path.resolve()
                if source_path.is_absolute()
                else (case_dir / source_path).resolve()
            )
            config["source_run"] = str(source_path)
            if bool(config.get("inherit_base_config", True)):
                source_config_path = source_path / "resolved_config.yaml"
                if source_config_path.is_file():
                    source_config = load_config(source_config_path)
                    if source_config.get("case") != case_name:
                        raise ValueError("source run belongs to a different case")
                    model_ema_eval = config.get("model", {}).get("model_ema_eval")
                    child_velocity_limit = config.get("model", {}).get("native_velocity_limit")
                    physical_measure = config.get("dataset", {}).get("physical_measure")
                    child = config.get("dataset", {})
                    # A case default may carry an example path. Direct requests
                    # must never silently switch or be discarded by inheritance.
                    direct = yaml.safe_load(Path(path).read_text(encoding="utf-8")).get("dataset", {})
                    override_keys = {item.split("=", 1)[0] for item in overrides}
                    if "dataset" in override_keys:
                        direct = child
                    if ("path" in direct or "dataset.path" in override_keys) and (
                        not child.get("path")
                        or _resolve_dataset_path(config, case_dir)
                        != _resolve_dataset_path(source_config, case_dir)
                    ):
                        raise ValueError(
                            "dataset.path conflicts with inherited SOURCE fields. Remove it and "
                            "use dataset.physical_measure.geometry_path for separate geometry."
                        )
                    disable_augmentation = (
                        config.get("coherence", {}).get("scalable_anchored_coherence", {}).get("scale_objective") == "increment"
                        and config.get("dataset", {}).get("augmentation", False) is None
                        and bool(source_config.get("dataset", {}).get("augmentation"))
                    )
                    for key in ("dataset", "model", "observations"):
                        if key not in source_config:
                            raise ValueError(f"source run is missing inheritable section {key!r}")
                        config[key] = source_config[key]
                    child_velocity_override = (
                        child_velocity_limit is not None
                        and child_velocity_limit != config["model"].get("native_velocity_limit")
                    )
                    if physical_measure is not None:
                        config["dataset"]["physical_measure"] = physical_measure
                    if model_ema_eval is not None:
                        config["model"]["model_ema_eval"] = model_ema_eval
                    if child_velocity_override:
                        if config["model"]["name"] != "latent_fm":
                            raise ValueError("model.native_velocity_limit requires LatentFM")
                        config["model"]["native_velocity_limit"] = child_velocity_limit
                    source = config.setdefault("source", {})
                    source["inherited_base_keys"] = ["dataset", "model", "observations"]
                    source["config_origins"] = {
                        "dataset": "source_run.resolved_config.yaml",
                        "model": "source_run.resolved_config.yaml",
                        "observations": "source_run.resolved_config.yaml",
                        "post_training": "child_config",
                    }
                    if (
                        isinstance(physical_measure, dict)
                        and physical_measure.get("provider") == "structured_domain"
                        and child.get("grid_mapping_verified") != config["dataset"].get("grid_mapping_verified")
                        and ("grid_mapping_verified" in direct or "dataset.grid_mapping_verified" in override_keys)
                    ):
                        config["dataset"]["grid_mapping_verified"] = child["grid_mapping_verified"]
                        source["config_origins"]["dataset.grid_mapping_verified"] = "child_config"
                    if disable_augmentation:
                        config["dataset"]["augmentation"] = None
                        source["config_origins"]["dataset.augmentation"] = "child_config"
                    if model_ema_eval is not None:
                        source["config_origins"]["model.model_ema_eval"] = "child_config"
                    if child_velocity_override:
                        source["config_origins"]["model.native_velocity_limit"] = "child_config"
                    if physical_measure is not None:
                        source["config_origins"]["dataset.physical_measure"] = "child_config"
                elif config.get("source", {}).get("kind") == "legacy_demo50":
                    source = config.setdefault("source", {})
                    source["inherited_base_keys"] = [
                        "model_architecture",
                        "normalization",
                        "field_order",
                    ]
                    source["config_origins"] = {
                        "model_architecture": "legacy_args_and_run_config",
                        "normalization": "legacy_checkpoint_and_dataset_stats",
                        "field_order": "explicit_compatibility_mapping",
                        "post_training": "child_config",
                    }
                else:
                    raise FileNotFoundError(
                        f"source run has no resolved config: {source_config_path}"
                    )
    if "dataset" not in config:
        raise ValueError("config must define a dataset section")
    if config.get("stage") == "direct_physics" or (
        config.get("stage") == "post_training" and "physics" in config
    ):
        config["dataset"]["include_temporal_derivative"] = True
    if not config["dataset"].get("path"):
        raise ValueError("dataset.path is required")
    config["dataset"]["path"] = str(_resolve_dataset_path(config, case_dir))
    measure = config["dataset"].get("physical_measure")
    if isinstance(measure, dict) and "geometry_path" in measure:
        geometry = measure["geometry_path"]
        if (measure.get("provider") != "structured_domain"
                or not isinstance(geometry, str) or not geometry.strip()):
            raise ValueError("geometry_path requires a nonempty structured_domain HDF5 path")
        # Keep an absolute case alias stable when an identical sidecar is moved.
        measure["geometry_path"] = os.path.abspath(case_dir / geometry)
    statistics_path = config["dataset"].get("normalization_stats_path")
    if statistics_path:
        statistics_path = Path(statistics_path)
        config["dataset"]["normalization_stats_path"] = str(
            statistics_path.resolve()
            if statistics_path.is_absolute()
            else (case_dir / statistics_path).resolve()
        )
    dataset = config["dataset"]
    if (isinstance(measure, dict) and measure.get("provider") == "structured_domain"
            and (dataset.get("grid_shape") is None or dataset.get("coordinate_dim") is None)):
        # Older SOURCE runs may have used HDF5 inference. Resolve those exact
        # defaults from the original archive, never from the new geometry.
        original = open_field_dataset({**dataset, "physical_measure": None})
        try:
            dataset["grid_shape"] = list(original.grid_shape)
            dataset["coordinate_dim"] = original.data_spec.coordinate_dim
        finally:
            original.close()
    if validate_stage:
        validate_config(config)
    for family in config.get("coherence", {}).get("families", {}).values():
        reference = family.get("reference_bank", {})
        reference_path = reference.get("path")
        if not reference_path:
            continue
        reference_path = Path(reference_path)
        reference["path"] = str(
            reference_path.resolve()
            if reference_path.is_absolute()
            else (case_dir / reference_path).resolve()
        )
    stage1_checkpoint = config.get("model", {}).get("stage1_checkpoint")
    if stage1_checkpoint:
        path = Path(stage1_checkpoint)
        config["model"]["stage1_checkpoint"] = str(
            path.resolve() if path.is_absolute() else (case_dir / path).resolve()
        )
    return config


def run_case_cli(case_name: str, case_dir: str | Path) -> int:
    case_dir = Path(case_dir).resolve()
    parser = argparse.ArgumentParser(prog=f"{case_name}/run.py")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("validate", "build-manifest", "train-base", "post-train", "train-direct"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", type=Path, required=command != "post-train")
        subparser.add_argument("--override", action="append", default=[])
        if command == "build-manifest":
            subparser.add_argument("--output", type=Path, required=True)
            subparser.add_argument("--max-samples", type=int, default=8)
            subparser.add_argument("--query-points", type=int)
            subparser.add_argument(
                "--split", choices=("train", "validation", "test"), default="validation"
            )
        if command in {"train-base", "post-train", "train-direct"}:
            subparser.add_argument("--max-steps", type=int)
            subparser.add_argument("--resume", type=Path)
        if command == "post-train":
            diagnostic = subparser.add_mutually_exclusive_group()
            diagnostic.add_argument(
                "--check-support", action="store_true",
                help="check TRAIN spatial geometry and point budgets without a model rollout",
            )
            diagnostic.add_argument("--check-source", action="store_true", help="run only the paired SOURCE self-check")
            diagnostic.add_argument("--diagnose", type=Path, metavar="RUN", help="compare checkpoints on fixed TRAIN and validation panels")
            subparser.add_argument("--checkpoint", action="append", default=[], help="checkpoint name in the diagnosed run; repeat for a rebound comparison")
            subparser.add_argument("--diagnostic-phase", choices=("all", "generate", "score"), default="all")
            subparser.add_argument("--device", help="runtime device for diagnostic generation")
            subparser.add_argument("--stop-at-epoch", type=int, help="save and stop at this reporting epoch within the configured horizon")
            subparser.add_argument(
                "--capture-score-components", action="store_true",
                help="record detached coherence score components during post-training",
            )

    fork = subparsers.add_parser("fork-scale", help="initialize a Scale continuation from a hashed rolling checkpoint")
    fork.add_argument("--parent-run", type=Path, required=True)
    fork.add_argument("--parent-checkpoint", type=Path, required=True)
    fork.add_argument("--parent-checkpoint-sha256", required=True)
    fork.add_argument("--experiment-name", required=True, help="descriptive path below the case runs directory")
    fork.add_argument("--start-epoch", type=int, required=True)
    fork.add_argument("--end-epoch", type=int, required=True, help="absolute reporting epoch")
    fork.add_argument("--scale-additive-mode", choices=("exhaustive", "sampled"), default="exhaustive")
    fork.add_argument("--device")

    evaluator = subparsers.add_parser("evaluate-run")
    evaluator.add_argument("--run", type=Path, required=True)
    evaluator.add_argument("--checkpoint", default="best")
    evaluator.add_argument("--sensor-config", type=Path)
    evaluator.add_argument("--sensor-manifest", type=Path)
    evaluator.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    evaluator.add_argument("--sample-index", type=int, default=0)
    evaluator.add_argument("--max-samples", type=int, default=1)
    evaluator.add_argument("--query-points", type=int)
    evaluator.add_argument("--generation-steps", type=int)
    evaluator.add_argument("--device")
    evaluator.add_argument("--report-name", default="benchmark")
    evaluator.add_argument(
        "--weight-selection",
        choices=("configured", "live"),
        default="configured",
    )

    history_renderer = subparsers.add_parser("render-history")
    history_renderer.add_argument("--run", type=Path, required=True)
    history_renderer.add_argument("--output", type=Path)

    explanatory_renderer = subparsers.add_parser("render-coherence-explanatory")
    explanatory_renderer.add_argument("--run", type=Path, required=True)
    explanatory_renderer.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    explanatory_renderer.add_argument("--checkpoint", default="best")

    visualizer = subparsers.add_parser("visualize-run")
    visualizer.add_argument("--run", type=Path, required=True)
    visualizer.add_argument("--checkpoint", default="best")
    visualizer.add_argument("--split", choices=("train", "validation", "test"), default="test")
    visualizer.add_argument("--snapshot-index", type=int, default=0)
    visualizer.add_argument("--eval-set", choices=("train", "validation", "test"))
    visualizer.add_argument("--eval-samples", type=_evaluation_sample_limit, default=200)
    visualizer.add_argument(
        "--stat-scale",
        choices=("log", "linear"),
        default="log",
        help=(
            "vertical scale for reconstruction and discrepancy-distribution plots; "
            "cross-spectrum scores and topology diagnostics keep their own "
            "labeled scales (default: log)"
        ),
    )
    visualizer.add_argument(
        "--eval-coherence",
        nargs="+",
        choices=("global_distribution", "cross_spectrum", "topology"),
        help=(
            "also evaluate selected coherence families over --eval-set; "
            "supports global_distribution, cross_spectrum, and topology"
        ),
    )
    visualizer.add_argument(
        "--cross-spectrum-aggregation",
        choices=("training_aligned", "pooled"),
        default="training_aligned",
        help=(
            "cross-spectrum ensemble estimator; training_aligned uses the configured "
            "coherence batch size and averages complete ensembles (default), while pooled "
            "uses all selected snapshots as one diagnostic ensemble"
        ),
    )
    visualizer.add_argument(
        "--extraview-coherence",
        action="store_true",
        help=(
            "add dedicated coherence-family views to --eval-coherence output; "
            "currently enables global-distribution pairwise joint PDFs; "
            "topology and spectral quality views render with their families"
        ),
    )
    visualizer.add_argument(
        "--no-base-comparison",
        action="store_true",
        help=("skip the automatic matched source-run comparison when --run is a post-training run"),
    )
    visualizer.add_argument("--sensor-config", type=Path)
    visualizer.add_argument("--sensor-manifest", type=Path)
    visualizer.add_argument("--generation-steps", type=int)
    visualizer.add_argument("--device")
    visualizer.add_argument("--output", type=Path)
    visualizer.add_argument("--contour-levels", type=int, default=20)
    visualizer.add_argument(
        "--weight-selection",
        choices=("configured", "live"),
        default="configured",
    )

    args = parser.parse_args()
    if args.command == "render-coherence-explanatory":
        from .evaluation.explanatory_coherence import render_saved_coherence_explanatory

        run_dir = args.run.resolve() if args.run.is_absolute() else (case_dir / args.run).resolve()
        checkpoint_label = Path(args.checkpoint).stem
        output_dir = run_dir / "evaluation" / f"reconstruction_set_{args.split}_{checkpoint_label}"
        print(render_saved_coherence_explanatory(output_dir))
        return 0

    if args.command == "render-history":
        from .training.coherence_history_plotting import render_coherence_history

        run_dir = args.run.resolve() if args.run.is_absolute() else (case_dir / args.run).resolve()
        output = args.output
        if output is not None and not output.is_absolute():
            output = Path.cwd() / output
        figure = render_coherence_history(run_dir, output_path=output)
        if figure is None:
            raise ValueError(f"run has no recorded coherence component history: {run_dir}")
        print(figure)
        return 0

    if args.command == "evaluate-run":
        from .evaluation.checkpoint import evaluate_run

        run_dir = args.run.resolve() if args.run.is_absolute() else (case_dir / args.run).resolve()
        sensor_config = args.sensor_config
        if sensor_config is not None and not sensor_config.is_absolute():
            sensor_config = (case_dir / sensor_config).resolve()
        sensor_manifest = args.sensor_manifest
        if sensor_manifest is not None and not sensor_manifest.is_absolute():
            sensor_manifest = (case_dir / sensor_manifest).resolve()
        report = evaluate_run(
            run_dir,
            case_dir=case_dir,
            split=args.split,
            sample_index=args.sample_index,
            max_samples=args.max_samples,
            checkpoint=args.checkpoint,
            sensor_config=sensor_config,
            sensor_manifest=sensor_manifest,
            query_points=args.query_points,
            generation_steps=args.generation_steps,
            device_name=args.device,
            report_name=args.report_name,
            weight_selection=args.weight_selection,
        )
        print(report)
        return 0

    if args.command == "visualize-run":
        if args.eval_coherence and args.eval_set is None:
            parser.error("--eval-coherence requires --eval-set")
        if args.extraview_coherence and not args.eval_coherence:
            parser.error("--extraview-coherence requires --eval-coherence")
        if args.extraview_coherence and "global_distribution" not in args.eval_coherence:
            parser.error(
                "--extraview-coherence currently requires global_distribution in --eval-coherence"
            )
        run_dir = args.run.resolve() if args.run.is_absolute() else (case_dir / args.run).resolve()
        sensor_config = args.sensor_config
        if sensor_config is not None and not sensor_config.is_absolute():
            sensor_config = (case_dir / sensor_config).resolve()
        sensor_manifest = args.sensor_manifest
        if sensor_manifest is not None and not sensor_manifest.is_absolute():
            sensor_manifest = (case_dir / sensor_manifest).resolve()
        output = args.output
        if output is not None and not output.is_absolute():
            output = Path.cwd() / output
        if args.eval_set is not None:
            from .evaluation.reconstruction_set import evaluate_reconstruction_set

            figure = evaluate_reconstruction_set(
                run_dir,
                case_dir=case_dir,
                split=args.eval_set,
                checkpoint=args.checkpoint,
                sensor_config=sensor_config,
                sensor_manifest=sensor_manifest,
                generation_steps=args.generation_steps,
                device_name=args.device,
                output_path=output,
                weight_selection=args.weight_selection,
                max_samples=args.eval_samples,
                coherence_families=args.eval_coherence,
                extra_coherence_views=args.extraview_coherence,
                cross_spectrum_aggregation=args.cross_spectrum_aggregation,
                statistic_scale=args.stat_scale,
                compare_source=not args.no_base_comparison,
            )
            print(figure)
            return 0

        from .evaluation.reconstruction_visualization import visualize_run

        figure = visualize_run(
            run_dir,
            case_dir=case_dir,
            checkpoint=args.checkpoint,
            split=args.split,
            sample_index=args.snapshot_index,
            sensor_config=sensor_config,
            sensor_manifest=sensor_manifest,
            generation_steps=args.generation_steps,
            device_name=args.device,
            output_path=output,
            weight_selection=args.weight_selection,
            contour_levels=args.contour_levels,
        )
        print(figure)
        return 0

    if args.command == "fork-scale":
        from .training.fork_control import create_scale_fork

        run_dir = create_scale_fork(
            case_dir, args.parent_run,
            parent_checkpoint=args.parent_checkpoint,
            parent_checkpoint_sha256=args.parent_checkpoint_sha256,
            experiment_name=args.experiment_name,
            start_epoch=args.start_epoch,
            end_epoch=args.end_epoch,
            device=args.device,
            scale_additive_mode=args.scale_additive_mode,
        )
        print(run_dir)
        return 0

    if args.command == "post-train":
        if args.diagnose is not None:
            if args.config or args.resume or args.override or args.max_steps is not None or args.stop_at_epoch is not None or args.capture_score_components:
                parser.error("--diagnose reads the recorded run and accepts only diagnostic options")
            from .evaluation.post_training_diagnostics import diagnose_post_training

            print(diagnose_post_training(
                (case_dir / args.diagnose).resolve(),
                case_name=case_name,
                checkpoints=args.checkpoint or ["last"],
                phase=args.diagnostic_phase,
                device_name=args.device,
            ))
            return 0
        if args.checkpoint or args.device or args.diagnostic_phase != "all":
            parser.error("--checkpoint, --diagnostic-phase and --device require --diagnose")
        if args.config is None:
            if args.resume is None:
                parser.error("post-train requires --config, --resume or --diagnose")
            args.config = args.resume.resolve() / "resolved_config.yaml"
        if (args.check_source or args.check_support) and (args.resume or args.max_steps is not None or args.stop_at_epoch is not None or args.capture_score_components):
            parser.error("support and SOURCE checks accept only a fresh configuration and overrides")

    config_path = (
        args.config.resolve() if args.config.is_absolute() else (case_dir / args.config).resolve()
    )
    config = _load_case_config(
        config_path,
        case_dir,
        case_name,
        args.override,
        validate_stage=args.command != "validate",
    )

    if args.command == "post-train" and args.check_support:
        from .training.spatial_observation import inspect_increment_support

        dataset = open_field_dataset(config["dataset"], split="train")
        try:
            print(json.dumps(inspect_increment_support(dataset, config), indent=2))
        finally:
            dataset.close()
        return 0

    if args.command == "validate":
        # Dataset-only catalog configs remain valid inputs. Complete training
        # configs additionally receive the same stage checks as an actual run.
        if "stage" in config:
            validate_config(config)
        report = validate_dataset(config["dataset"]["path"], config["dataset"].get("field_names"))
        data = config["dataset"]
        measure = data.get("physical_measure")
        static_base_grid = (
            config.get("stage") == "base_training"
            and isinstance(measure, dict)
            and measure.get("provider") == "structured_domain"
        )
        if report["valid"] and (data.get("normalization_stats_path") or static_base_grid):
            dataset = open_field_dataset(data, split="train")
            try:
                report["normalization"] = {
                    "method": dataset.normalizer.method,
                    "digest": dataset.normalizer.digest(),
                    "statistics_path": data.get("normalization_stats_path"),
                }
                if static_base_grid:
                    report["native_grid"] = {
                        "shape": list(dataset.data_spec.logical_shape),
                        "valid_sites": len(dataset.valid_sites),
                    }
            finally:
                dataset.close()
        report["benchmark_eligible"] = bool(config["dataset"].get("benchmark_eligible", True))
        report["formal_benchmark_valid"] = bool(report["valid"] and report["benchmark_eligible"])
        if not report["benchmark_eligible"]:
            report["warnings"].append(
                "dataset is registered for integration only, not formal comparison"
            )
        print(json.dumps(report, indent=2, sort_keys=True))
        return int(not report["valid"])

    if args.command == "build-manifest":
        dataset = open_field_dataset(config["dataset"], split=args.split)
        sample_count = min(len(dataset), args.max_samples)
        if sample_count < 1:
            raise ValueError(f"split {args.split!r} contains no samples")
        samples = [dataset[index] for index in range(sample_count)]
        batch = build_observation_batch(
            samples,
            sensor_protocol_from_config(config),
            query_points=args.query_points,
        )
        manifest = manifest_from_batch(batch, config["dataset"]["path"], dataset.split_name)
        output = (
            args.output.resolve()
            if args.output.is_absolute()
            else (case_dir / args.output).resolve()
        )
        manifest.save(output)
        print(
            json.dumps(
                {"path": str(output), "sha256": manifest.digest(), "samples": sample_count},
                indent=2,
            )
        )
        dataset.close()
        return 0

    if args.command == "post-train":
        if args.check_source:
            from .training.source_preflight import preflight_post_training_source

            with redirect_stdout(sys.stderr):
                report = preflight_post_training_source(config)
            print(json.dumps(report, indent=2, allow_nan=False))
            return int(not report["passed"])
        if "physics" in config and "coherence" not in config:
            if args.capture_score_components:
                parser.error("--capture-score-components is unsupported for physics-only post-training")
            if args.stop_at_epoch is not None:
                parser.error("--stop-at-epoch requires coherence post-training")
            from .training.physics_post_training import run_physics_post_training

            run_dir = run_physics_post_training(
                config,
                case_dir=case_dir,
                max_steps=args.max_steps,
                resume=args.resume,
            )
        else:
            from .training.post_training import run_post_training

            milestone = {"stop_at_epoch": args.stop_at_epoch} if args.stop_at_epoch is not None else {}
            run_dir = run_post_training(
                config,
                case_dir=case_dir,
                max_steps=args.max_steps,
                resume=args.resume,
                capture_score_components=args.capture_score_components,
                **milestone,
            )
        print(run_dir)
        return 0

    if args.command == "train-direct":
        from .training.direct_physics import run_direct_physics_training

        run_dir = run_direct_physics_training(
            config, case_dir=case_dir, max_steps=args.max_steps, resume=args.resume
        )
        print(run_dir)
        return 0

    from .training.base_training import run_base_training

    run_dir = run_base_training(
        config, case_dir=case_dir, max_steps=args.max_steps, resume=args.resume
    )
    print(run_dir)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Use a case-local run.py entrypoint.")
    parser.parse_args()
    parser.error("launch from cases/<case>/run.py so case context is explicit")
    return 2
