"""Validate stage separation plus high-value model and observation invariants."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .schema import STAGE_SCHEMAS
from .spatial_support import native_prefit, prefit_point_count, validate_native_capacity

COMMON_KEYS = {
    "stage",
    "case",
    "dataset",
    "model",
    "observations",
    "optimization",
    "runtime",
    "output",
    "evaluation",
    "checkpointing",
    "source_run",
    "source_checkpoint",
    "coherence",
    "physics",
    "notes",
    "source",
    "inherit_base_config",
    "objectives",
    "rollout",
    "observation_consistency",
    "benchmark_telemetry",
    "trainable",
    "posttrain_fidelity",
    "residual",
}


def _reject_unknown(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unknown {path} keys: {unknown}")


def _require_mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping")
    return value


def _coherence_component_enabled(
    family_name: str, component_name: str, settings: Mapping[str, Any]
) -> bool:
    """Resolve component activation without implicitly enabling unstable terms."""
    default_enabled = not (family_name == "cross_spectrum" and component_name == "self_spectrum")
    return bool(settings.get("enabled", default_enabled))


def _validate_common_sections(config: Mapping[str, Any]) -> None:
    dataset = _require_mapping(config, "dataset")
    _reject_unknown(
        dataset,
        {
            "path",
            "split",
            "reconstruction_unit",
            "field_names",
            "field_units",
            "normalization",
            "normalization_stats_path",
            "physical_measure",
            "time_stride",
            "benchmark_eligible",
            "allow_nonbenchmark",
            "coordinate_dim",
            "grid_shape",
            "grid_mapping_verified",
            "coordinate_reorder",
            "include_temporal_derivative",
            "augmentation",
        },
        "dataset",
    )
    if not dataset.get("path"):
        raise ValueError("dataset.path is required")
    if dataset.get("reconstruction_unit", "snapshot") not in {
        "snapshot",
        "space_time_trajectory",
    }:
        raise ValueError("dataset.reconstruction_unit is invalid")
    if int(dataset.get("time_stride", 1)) < 1:
        raise ValueError("dataset.time_stride must be positive")
    if "normalization_stats_path" in dataset:
        if not str(dataset["normalization_stats_path"]).strip():
            raise ValueError("dataset.normalization_stats_path must be non-empty")
        if dataset.get("normalization") not in {"mean_std", "robust_99"}:
            raise ValueError(
                "dataset.normalization_stats_path requires normalization=mean_std or robust_99"
            )
    names = dataset.get("field_names")
    units = dataset.get("field_units")
    if names is not None and (not names or len(set(names)) != len(names)):
        raise ValueError("dataset.field_names must be non-empty and unique")
    if names is not None and units is not None and len(names) != len(units):
        raise ValueError("dataset.field_units must align with field_names")
    if "normalization_stats_path" in dataset and not names:
        raise ValueError("dataset.field_names is required with normalization_stats_path")

    observations = _require_mapping(config, "observations")
    _reject_unknown(
        observations,
        {
            "protocol",
            "seed",
            "fields",
            "shared_locations",
            "spatial_downsample_ratio",
            "temporal_downsample_ratio",
            "phase",
            "requires_validated_grid_mapping",
        },
        "observations",
    )
    if observations.get("protocol", "random_uniform") not in {
        "random_uniform",
        "structured_stride",
        "structured_block_mean",
        "uniform_spacetime_stride",
    }:
        raise ValueError("observations.protocol is invalid")
    if dataset.get("augmentation"):
        augmentation = dataset["augmentation"]
        _reject_unknown(augmentation, {"kind", "vector_fields"}, "dataset.augmentation")
        if (
            augmentation.get("kind") != "periodic_translate_rot90"
            or observations.get("protocol") != "structured_block_mean"
        ):
            raise ValueError(
                "periodic_translate_rot90 currently requires structured_block_mean observations"
            )
        if dataset.get("reconstruction_unit", "snapshot") != "snapshot" or config.get("physics"):
            raise ValueError("augmentation requires snapshot data without paired physics context")
    fields = observations.get("fields", {})
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("observations.fields must be a non-empty mapping")
    for name, settings in fields.items():
        if not isinstance(settings, Mapping):
            raise TypeError(f"observations.fields.{name} must be a mapping")
        _reject_unknown(
            settings,
            {"count", "count_min", "count_max"},
            f"observations.fields.{name}",
        )
        if "count" in settings:
            if set(settings) != {"count"} or int(settings["count"]) < 1:
                raise ValueError(
                    f"observations.fields.{name}.count must be the sole positive count setting"
                )
        else:
            low = int(settings.get("count_min", 0))
            high = int(settings.get("count_max", 0))
            if low < 1 or high < low:
                raise ValueError(f"observations.fields.{name} has an invalid count range")

    runtime = _require_mapping(config, "runtime")
    runtime_keys = {
        "seed",
        "device",
        "deterministic",
        "strict_algorithms",
        "num_workers",
        "progress",
        "plot_every_steps",
        "data_strategy",
        "vram_dataset_threshold_gb",
        "ordered_base_recording",
        "prefit_frame_chunk_size",
    }
    _reject_unknown(runtime, runtime_keys, "runtime")
    chunk = runtime.get("prefit_frame_chunk_size", 8)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("runtime.prefit_frame_chunk_size must be a positive integer")
    if "ordered_base_recording" in runtime:
        if not isinstance(runtime["ordered_base_recording"], bool):
            raise TypeError("runtime.ordered_base_recording must be boolean")
        if config["stage"] != "base_training" or config["model"].get("name") not in {
            "latent_fm", "mlp_rbf", "voronoi_cnn", "diffusion_reconstruct",
        }:
            raise ValueError(
                "runtime.ordered_base_recording requires LatentFM, MLP-RBF, Voronoi-CNN, "
                "or DiffusionReconstruct base training"
            )
    if "strict_algorithms" in runtime:
        if not isinstance(runtime["strict_algorithms"], bool):
            raise TypeError("runtime.strict_algorithms must be boolean")
        coherence_post_training = config["stage"] == "post_training" and "coherence" in config
        mlp_rbf_base_training = (
            config["stage"] == "base_training" and config["model"].get("name") == "mlp_rbf"
        )
        if not (coherence_post_training or mlp_rbf_base_training):
            raise ValueError(
                "runtime.strict_algorithms requires coherence post-training or MLP-RBF base training"
            )
        if runtime["strict_algorithms"] and runtime.get("deterministic", True) is not True:
            raise ValueError("runtime.strict_algorithms requires deterministic runtime")
    if int(runtime.get("num_workers", 0)) < 0:
        raise ValueError("runtime.num_workers must be non-negative")
    if "progress" in runtime and not isinstance(runtime["progress"], bool):
        raise TypeError("runtime.progress must be boolean")
    if int(runtime.get("plot_every_steps", 10)) < 1:
        raise ValueError("runtime.plot_every_steps must be a positive epoch interval")
    if runtime.get("data_strategy", "auto") not in {"auto", "vram", "async_cpu"}:
        raise ValueError("runtime.data_strategy must be auto, vram, or async_cpu")
    if float(runtime.get("vram_dataset_threshold_gb", 20.0)) <= 0:
        raise ValueError("runtime.vram_dataset_threshold_gb must be positive")
    output = _require_mapping(config, "output")
    _reject_unknown(output, {"experiment_name"}, "output")
    if not output.get("experiment_name"):
        raise ValueError("output.experiment_name is required")
    evaluation = config.get("evaluation", {})
    if not isinstance(evaluation, Mapping):
        raise TypeError("evaluation must be a mapping")
    _reject_unknown(
        evaluation,
        {
            "split",
            "max_samples",
            "query_points",
            "generation_steps",
            "seed",
            "preview",
            "sample_selection",
            "sample_indices",
            "sensor_counts",
            "sensor_seed",
            "members",
            "native_topology",
            "group_size",
            "batch_size",
            "external_assessment",
            "reconstruction_panel",
        },
        "evaluation",
    )
    external_assessment = config.get("evaluation", {}).get("external_assessment", False)
    if not isinstance(external_assessment, bool):
        raise TypeError("evaluation.external_assessment must be boolean")
    if external_assessment:
        if config["stage"] != "post_training" and not (
            runtime.get("ordered_base_recording") and config["model"].get("name") == "latent_fm"
        ):
            raise ValueError("external assessment requires post-training or ordered LatentFM base training")
        if config.get("evaluation", {}).get("preview", {}).get("enabled", True):
            raise ValueError("external assessment requires evaluation.preview.enabled: false")
        if config.get("checkpointing", {}).get("selection_metric") == "topology_with_fidelity":
            raise ValueError("external assessment cannot use internal topology selection")
    group_size = config.get("evaluation", {}).get("group_size")
    evaluation_batch_size = evaluation.get("batch_size")
    if evaluation_batch_size is not None and (
        isinstance(evaluation_batch_size, bool)
        or not isinstance(evaluation_batch_size, int)
        or evaluation_batch_size < 1
    ):
        raise ValueError("evaluation.batch_size must be a positive integer")
    if evaluation_batch_size is not None and not config.get("coherence", {}).get(
        "scalable_anchored_coherence", {}
    ).get("enabled", False):
        raise ValueError("evaluation.batch_size requires independent scalable coherence scores")
    if group_size is not None and (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size < 1
        or int(config["evaluation"].get("max_samples", 1)) % group_size
    ):
        raise ValueError("evaluation.group_size must exactly divide max_samples")
    if config.get("evaluation", {}).get("sample_selection", "first") not in {"first", "uniform"}:
        raise ValueError("evaluation.sample_selection must be first or uniform")
    for key in ("max_samples", "query_points", "generation_steps"):
        if key in evaluation and evaluation[key] is not None and int(evaluation[key]) < 1:
            raise ValueError(f"evaluation.{key} must be positive")
    preview = evaluation.get("preview", {})
    if not isinstance(preview, Mapping):
        raise TypeError("evaluation.preview must be a mapping")
    _reject_unknown(
        preview,
        {
            "enabled",
            "every_epochs",
            "loss_every_epochs",
            "reconstruct_every_epochs",
            "split",
            "sample_index",
            "query_points",
            "generation_steps",
            "seed",
            "keep_history",
        },
        "evaluation.preview",
    )
    for key in ("enabled", "keep_history"):
        if key in preview and not isinstance(preview[key], bool):
            raise TypeError(f"evaluation.preview.{key} must be boolean")
    for key, default in (
        ("every_epochs", 10),
        ("loss_every_epochs", 10),
        ("reconstruct_every_epochs", 500),
    ):
        if int(preview.get(key, default)) < 1:
            raise ValueError(f"evaluation.preview.{key} must be positive")
    optimization = config.get("optimization", {})
    multitask = optimization.get("multitask", {}) if isinstance(optimization, Mapping) else {}
    has_external_policy = isinstance(multitask, Mapping) and ("external_policy" in multitask)
    if (
        {"loss_every_epochs", "reconstruct_every_epochs"} & set(preview)
        and not bool(preview.get("enabled", True))
        and not has_external_policy
    ):
        raise ValueError("modern evaluation.preview validation monitoring must be enabled")
    if int(preview.get("sample_index", 0)) < 0:
        raise ValueError("evaluation.preview.sample_index must be non-negative")
    for key in ("query_points", "generation_steps"):
        if preview.get(key) is not None and int(preview[key]) < 1:
            raise ValueError(f"evaluation.preview.{key} must be positive when provided")
    if preview.get("split", "validation") not in {"train", "validation", "test"}:
        raise ValueError("evaluation.preview.split is invalid")

    checkpointing = config.get("checkpointing", {})
    if not isinstance(checkpointing, Mapping):
        raise TypeError("checkpointing must be a mapping")
    _reject_unknown(
        checkpointing,
        {
            "enabled",
            "every_epochs",
            "every_steps",
            "epochs",
            "save_epoch_one",
            "save_epoch_zero",
            "panel_milestones_only",
            "selection_metric",
            "validation_every_epochs",
        },
        "checkpointing",
    )
    for key in ("enabled", "save_epoch_one", "save_epoch_zero", "panel_milestones_only"):
        if key in checkpointing and not isinstance(checkpointing[key], bool):
            raise TypeError(f"checkpointing.{key} must be boolean")
    if int(checkpointing.get("every_epochs", 10)) < 1:
        raise ValueError("checkpointing.every_epochs must be positive")
    if checkpointing.get("panel_milestones_only") and (
        not checkpointing.get("epochs") or "validation_every_epochs" in checkpointing
    ):
        raise ValueError("panel_milestones_only requires epochs and excludes validation_every_epochs")
    if "every_steps" in checkpointing:
        interval = checkpointing["every_steps"]
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("checkpointing.every_steps must be a positive integer")
    if "validation_every_epochs" in checkpointing:
        interval = checkpointing["validation_every_epochs"]
        if isinstance(interval, bool) or int(interval) != interval or int(interval) < 1:
            raise ValueError("checkpointing.validation_every_epochs must be a positive integer")
        if checkpointing.get("selection_metric") not in {
            "topology_with_fidelity",
            "reconstruction_mse",
        }:
            raise ValueError(
                "validation_every_epochs requires topology_with_fidelity or reconstruction_mse"
            )
    if "epochs" in checkpointing:
        epochs = checkpointing["epochs"]
        if (
            not isinstance(epochs, (list, tuple))
            or not epochs
            or any(int(epoch) < 1 for epoch in epochs)
        ):
            raise ValueError("checkpointing.epochs must be a non-empty list of positive epochs")
        if len({int(epoch) for epoch in epochs}) != len(epochs):
            raise ValueError("checkpointing.epochs must not contain duplicates")
    if checkpointing.get("selection_metric", "native_validation_loss") not in {
        "native_validation_loss",
        "reconstruction_mse",
        "topology_with_fidelity",
    }:
        raise ValueError(
            "checkpointing.selection_metric must be native_validation_loss or reconstruction_mse"
        )
    external_policy = (
        config.get("optimization", {}).get("multitask", {}).get("external_policy")
        if isinstance(config.get("optimization", {}), Mapping)
        and isinstance(config.get("optimization", {}).get("multitask", {}), Mapping)
        else None
    )
    if (
        checkpointing.get("selection_metric") == "reconstruction_mse"
        and not bool(preview.get("enabled", True))
        and external_policy is None
    ):
        raise ValueError("reconstruction_mse checkpoint selection requires preview.enabled=true")

    panel = evaluation.get("reconstruction_panel")
    if panel is not None:
        if not isinstance(panel, Mapping):
            raise TypeError("evaluation.reconstruction_panel must be a mapping")
        _reject_unknown(
            panel,
            {"sample_indices", "seeds", "generation_steps"},
            "evaluation.reconstruction_panel",
        )
        if config.get("stage") != "base_training":
            raise ValueError("evaluation.reconstruction_panel currently requires base_training")
        if checkpointing.get("selection_metric") != "reconstruction_mse":
            raise ValueError("reconstruction_panel requires selection_metric=reconstruction_mse")
        for key in ("sample_indices", "seeds"):
            values = panel.get(key)
            if (
                not isinstance(values, (list, tuple))
                or not values
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"reconstruction_panel.{key} must be unique non-negative integers")
        if int(panel.get("generation_steps", evaluation.get("generation_steps", 32))) < 1:
            raise ValueError("reconstruction_panel.generation_steps must be positive")

    telemetry = config.get("benchmark_telemetry", {})
    if not isinstance(telemetry, Mapping):
        raise TypeError("benchmark_telemetry must be a mapping")
    _reject_unknown(telemetry, {"enabled", "sample_steps"}, "benchmark_telemetry")
    if "enabled" in telemetry and not isinstance(telemetry["enabled"], bool):
        raise TypeError("benchmark_telemetry.enabled must be boolean")
    if int(telemetry.get("sample_steps", 0)) < 0:
        raise ValueError("benchmark_telemetry.sample_steps must be non-negative")


def _validate_optimization_values(settings: Mapping[str, Any]) -> None:
    for key in ("epochs", "batch_size"):
        if key in settings and int(settings[key]) < 1:
            raise ValueError(f"optimization.{key} must be positive")
    if "lr" in settings and float(settings["lr"]) <= 0:
        raise ValueError("optimization.lr must be positive")
    if float(settings.get("weight_decay", 0.0)) < 0:
        raise ValueError("optimization.weight_decay must be non-negative")
    if settings.get("grad_clip") is not None and float(settings["grad_clip"]) <= 0:
        raise ValueError("optimization.grad_clip must be positive when provided")
    backward_loss_scale = float(settings.get("backward_loss_scale", 1.0))
    if not math.isfinite(backward_loss_scale) or not 0 < backward_loss_scale <= 1:
        raise ValueError("optimization.backward_loss_scale must be finite and in (0, 1]")
    if "adaptive_backward_scaling" in settings and not isinstance(
        settings["adaptive_backward_scaling"], bool
    ):
        raise TypeError("optimization.adaptive_backward_scaling must be boolean")


def _validate_lr_warmup(settings: Mapping[str, Any]) -> None:
    """Validate the optional post-training schedule for the model optimizer."""
    if "lr_warmup" not in settings:
        return
    warmup = settings["lr_warmup"]
    if not isinstance(warmup, Mapping):
        raise TypeError("optimization.lr_warmup must be a mapping")
    _reject_unknown(warmup, {"enabled", "start_lr", "updates", "epochs"}, "optimization.lr_warmup")
    if "enabled" not in warmup or not isinstance(warmup["enabled"], bool):
        raise TypeError("optimization.lr_warmup.enabled must be boolean")

    enabled = warmup["enabled"]
    if enabled and "start_lr" not in warmup:
        raise ValueError("optimization.lr_warmup.start_lr is required when enabled")
    if "updates" in warmup and "epochs" in warmup:
        raise ValueError("optimization.lr_warmup cannot define both epochs and updates")
    if enabled and "updates" not in warmup and "epochs" not in warmup:
        raise ValueError("optimization.lr_warmup.updates is required when enabled")

    if "epochs" in warmup:
        _method_parameter(warmup["epochs"], "optimization.lr_warmup.epochs")

    start_lr = None
    if "start_lr" in warmup:
        start_lr = _method_parameter(warmup["start_lr"], "optimization.lr_warmup.start_lr")

    if "updates" in warmup:
        updates = warmup["updates"]
        if isinstance(updates, bool) or not isinstance(updates, int):
            raise ValueError("optimization.lr_warmup.updates must be an integer")
        if enabled and updates < 2:
            raise ValueError("optimization.lr_warmup.updates must be >= 2 when enabled")

    if enabled:
        if "lr" not in settings:
            raise ValueError("optimization.lr is required when optimization.lr_warmup is enabled")
        base_lr = _method_parameter(settings["lr"], "optimization.lr")
        if start_lr is None or start_lr > base_lr:
            raise ValueError("optimization.lr_warmup.start_lr must be <= optimization.lr")


def _method_parameter(value: Any, path: str, *, allow_zero: bool = False) -> float:
    """Validate one numeric multitask method parameter without accepting bools or NaNs."""
    message = f"{path} must be a finite {'nonnegative' if allow_zero else 'positive'} number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)  # noqa: TRY004
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        raise ValueError(
            f"{path} must be a finite {'nonnegative' if allow_zero else 'positive'} number"
        )
    return number


def _validate_multitask_interface(
    multitask: Mapping[str, Any],
    name: str,
    methods: frozenset[str],
    default_method: str,
    parameter_defaults: Mapping[str, Mapping[str, float]],
) -> None:
    if name not in multitask:
        return
    interface = multitask[name]
    if not isinstance(interface, Mapping):
        raise TypeError(f"optimization.multitask.{name} must be a mapping")

    method = interface.get("method", default_method)
    if not isinstance(method, str) or method not in methods:
        raise ValueError(f"optimization.multitask.{name}.method must be one of {sorted(methods)}")
    method_parameters = parameter_defaults.get(method)
    allowed = {"method", method} if method_parameters is not None else {"method"}
    _reject_unknown(interface, allowed, f"optimization.multitask.{name}")
    if method_parameters is None:
        return

    parameter_key = method
    parameters = interface.get(parameter_key, {})
    if not isinstance(parameters, Mapping):
        raise TypeError(f"optimization.multitask.{name}.{parameter_key} must be a mapping")
    _reject_unknown(
        parameters,
        set(method_parameters),
        f"optimization.multitask.{name}.{parameter_key}",
    )
    for key, default in method_parameters.items():
        value = parameters.get(key, default)
        _method_parameter(
            value,
            f"optimization.multitask.{name}.{parameter_key}.{key}",
            allow_zero=(name == "outer_aggregation" and key == "c"),
        )


def _validate_external_policy(multitask: Mapping[str, Any]) -> None:
    """Validate the opt-in external fidelity-policy selector and its defaults."""
    external = multitask.get("external_policy")
    if not isinstance(external, Mapping):
        raise TypeError("optimization.multitask.external_policy must be a mapping")

    method = external.get("method")
    methods = {"lagrangian", "rectify", "extended_log_barrier"}
    if not isinstance(method, str) or method not in methods:
        raise ValueError(
            f"optimization.multitask.external_policy.method must be one of {sorted(methods)}"
        )
    allowed = {"method", "vector_reduction", "objective_scale"}
    if method == "lagrangian":
        allowed.add("lagrangian")
    elif method == "extended_log_barrier":
        allowed.add("extended_log_barrier")
    _reject_unknown(external, allowed, "optimization.multitask.external_policy")
    if external.get("vector_reduction") != "sum":
        raise ValueError("optimization.multitask.external_policy.vector_reduction must be sum")
    if external.get("objective_scale", "source_mean") != "source_mean":
        raise ValueError(
            "optimization.multitask.external_policy.objective_scale must be source_mean"
        )

    parameter_defaults: dict[str, tuple[dict[str, float], set[str]]] = {
        "lagrangian": (
            {"dual_lr": 0.01, "penalty_interval_updates": 1},
            {"penalty_interval_updates"},
        ),
        "extended_log_barrier": (
            {
                "t_initial": 1.0,
                "growth_factor": 1.1,
                "update_interval": 100,
                "t_max": 100.0,
            },
            {"update_interval"},
        ),
    }
    if method not in parameter_defaults:
        return
    parameter_key = method
    parameters = external.get(parameter_key, {})
    if not isinstance(parameters, Mapping):
        raise TypeError(f"optimization.multitask.external_policy.{parameter_key} must be a mapping")
    defaults, integer_keys = parameter_defaults[method]
    _reject_unknown(
        parameters,
        set(defaults) | ({"epoch_calibrated_pi", "control_schedule", "control_release_epochs",
                          "control_reference", "control_allowance_fraction",
                          "field_control_allowance_fractions"}
                         if method == "lagrangian" else set()),
        f"optimization.multitask.external_policy.{parameter_key}",
    )
    if method == "lagrangian":
        schedule = parameters.get("control_schedule")
        if "control_reference" in parameters and (
            parameters["control_reference"] != "paired_source" or parameters.get("epoch_calibrated_pi") is None
        ):
            raise ValueError("paired_source control_reference requires epoch_calibrated_pi")
        if "control_allowance_fraction" in parameters:
            fraction = _method_parameter(parameters["control_allowance_fraction"], "control_allowance_fraction")
            if parameters.get("control_reference") != "paired_source" or fraction > 1.0:
                raise ValueError("control_allowance_fraction must be at most one and requires paired_source")
        if "field_control_allowance_fractions" in parameters:
            fractions = parameters["field_control_allowance_fractions"]
            if (parameters.get("control_reference") != "paired_source"
                    or not isinstance(fractions, Mapping) or not fractions
                    or any(not isinstance(field, str) or not field for field in fractions)):
                raise ValueError("field_control_allowance_fractions requires paired_source and named fields")
            for field, value in fractions.items():
                if _method_parameter(value, f"field_control_allowance_fractions.{field}") > 1.0:
                    raise ValueError("field_control_allowance_fractions must be at most one")
        if "control_schedule" in parameters and schedule not in ("lr_warmup_smoothstep", "epoch_smoothstep"):
            raise ValueError("unsupported fidelity control_schedule")
        if schedule is not None and parameters.get("epoch_calibrated_pi") is None:
            raise ValueError("fidelity control_schedule requires epoch_calibrated_pi")
        if schedule == "epoch_smoothstep":
            _method_parameter(parameters.get("control_release_epochs"), "control_release_epochs")
        elif "control_release_epochs" in parameters:
            raise ValueError("control_release_epochs requires fidelity control_schedule=epoch_smoothstep")
    if method == "lagrangian" and "epoch_calibrated_pi" in parameters:
        pi = parameters["epoch_calibrated_pi"]
        required = {"gamma", "tau_epochs", "horizon_epochs"}
        if (not isinstance(pi, Mapping) or not required <= set(pi)
                or set(pi) - required - {"steps_per_epoch", "field_gain_multipliers"}):
            raise ValueError("epoch_calibrated_pi requires gamma, tau_epochs and horizon_epochs; steps_per_epoch is optional")
        for key in required | ({"steps_per_epoch"} & set(pi)):
            _method_parameter(pi[key], f"epoch_calibrated_pi.{key}", allow_zero=key == "gamma")
        field_gains = pi.get("field_gain_multipliers", {})
        if not isinstance(field_gains, Mapping) or any(
            not isinstance(field, str) or not field for field in field_gains
        ):
            raise ValueError("epoch_calibrated_pi.field_gain_multipliers requires a field-name mapping")
        for field, gain in field_gains.items():
            _method_parameter(gain, f"epoch_calibrated_pi.field_gain_multipliers.{field}")
        invalid_clock = "steps_per_epoch" in pi and (
            isinstance(pi["steps_per_epoch"], bool) or not isinstance(pi["steps_per_epoch"], int)
        )
        if invalid_clock or parameters.get("penalty_interval_updates", 1) != 1:
            raise ValueError("epoch_calibrated_pi requires integer steps_per_epoch and penalty_interval_updates=1")
    values: dict[str, float] = {}
    for key, default in defaults.items():
        value = parameters.get(key, default)
        values[key] = _method_parameter(
            value,
            f"optimization.multitask.external_policy.{parameter_key}.{key}",
        )
        if key in integer_keys and (
            int(values[key]) != values[key]
            or (method == "lagrangian" and not isinstance(value, int))
        ):
            raise ValueError(
                f"optimization.multitask.external_policy.{parameter_key}.{key} "
                "must be a positive integer"
            )
    if method == "extended_log_barrier":
        if values["growth_factor"] < 1:
            raise ValueError(
                "optimization.multitask.external_policy.extended_log_barrier.growth_factor "
                "must be at least 1"
            )
        if values["t_max"] < values["t_initial"]:
            raise ValueError(
                "optimization.multitask.external_policy.extended_log_barrier.t_max "
                "must be >= t_initial"
            )


def _validate_coherence_aggregation(multitask: Mapping[str, Any]) -> None:
    """Validate the explicit family-gradient aggregation used inside external policies."""
    aggregation = multitask["coherence_aggregation"]
    if not isinstance(aggregation, Mapping):
        raise TypeError("optimization.multitask.coherence_aggregation must be a mapping")
    _reject_unknown(
        aggregation,
        {"method", "family_vjp", "vjp_chunk_size"},
        "optimization.multitask.coherence_aggregation",
    )
    if aggregation.get("method") != "torchjd_config":
        raise ValueError(
            "optimization.multitask.coherence_aggregation.method must be torchjd_config"
        )
    if aggregation.get("family_vjp", "separate") not in {
        "separate", "batched", "factored", "joint_selected_family_field"
    }:
        raise ValueError("coherence_aggregation.family_vjp must be separate, batched, factored or joint_selected_family_field")
    if (aggregation.get("family_vjp") == "joint_selected_family_field"
            and aggregation.get("vjp_chunk_size", 2) != 2):
        raise ValueError("joint_selected_family_field requires vjp_chunk_size=2")
    if aggregation.get("vjp_chunk_size", 1) not in (1, 2, 3):
        raise ValueError("coherence_aggregation.vjp_chunk_size must be 1, 2 or 3")


def _validate_fidelity_budget(multitask: Mapping[str, Any]) -> None:
    budget = multitask.get("fidelity_budget", {})
    if not isinstance(budget, Mapping):
        raise TypeError("optimization.multitask.fidelity_budget must be a mapping")
    _reject_unknown(
        budget,
        {
            "metric",
            "relative_increase",
            "absolute_allowance",
            "denominator_floor",
            "calibration_batches",
            "calibration_draws",
            "calibration_seed",
            "mean_risk_scales",
            "member_allowance_fraction",
            "reference_artifact",
            "reference_law",
            "selected_point_count",
            "rotating_complement",
            "reference_member_mse_from_panel",
            "reference_member_count_reuse",
            "field_units_squared",
        },
        "optimization.multitask.fidelity_budget",
    )
    if budget.get("metric", "endpoint_mse_model_units") not in {
        "endpoint_mse_model_units",
        "physical_member_mse_model_units",
        "physical_mean_risk_model_units",
    }:
        raise ValueError("unsupported fidelity budget metric")
    if budget.get("metric") == "physical_mean_risk_model_units":
        scales = budget.get("mean_risk_scales")
        if ("absolute_allowance" in budget) == ("member_allowance_fraction" in budget) or "relative_increase" in budget:
            raise ValueError("mean risk requires exactly one absolute allowance or member allowance fraction and no relative_increase")
        if "member_allowance_fraction" in budget:
            _method_parameter(budget["member_allowance_fraction"], "member_allowance_fraction", allow_zero=True)
        if not isinstance(scales, (list, tuple)) or not scales or any(not math.isfinite(float(x)) or float(x) <= 0 for x in scales):
            raise ValueError("mean risk requires positive independent per-field mean_risk_scales")
    complement = budget.get("rotating_complement")
    if budget.get("reference_law") not in (None, "training_selected_complement_v1"):
        raise ValueError("unsupported fidelity reference_law")
    if budget.get("reference_law") == "training_selected_complement_v1" and complement is None:
        raise ValueError("training_selected_complement_v1 requires a rotating complement")
    if complement is not None:
        if (not isinstance(complement, Mapping) or set(complement) != {"points", "seed"}
                or type(complement["points"]) is not int or complement["points"] < 1
                or type(complement["seed"]) is not int or complement["seed"] < 0):
            raise ValueError("rotating_complement requires positive integer points and nonnegative integer seed")
        if budget.get("metric") not in {"physical_member_mse_model_units", "physical_mean_risk_model_units"}:
            raise ValueError("rotating_complement requires a physical field risk")
    reuse = budget.get("reference_member_mse_from_panel", False)
    if not isinstance(reuse, bool):
        raise TypeError("reference_member_mse_from_panel must be boolean")
    if reuse and (budget.get("metric") != "physical_member_mse_model_units" or budget.get("reference_artifact") is None):
        raise ValueError("reference_member_mse_from_panel requires a member-MSE metric and reference artifact")
    count_reuse = budget.get("reference_member_count_reuse", False)
    if not isinstance(count_reuse, bool):
        raise TypeError("reference_member_count_reuse must be boolean")
    if count_reuse and not reuse:
        raise ValueError("reference_member_count_reuse requires explicit member-MSE panel reuse")
    units = budget.get("field_units_squared")
    if units is not None and (not isinstance(units, (list, tuple)) or not units or any(not isinstance(unit, str) or not unit for unit in units)):
        raise ValueError("field_units_squared requires nonempty ordered field-unit strings")
    artifact = budget.get("reference_artifact")
    if artifact is not None:
        if not isinstance(artifact, Mapping) or set(artifact) != {"path", "sha256"}:
            raise ValueError("fidelity reference_artifact requires path and sha256")
        path, digest = artifact["path"], artifact["sha256"]
        if not isinstance(path, str) or not Path(path).is_absolute() or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("fidelity reference_artifact requires an absolute path and lowercase SHA-256")
    for key, default, allow_zero in (("relative_increase", 0.05, True),
                                      ("absolute_allowance", 0.0, True),
                                      ("denominator_floor", 1.0e-8, False)):
        setting = budget.get(key, default)
        values = setting if isinstance(setting, (list, tuple)) else [setting]
        if not values:
            raise ValueError(f"fidelity_budget.{key} cannot be empty")
        for value in values:
            _method_parameter(value, f"optimization.multitask.fidelity_budget.{key}", allow_zero=allow_zero)
    for key, default in (("calibration_batches", 4), ("calibration_draws", 2)):
        value = budget.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"optimization.multitask.fidelity_budget.{key} must be a positive integer"
            )
    seed = budget.get("calibration_seed", 700103)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(
            "optimization.multitask.fidelity_budget.calibration_seed must be a nonnegative integer"
        )


def _validate_multitask(optimization: Mapping[str, Any]) -> None:
    if "multitask" not in optimization:
        return
    multitask = optimization["multitask"]
    if not isinstance(multitask, Mapping):
        raise TypeError("optimization.multitask must be a mapping")
    _reject_unknown(
        multitask,
        {
            "family_scalarization",
            "outer_aggregation",
            "external_policy",
            "fidelity_budget",
            "coherence_aggregation",
            "member_dispersion_floor",
        },
        "optimization.multitask",
    )
    if optimization.get("gradient_balance", "weighted_sum") in {
        "component_constrained",
        "topology_regularized",
    }:
        raise ValueError(
            "optimization.multitask cannot be combined with constrained topology optimization"
        )

    has_external_policy = "external_policy" in multitask
    has_fidelity_budget = "fidelity_budget" in multitask
    has_coherence_aggregation = "coherence_aggregation" in multitask
    if has_fidelity_budget and not has_external_policy:
        raise ValueError("optimization.multitask.fidelity_budget requires external_policy")
    if has_coherence_aggregation and not has_external_policy:
        raise ValueError("optimization.multitask.coherence_aggregation requires external_policy")

    if "member_dispersion_floor" in multitask:
        floor = multitask["member_dispersion_floor"]
        label = "optimization.multitask.member_dispersion_floor"
        if not isinstance(floor, Mapping):
            raise TypeError(f"{label} must be a mapping")
        _reject_unknown(floor, {"fraction", "weight", "path", "sha256"}, label)
        if set(floor) != {"fraction", "weight", "path", "sha256"}:
            raise ValueError(f"{label} requires fraction, weight, path, and sha256")
        if _method_parameter(floor["fraction"], f"{label}.fraction") > 1.0:
            raise ValueError(f"{label}.fraction must be at most one")
        _method_parameter(floor["weight"], f"{label}.weight")
        if not isinstance(floor["path"], str) or not floor["path"]:
            raise ValueError(f"{label}.path must be a nonempty string")
        sha256 = floor["sha256"]
        if not isinstance(sha256, str) or len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise ValueError(f"{label}.sha256 must be a lowercase SHA-256 digest")
        if (multitask.get("coherence_aggregation", {}).get("family_vjp") != "joint_selected_family_field"
                or multitask.get("external_policy", {}).get("method") != "lagrangian"
                or multitask.get("external_policy", {}).get("lagrangian", {}).get("epoch_calibrated_pi") is None
                or multitask.get("fidelity_budget", {}).get("metric") != "physical_member_mse_model_units"
                or any(optimization.get(k) for k in ("fast_lagrangian", "execution_strategy", "lpc_ordered", "direct_supervision"))):
            raise ValueError(f"{label} requires joint selected ConFIG and epoch-calibrated member-MSE PI")

    _validate_multitask_interface(
        multitask,
        "family_scalarization",
        frozenset({"none", "fixed_sum", "stch", "dwa"}),
        "fixed_sum",
        {"stch": {"mu": 0.1}, "dwa": {"temperature": 2.0}},
    )
    if has_coherence_aggregation:
        _validate_coherence_aggregation(multitask)
        family_scalarization = multitask.get("family_scalarization", {})
        if (
            not isinstance(family_scalarization, Mapping)
            or family_scalarization.get("method") != "none"
        ):
            raise ValueError(
                "coherence_aggregation requires explicit family_scalarization.method=none"
            )
    if has_external_policy:
        if multitask.get("outer_aggregation") is not None:
            raise ValueError(
                "optimization.multitask.outer_aggregation must be null or omitted "
                "with external_policy"
            )
        if optimization.get("gradient_balance", "weighted_sum") != "weighted_sum":
            raise ValueError("external_policy cannot be combined with legacy gradient_balance")
        _validate_external_policy(multitask)
        _validate_fidelity_budget(multitask)
        lagrangian = multitask["external_policy"].get("lagrangian", {})
        if lagrangian.get("control_reference") == "paired_source" and (
            not has_coherence_aggregation
            or multitask.get("fidelity_budget", {}).get("metric") != "physical_member_mse_model_units"
            or optimization.get("model_mode", "eval") != "eval"
            or any(optimization.get(key) for key in ("fast_lagrangian", "execution_strategy", "lpc_ordered", "direct_supervision"))
        ):
            raise ValueError("paired_source control requires fresh three-family ConFIG and eval-mode physical member MSE")
        if lagrangian.get("control_schedule") is not None:
            if multitask.get("fidelity_budget", {}).get("metric") != "physical_member_mse_model_units":
                raise ValueError("fidelity control_schedule requires physical_member_mse_model_units")
            if lagrangian["control_schedule"] == "lr_warmup_smoothstep":
                warmup = optimization.get("lr_warmup", {})
                if not isinstance(warmup, Mapping) or not warmup.get("enabled", False) or "epochs" not in warmup:
                    raise ValueError("fidelity control_schedule requires enabled lr_warmup.epochs")
    else:
        _validate_multitask_interface(
            multitask,
            "outer_aggregation",
            frozenset({"sum", "torchjd_config", "upgrad", "cagrad"}),
            "sum",
            {"cagrad": {"c": 0.5}},
        )


def _validate_base_training(config: Mapping[str, Any]) -> None:
    optimization = _require_mapping(config, "optimization")
    _reject_unknown(
        optimization,
        {
            "epochs",
            "batch_size",
            "lr",
            "weight_decay",
            "grad_clip",
            "backward_loss_scale",
            "adaptive_backward_scaling",
        },
        "optimization",
    )
    _validate_optimization_values(optimization)


def _validate_post_training(config: Mapping[str, Any]) -> None:
    if "coherence" in config and "physics" in config:
        raise ValueError("post_training must select exactly one of coherence or physics")
    if not config.get("source_run") or not config.get("source_checkpoint"):
        raise ValueError("post_training requires non-empty source_run and source_checkpoint")
    source = config.get("source", {})
    _reject_unknown(
        source,
        {
            "kind",
            "channel_mapping",
            "allow_integration_source",
            "admission",
            "snapshot_receipt",
            "weight_view",
            "inherited_base_keys",
            "config_origins",
        },
        "source",
    )
    source_kind = source.get("kind", "native_run")
    if source.get("admission", "completed") not in {"completed", "frozen_snapshot"}:
        raise ValueError("invalid source admission")
    if source.get("admission") == "frozen_snapshot" and not source.get("snapshot_receipt"):
        raise ValueError("frozen snapshot requires a receipt")
    if source.get("weight_view", "live") not in {"live", "ema_materialized"}:
        raise ValueError("invalid source weight view")
    if source_kind not in {"native_run", "legacy_demo50"}:
        raise ValueError("source.kind must be native_run or legacy_demo50")
    if source_kind == "legacy_demo50" and config["model"].get("name") != "legacy_demo50":
        raise ValueError("legacy_demo50 source requires model.name=legacy_demo50")
    if "coherence" not in config:
        if "multitask" in config["optimization"]:
            raise ValueError("optimization.multitask requires coherence post-training")
        _validate_physics_settings(config["physics"])
        required = {"objectives", "rollout", "observation_consistency", "trainable"}
        missing = sorted(required - config.keys())
        if missing:
            raise ValueError(f"physics post_training is missing keys: {missing}")
        _reject_unknown(config["objectives"], {"data_retention", "physics"}, "objectives")
        for name in ("data_retention", "physics"):
            settings = config["objectives"].get(name)
            if not isinstance(settings, Mapping):
                raise TypeError(f"objectives.{name} must be a mapping")
            _reject_unknown(settings, {"enabled", "weight"}, f"objectives.{name}")
            if float(settings.get("weight", 0.0)) < 0:
                raise ValueError(f"objectives.{name}.weight must be non-negative")
        if not any(
            bool(config["objectives"][name].get("enabled", True))
            and float(config["objectives"][name].get("weight", 0.0)) > 0
            for name in ("data_retention", "physics")
        ):
            raise ValueError("physics post_training requires a positive enabled objective")
        _reject_unknown(config["rollout"], {"steps", "solver"}, "rollout")
        if int(config["rollout"].get("steps", 0)) < 1 or config["rollout"].get("solver") not in {
            "euler",
            "heun",
        }:
            raise ValueError("rollout requires steps>=1 and solver=euler or heun")
        _reject_unknown(
            config["observation_consistency"],
            {"mode", "strength", "sigma", "schedule_power", "final_clamp", "chunk_size"},
            "observation_consistency",
        )
        if config["observation_consistency"].get("mode") not in {
            "none",
            "hard",
            "endpoint",
            "endpoint_smooth",
            "native",
        }:
            raise ValueError("invalid observation_consistency.mode")
        _reject_unknown(config["trainable"], {"scope", "modules"}, "trainable")
        if config["trainable"].get("scope", "full_model") not in {"full_model", "named_modules"}:
            raise ValueError("trainable.scope must be full_model or named_modules")
        _reject_unknown(
            config["optimization"],
            {
                "epochs",
                "batch_size",
                "lr",
                "weight_decay",
                "grad_clip",
                "gradient_balance",
                "config_missing_behavior",
            },
            "optimization",
        )
        _validate_optimization_values(config["optimization"])
        if config["optimization"].get("gradient_balance", "weighted_sum") not in {
            "weighted_sum",
            "config",
        }:
            raise ValueError("optimization.gradient_balance must be weighted_sum or config")
        _reject_unknown(
            config["runtime"],
            {
                "seed",
                "device",
                "deterministic",
                "num_workers",
                "progress",
                "plot_every_steps",
                "data_strategy",
                "vram_dataset_threshold_gb",
            },
            "runtime",
        )
        _reject_unknown(config["output"], {"experiment_name"}, "output")
        return
    required_phase5 = {"objectives", "rollout", "observation_consistency", "trainable"}
    missing_phase5 = sorted(required_phase5 - config.keys())
    if missing_phase5:
        raise ValueError(f"data-driven post_training is missing keys: {missing_phase5}")

    objectives = config["objectives"]
    _reject_unknown(
        objectives, {"data_retention", "coherence", "endpoint", "source_anchor"}, "objectives"
    )
    for name in ("endpoint", "source_anchor"):
        if name not in objectives:
            continue
        term = objectives[name]
        _reject_unknown(term, {"enabled", "weight", "variance_floor"}, f"objectives.{name}")
        if not math.isfinite(float(term.get("weight", 0))) or float(term.get("weight", 0)) <= 0:
            raise ValueError(f"objectives.{name}.weight must be finite and positive")
        if (
            not math.isfinite(float(term.get("variance_floor", 1e-8)))
            or float(term.get("variance_floor", 1e-8)) <= 0
        ):
            raise ValueError(f"objectives.{name}.variance_floor must be finite and positive")
        if term.get("enabled", False) and not objectives.get("data_retention", {}).get(
            "enabled", True
        ):
            raise ValueError("endpoint/source retention requires data_retention")
    for name in ("data_retention", "coherence"):
        settings = objectives.get(name)
        if not isinstance(settings, Mapping):
            raise TypeError(f"objectives.{name} must be a mapping")
        _reject_unknown(settings, {"enabled", "weight"}, f"objectives.{name}")
        weight = float(settings.get("weight", 0.0))
        if weight < 0 or (bool(settings.get("enabled", True)) and weight <= 0):
            raise ValueError(f"enabled objectives.{name}.weight must be positive")
    if not any(
        bool(objectives[name].get("enabled", True))
        and float(objectives[name].get("weight", 0.0)) > 0
        for name in ("data_retention", "coherence")
    ):
        raise ValueError("post_training must enable at least one positive-weight objective")

    coherence = config["coherence"]
    _reject_unknown(
        coherence,
        {
            "schedule",
            "compute_budget",
            "family_balance",
            "prefit",
            "families",
            "frozen_family_artifacts",
            "scalable_anchored_coherence",
            "source_calibration",
        },
        "coherence",
    )
    scalable = coherence.get("scalable_anchored_coherence", {})
    if not isinstance(scalable, Mapping):
        raise TypeError("coherence.scalable_anchored_coherence must be a mapping")
    _reject_unknown(
        scalable,
        {"enabled", "max_samples", "candidate_count", "shape_batches", "field_floor", "adaptive", "source_members", "source_sensor_count", "source_sensor_field", "save_source_panel", "common_core", "common_prefit", "position_artifact", "allocation", "condition_query_groups", "scale_objective", "spatial_fraction", "increment_displacements", "increment_position", "scale_additive_mode", "scale_joint_kappa", "reference_seed", "shape_mixture"},
        "coherence.scalable_anchored_coherence",
    )
    if not isinstance(scalable.get("enabled", False), bool):
        raise TypeError("coherence.scalable_anchored_coherence.enabled must be boolean")
    source_calibration = coherence.get("source_calibration")
    if "source_calibration" in coherence:
        if not isinstance(source_calibration, Mapping) or not scalable.get("enabled", False):
            raise ValueError("coherence.source_calibration requires enabled scalable coherence")
        _reject_unknown(
            source_calibration, {"batch_size", "prefit_artifact", "fidelity_artifact", "auto_reuse_prefit"},
            "coherence.source_calibration",
        )
        batch_size = source_calibration.get("batch_size", 1)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("coherence.source_calibration.batch_size must be a positive integer")
        if type(source_calibration.get("auto_reuse_prefit", False)) is not bool:
            raise ValueError("source_calibration.auto_reuse_prefit must be boolean")
        for key in ("prefit_artifact", "fidelity_artifact"):
            artifact = source_calibration.get(key)
            if artifact is None:
                continue
            if (
                not isinstance(artifact, Mapping) or set(artifact) != {"path", "sha256"}
                or not isinstance(artifact["path"], str) or not Path(artifact["path"]).is_absolute()
                or not isinstance(artifact["sha256"], str) or len(artifact["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in artifact["sha256"])
            ):
                raise ValueError(f"source_calibration.{key} requires an absolute path and lowercase SHA-256")
        if source_calibration.get("prefit_artifact") is not None and (
            scalable.get("common_core") is not None or scalable.get("save_source_panel", False)
        ):
            raise ValueError("prefit_artifact reuses fitted values only and cannot supply SOURCE panel tensors")
        if source_calibration.get("fidelity_artifact") is not None:
            multitask = config["optimization"].get("multitask", {})
            if (
                multitask.get("external_policy") is None
                or multitask.get("fidelity_budget", {}).get("reference_artifact") is not None
                or config["optimization"].get("lpc_ordered") is not None
            ):
                raise ValueError("fidelity_artifact requires a scalable external policy with no other reference declaration")
    if "reference_seed" in scalable:
        reference_seed = scalable["reference_seed"]
        if isinstance(reference_seed, bool) or not isinstance(reference_seed, int) or reference_seed < 0:
            raise ValueError("coherence.scalable_anchored_coherence.reference_seed must be a nonnegative integer")
    sensor_field = scalable.get("source_sensor_field")
    if sensor_field is not None and (not isinstance(sensor_field, str) or sensor_field not in config["observations"]["fields"]):
        raise ValueError("source_sensor_field must identify a declared observed field")
    if scalable.get("scale_objective", "composite") not in {"composite", "joint_anchor", "increment"}:
        raise ValueError("scale_objective must be composite, joint_anchor or increment")
    measure = config["dataset"].get("physical_measure")
    periodic = isinstance(measure, Mapping) and measure.get("provider") == "uniform_periodic_grid"
    structured = isinstance(measure, Mapping) and measure.get("provider") == "structured_domain"
    if structured:
        topology = coherence["families"]["topology"]
        raster = topology["geometry"]
        budget = config["optimization"].get("multitask", {}).get("fidelity_budget", {})
        if (not native_prefit(config) or budget.get("selected_point_count") != "native"
                or budget.get("rotating_complement") or scalable.get("scale_objective") != "increment"
                or config["evaluation"].get("query_points") is not None
                or config["observations"].get("protocol", "random_uniform") != "random_uniform"):
            raise ValueError("structured_domain needs native prefit and field risk, increment Scale, null evaluation queries and random_uniform sensors")
        if (raster.get("native_masked") is not True or raster.get("grid_shape") != config["dataset"].get("grid_shape")
                or raster.get("periodic") or raster.get("antialias_downsample")
                or raster.get("raster_mapping","legacy_v1") != "legacy_v1"
                or topology.get("filtration",{}).get("smoothing_sigma") != 0):
            raise ValueError("structured_domain needs native_masked Shape on dataset.grid_shape without smoothing, periodicity or downsampling")
    # A periodic xy plane can retain a constant third column for its SOURCE model.
    dimensions = config["dataset"].get("coordinate_dim")
    spatial_dimensions = 2 if periodic and dimensions == 3 else dimensions
    if "increment_position" in scalable:
        from ..coherence.increment_position import validate_position

        if scalable.get("scale_objective") != "increment":
            raise ValueError("increment_position requires increment Scale")
        validate_position(scalable["increment_position"], spatial_dimensions)
    if "spatial_fraction" in scalable:
        fraction = scalable["spatial_fraction"]
        if (scalable.get("scale_objective") != "increment"
                or type(fraction) not in (float, int) or not 0 < fraction <= 1):
            raise ValueError("spatial_fraction requires increment Scale and a fraction in (0, 1]")
        raster = coherence.get("families", {}).get("topology", {}).get("geometry", {})
        if (spatial_dimensions != 2 or bool(raster.get("periodic")) != periodic
                or tuple(raster.get("axes", (0, 1))) != (0, 1)
                or scalable.get("position_artifact") is not None):
            raise ValueError("2D x,y spatial SSS needs matching periodic or nonperiodic boundaries")
        if periodic:
            raw_periods = measure.get("periods")
            if (not isinstance(raw_periods, (list, tuple)) or len(raw_periods) != 2
                    or any(type(p) not in (int, float) or not math.isfinite(p) or p <= 0 for p in raw_periods)):
                raise ValueError("periodic SSS requires two positive finite raw x,y periods")
            spectral = coherence["families"]["multiscale_spectrum"].get("geometry", {})
            if (raster.get("periodic") is not True
                    or not isinstance(raster.get("periods"), (list, tuple)) or len(raster["periods"]) != 2
                    or (not native_prefit(config) and (spectral.get("periodic") not in (True, [True, True])
                                                       or spectral.get("periods") != raster["periods"]))
                    or not raster.get("antialias_downsample") or raster.get("native_masked")):
                raise ValueError("periodic SSS requires matching normalized prefit periods and periodic Shape block averages")
    if scalable.get("scale_objective") == "increment":
        displacements = scalable.get("increment_displacements")
        if not isinstance(displacements, list) or not displacements or any(
            not isinstance(row, list) or len(row) != spatial_dimensions
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in row)
            or not any(row) for row in displacements
        ) or len(set(map(tuple, displacements))) != len(displacements):
            raise ValueError("increment_displacements requires unique nonzero raw coordinate vectors")
        if (not scalable.get("enabled") or scalable.get("adaptive", {}).get("enabled")
                or any(k in scalable for k in ("common_prefit", "scale_joint_kappa", "allocation"))
                or (not periodic and not structured and measure != "native_rectilinear_area")
                or not config.get("evaluation", {}).get("external_assessment")
                or not config.get("dataset", {}).get("grid_mapping_verified")
                or config["dataset"].get("augmentation")
                or coherence["families"]["multiscale_spectrum"].get("units") != "model_units"):
            raise ValueError("increment Scale requires uniform native rectilinear model units and external assessment")
    elif "increment_displacements" in scalable:
        raise ValueError("increment_displacements requires increment Scale")
    scale_additive_mode = scalable.get("scale_additive_mode", "sampled")
    if scale_additive_mode not in ("sampled", "exhaustive"):
        raise ValueError("scale_additive_mode must be sampled or exhaustive")
    if scale_additive_mode == "exhaustive" and (
        not scalable.get("enabled", False) or scalable.get("scale_objective", "composite") != "composite"
    ):
        raise ValueError("exhaustive Scale requires enabled scalable coherence with the composite objective")
    if scalable.get("scale_objective") == "joint_anchor" and "scale_joint_kappa" not in scalable:
        raise ValueError("joint_anchor requires an explicitly fitted scale_joint_kappa")
    if "scale_joint_kappa" in scalable:
        _method_parameter(scalable["scale_joint_kappa"], "scale_joint_kappa", allow_zero=False)
    allocation = scalable.get("allocation")
    if allocation is not None and (
            not isinstance(allocation, Mapping) or set(allocation) != {"mode", "uniform_epochs"}
            or allocation["mode"] not in {"uniform", "qualified_fixed"}
            or isinstance(allocation["uniform_epochs"], bool) or not isinstance(allocation["uniform_epochs"], int) or allocation["uniform_epochs"] < 0):
        raise ValueError("allocation requires uniform/qualified_fixed mode and nonnegative uniform_epochs")
    groups = scalable.get("condition_query_groups", 1)
    if type(groups) is not int or groups not in (1, 8):
        raise ValueError("condition_query_groups must be 1 or 8")
    adaptive = scalable.get("adaptive", {})
    if not isinstance(adaptive, Mapping):
        raise TypeError("scalable adaptive settings must be a mapping")
    allocation_mode = (allocation or {}).get("mode")
    fits_uniform_bank = (
        scalable.get("enabled", False)
        and adaptive.get("enabled", False)
        and allocation_mode == "uniform"
    )
    if groups == 8 and scalable.get("scale_objective") != "increment" and (
        not (adaptive.get("bank_artifact") or fits_uniform_bank)
        or allocation_mode not in ("uniform", "qualified_fixed")
    ):
        raise ValueError("eight condition-query groups require an adaptive bank and uniform or qualified_fixed allocation")
    prefit = scalable.get("common_prefit")
    if prefit is not None:
        if not isinstance(prefit, Mapping) or set(prefit) != {"path", "sha256"} or not isinstance(prefit["path"], str) or not Path(prefit["path"]).is_absolute() or not isinstance(prefit["sha256"], str) or len(prefit["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in prefit["sha256"]):
            raise ValueError("common_prefit requires absolute path and lowercase SHA-256")
        if int(coherence["compute_budget"]["batch_size"]) != int(config["optimization"]["batch_size"]):
            raise ValueError("common prefit runs require coherence and optimization batch sizes to match")
    position = scalable.get("position_artifact")
    if position is not None and (
            not isinstance(position, Mapping) or set(position) != {"path", "sha256"}
            or not isinstance(position["path"], str) or not Path(position["path"]).is_absolute()
            or not isinstance(position["sha256"], str) or len(position["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in position["sha256"])):
        raise ValueError("position_artifact requires absolute path and lowercase SHA-256")
    if "shape_mixture" in scalable:
        mixture = scalable["shape_mixture"]
        expected = {"version", "ph_coefficient", "location_coefficient", "ramp_epochs"}
        if not isinstance(mixture, Mapping) or set(mixture) != expected:
            raise ValueError("shape_mixture requires version, ph_coefficient, location_coefficient and ramp_epochs")
        if mixture["version"] != "ph_location_epoch_smoothstep_v1":
            raise ValueError("unsupported shape_mixture version")
        _method_parameter(mixture["ph_coefficient"], "shape_mixture.ph_coefficient", allow_zero=True)
        location_coefficient = _method_parameter(
            mixture["location_coefficient"], "shape_mixture.location_coefficient", allow_zero=True
        )
        _method_parameter(mixture["ramp_epochs"], "shape_mixture.ramp_epochs")
        if not scalable.get("enabled", False):
            raise ValueError("shape_mixture requires enabled scalable coherence")
        if location_coefficient > 0 and position is None:
            raise ValueError("positive shape_mixture location_coefficient requires position_artifact")
    common = scalable.get("common_core")
    if common is not None:
        if not isinstance(common, Mapping) or set(common) != {"path", "sha256", "source_panel_path", "source_panel_sha256"}:
            raise ValueError("common_core requires artifact and SOURCE panel paths and SHA-256 hashes")
        for key in ("path", "source_panel_path"):
            if not isinstance(common[key], str) or not Path(common[key]).is_absolute():
                raise ValueError("common_core paths must be absolute")
        for key in ("sha256", "source_panel_sha256"):
            digest = common[key]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("common_core hashes must be lowercase SHA-256")
    _reject_unknown(adaptive, {"enabled", "panel_batch_size", "sketch_size", "floor", "redundancy_limit", "units", "bank_artifact"}, "coherence.scalable_anchored_coherence.adaptive")
    if not isinstance(adaptive.get("enabled", False), bool):
        raise TypeError("adaptive.enabled must be boolean")
    for key, default in (("panel_batch_size", 8), ("sketch_size", 128)):
        value = adaptive.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"adaptive.{key} must be a positive integer")
    floor = float(adaptive.get("floor", 0.01))
    redundancy = float(adaptive.get("redundancy_limit", 0.95))
    if not math.isfinite(floor) or floor <= 0 or not math.isfinite(redundancy) or not 0 <= redundancy <= 1:
        raise ValueError("adaptive floor and redundancy_limit are invalid")
    if not isinstance(adaptive.get("units", "model"), str) or not adaptive.get("units", "model"):
        raise ValueError("adaptive.units must be a nonempty string")
    if adaptive.get("enabled", False) and not scalable.get("enabled", False):
        raise ValueError("adaptive bank requires scalable coherence")
    frozen_bank = adaptive.get("bank_artifact")
    if frozen_bank is not None:
        if not adaptive.get("enabled", False) or common is None or not isinstance(frozen_bank, Mapping) or set(frozen_bank) != {"path", "sha256"}:
            raise ValueError("frozen adaptive bank requires enabled adaptive, common_core, path and sha256")
        path, digest = frozen_bank["path"], frozen_bank["sha256"]
        if not isinstance(path, str) or not Path(path).is_absolute() or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("adaptive bank artifact requires an absolute path and lowercase SHA-256")
    for key, default in (("max_samples", 32), ("candidate_count", 32), ("shape_batches", 8)):
        value = scalable.get(key, default)
        if key == "max_samples" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"coherence.scalable_anchored_coherence.{key} must be a positive integer"
            )
    floor = scalable.get("field_floor", 1e-6)
    if (
        isinstance(floor, bool)
        or not isinstance(floor, (int, float))
        or not math.isfinite(floor)
        or floor <= 0
    ):
        raise ValueError(
            "coherence.scalable_anchored_coherence.field_floor must be positive and finite"
        )
    if scalable.get("enabled", False) and (
        config.get("evaluation", {}).get("group_size") is not None
        or config.get("evaluation", {}).get("native_topology", False)
    ):
        raise ValueError("scalable coherence requires ungrouped evaluation without native_topology")
    metric = (
        config["optimization"]
        .get("multitask", {})
        .get("fidelity_budget", {})
        .get("metric", "endpoint_mse_model_units")
    )
    if metric in {"physical_member_mse_model_units", "physical_mean_risk_model_units"} and not scalable.get("enabled", False):
        raise ValueError("physical member fidelity metric requires scalable coherence")
    if (
        scalable.get("enabled", False)
        and config["optimization"].get("multitask", {}).get("external_policy") is not None
        and metric not in {"physical_member_mse_model_units", "physical_mean_risk_model_units"}
    ):
        raise ValueError(
            "scalable external fidelity policy requires physical_member_mse_model_units"
        )
    family_balance = coherence.get("family_balance", {})
    if not isinstance(family_balance, Mapping):
        raise TypeError("coherence.family_balance must be a mapping")
    _reject_unknown(
        family_balance,
        {
            "mode",
            "calibration_batches",
            "reference",
            "epsilon",
            "scale_min",
            "scale_max",
            "max_batch_ratio",
            "gradient_diagnostics_every_epochs",
            "seed",
        },
        "coherence.family_balance",
    )
    if family_balance.get("mode", "none") not in {"none", "initial_grad_norm"}:
        raise ValueError("coherence.family_balance.mode is invalid")
    if family_balance.get("mode", "none") != "none" and any(
        objectives.get(name, {}).get("enabled", False) for name in ("endpoint", "source_anchor")
    ):
        raise ValueError(
            "endpoint/source retention requires family_balance.mode=none; native-only calibration is not the retained objective"
        )
    if int(family_balance.get("calibration_batches", 2)) < 1:
        raise ValueError("coherence.family_balance.calibration_batches must be positive")
    if family_balance.get("reference", "median") != "median":
        raise ValueError("coherence.family_balance.reference currently supports only median")
    epsilon = float(family_balance.get("epsilon", 1.0e-12))
    scale_min = float(family_balance.get("scale_min", 1.0e-2))
    scale_max = float(family_balance.get("scale_max", 1.0e2))
    if epsilon <= 0 or scale_min <= 0 or scale_max < scale_min:
        raise ValueError("coherence.family_balance calibration bounds are invalid")
    if float(family_balance.get("max_batch_ratio", 1.0e2)) < 1:
        raise ValueError("coherence.family_balance.max_batch_ratio must be >=1")
    if int(family_balance.get("gradient_diagnostics_every_epochs", 0)) < 0:
        raise ValueError("gradient diagnostics interval must be non-negative")
    schedule = coherence.get("schedule", {})
    _reject_unknown(
        schedule,
        {"start_epoch", "every_n_steps", "weight_warmup_epochs", "interval_rescale"},
        "coherence.schedule",
    )
    if int(schedule.get("start_epoch", 1)) < 1 or int(schedule.get("every_n_steps", 1)) < 1:
        raise ValueError("coherence schedule start_epoch/every_n_steps must be positive")
    compute = coherence.get("compute_budget", {})
    _reject_unknown(
        compute,
        {"batch_size", "point_count", "query_policy", "query_seed"},
        "coherence.compute_budget",
    )
    if int(compute.get("batch_size", 1)) < 1 or int(compute.get("point_count", 2)) < 2:
        raise ValueError("coherence compute budget requires batch_size>=1 and point_count>=2")
    budget = config["optimization"].get("multitask", {}).get("fidelity_budget", {})
    explicit_support = "prefit" in coherence or "selected_point_count" in budget
    if explicit_support:
        prefit = coherence.get("prefit", {})
        if not isinstance(prefit, Mapping):
            raise TypeError("coherence.prefit must be a mapping")
        _reject_unknown(prefit, {"point_count"}, "coherence.prefit")
        for label, value in (
            ("coherence.prefit.point_count", prefit.get("point_count")),
            ("fidelity_budget.selected_point_count", budget.get("selected_point_count")),
        ):
            if value != "native" and (type(value) is not int or value < 2):
                raise ValueError(f"{label} must be an explicit integer >= 2 or 'native'")
            if value == "native" and not config["dataset"].get("grid_shape"):
                raise ValueError("native support requires dataset.grid_shape")
        if native_prefit(config) and (coherence.get("frozen_family_artifacts") or scalable.get("common_core")):
            raise ValueError("native prefit requires fresh family artifacts or a matching source_calibration.prefit_artifact")
        if "point_count" in compute:
            raise ValueError("explicit support replaces coherence.compute_budget.point_count")
        if (scalable.get("scale_objective") != "increment"
                or "spatial_fraction" not in scalable):
            raise ValueError("explicit support requires Increment SSS with spatial_fraction")
    elif scalable.get("scale_objective") == "increment" and "point_count" not in compute:
        raise ValueError("Increment SSS requires explicit prefit and fidelity point counts")
    if scalable.get("scale_objective") == "increment":
        grid = config["dataset"].get("grid_shape")
        if grid:
            validate_native_capacity(config, math.prod(grid))
    query_policy = compute.get("query_policy", "random_per_sample")
    if query_policy not in {"random_per_sample", "fixed_shared"}:
        raise ValueError("coherence.compute_budget.query_policy is invalid")

    families = coherence.get("families", {})
    supported_families = {
        "global_distribution",
        "cross_spectrum",
        "multiscale_spectrum",
        "topology",
    }
    if not isinstance(families, Mapping) or not families:
        raise ValueError("post-training coherence must configure at least one family")
    unknown_families = sorted(set(families) - supported_families)
    if unknown_families:
        raise ValueError(f"unsupported coherence families: {unknown_families}")
    enabled_families = [
        name for name, settings in families.items() if bool(settings.get("enabled", True))
    ]
    if not enabled_families:
        raise ValueError("post-training coherence must enable at least one family")
    if any(
        name in {"cross_spectrum", "multiscale_spectrum", "topology"} for name in enabled_families
    ) and (query_policy != "fixed_shared"):
        raise ValueError("cross_spectrum/topology coherence requires query_policy=fixed_shared")

    frozen = coherence.get("frozen_family_artifacts", {})
    if not isinstance(frozen, Mapping):
        raise TypeError("coherence.frozen_family_artifacts must be a mapping")
    for name, artifact in frozen.items():
        if name not in enabled_families or not isinstance(artifact, Mapping):
            raise ValueError("frozen artifacts require an enabled family and mapping")
        _reject_unknown(artifact, {"path", "sha256"}, f"coherence.frozen_family_artifacts.{name}")
        digest = artifact.get("sha256")
        if (
            not isinstance(artifact.get("path"), str)
            or not artifact["path"].strip()
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("frozen family requires a path and lowercase SHA256")

    common_family_keys = {
        "enabled",
        "weight",
        "target_use",
        "units",
        "fields",
        "reference_bank",
        "components",
    }
    reference_keys = {"enabled", "path", "max_samples", "points_per_sample", "seed"}
    for family_name, family in families.items():
        if not isinstance(family, Mapping):
            raise TypeError(f"coherence.families.{family_name} must be a mapping")
        if family_name == "multiscale_spectrum":
            field_names = config.get("dataset", {}).get("field_names") or family.get("fields")
            if not field_names:
                raise ValueError("multiscale_spectrum requires explicit field names")
            if "relation_extension" in family:
                from ..coherence.families.multiscale_relation import parse_relation_extension_config

                parse_relation_extension_config(family, tuple(field_names))
            else:
                from ..coherence.families.multiscale_spectrum.config import parse_multiscale_config

                parse_multiscale_config(family, tuple(field_names))
            evaluation_points = config.get("evaluation", {}).get("query_points")
            if (
                family.get("enabled", True)
                and evaluation_points is not None
                and int(evaluation_points) != prefit_point_count(config)
            ):
                raise ValueError("multiscale_spectrum evaluation requires its fixed query geometry")
            continue
        extra_keys = {
            "global_distribution": {"definition", "base_definition", "conditional_draws"},
            "cross_spectrum": {"pairs", "graph", "eps"},
            "topology": {
                "geometry",
                "filtration",
                "strategy",
                "anchor",
                "evaluation",
                "persistence",
            },
        }[family_name]
        _reject_unknown(
            family,
            common_family_keys | extra_keys,
            f"coherence.families.{family_name}",
        )
        family_weight = float(family.get("weight", 1.0))
        family_enabled = bool(family.get("enabled", True))
        if family_weight < 0 or (family_enabled and family_weight <= 0):
            raise ValueError(f"enabled coherence family {family_name} weight must be positive")
        target_use = family.get("target_use", "training_reference")
        if target_use not in {"training_reference", "paired_supervised"}:
            raise ValueError(f"{family_name}.target_use is invalid")
        if family.get("units", "model_units") not in {"model_units", "physical_units"}:
            raise ValueError(f"{family_name}.units is invalid")
        reference = family.get("reference_bank", {})
        _reject_unknown(reference, reference_keys, f"{family_name}.reference_bank")
        if target_use == "training_reference" and bool(family.get("enabled", True)):
            if not bool(reference.get("enabled", True)):
                raise ValueError("training_reference coherence requires an enabled reference bank")
            if (
                int(reference.get("max_samples", 0)) < 1
                or int(reference.get("points_per_sample", 0)) < 2
            ):
                raise ValueError("reference bank requires max_samples>=1 and points_per_sample>=2")
            if int(reference["points_per_sample"]) != prefit_point_count(config):
                raise ValueError("reference-bank and coherence compute point counts must match")

        components = family.get("components", {})
        topology_strategy = family.get("strategy", "betti_curves")
        if family_name == "topology":
            if topology_strategy not in {
                "betti_curves",
                "spatial_self_mutual",
                "cubical_persistence",
            }:
                raise ValueError("topology.strategy is invalid")
            if topology_strategy == "betti_curves" and (
                "anchor" in family or "evaluation" in family
            ):
                raise ValueError("topology anchor/evaluation requires strategy=spatial_self_mutual")
        if not isinstance(components, Mapping) or not components:
            raise ValueError(f"{family_name}.components cannot be empty")
        if family_name == "global_distribution":
            definition = family.get("definition", "global_distribution_v1")
            if definition not in {
                "global_distribution_v1",
                "marginal_mixed_mean_v2",
                "marginal_mixed_weighted_v3",
                "conditional_quantile_fair_v1",
            }:
                raise ValueError("unknown global_distribution.definition")
            if definition == "conditional_quantile_fair_v1":
                draws = family.get("conditional_draws")
                if family.get("base_definition") != "marginal_mixed_weighted_v3":
                    raise ValueError("conditional State requires weighted base_definition")
                if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
                    raise ValueError("conditional State requires at least two draws")
            if (
                definition in {"marginal_mixed_weighted_v3", "conditional_quantile_fair_v1"}
                and family.get("target_use") != "paired_supervised"
            ):
                raise ValueError("weighted State requires paired_supervised endpoints")
            if definition in {
                "marginal_mixed_mean_v2",
                "marginal_mixed_weighted_v3",
                "conditional_quantile_fair_v1",
            }:
                cross = components.get("cross", {})
                if (
                    not components.get("self", {}).get("enabled", True)
                    or components.get("mutual", {}).get("enabled", True)
                    or float(cross.get("top_fraction", 0.1)) != 1.0
                    or cross.get("include_axes", True)
                    or not cross.get("qmc", True)
                ):
                    raise ValueError("mixed State requires marginal and full QMC mixed bank")
        component_keys = {
            "global_distribution": {
                "self": {"enabled", "weight", "channel_weights"},
                "mutual": {"enabled", "weight", "pairs", "directions", "seed"},
                "cross": {
                    "enabled",
                    "weight",
                    "directions",
                    "top_fraction",
                    "seed",
                    "include_axes",
                    "qmc",
                },
            },
            "cross_spectrum": {
                "self_spectrum": {"enabled", "weight"},
                "same_frequency": {"enabled", "weight"},
                "cross_frequency": {"enabled", "weight"},
                "band_energy": {"enabled", "weight"},
            },
            "topology": {
                "self": {"enabled", "weight"},
                "mutual": {
                    "enabled",
                    "weight",
                    "pairs",
                    "lines",
                    "theta_min_degrees",
                    "axis_tolerance",
                },
            },
        }[family_name]
        if family_name == "topology" and topology_strategy == "spatial_self_mutual":
            from ..coherence.families.topology.spatial_objective import (
                SPATIAL_COMPONENT_KEYS,
                validate_spatial_config,
            )

            component_keys = SPATIAL_COMPONENT_KEYS
            validate_spatial_config(family, tuple(config["dataset"]["field_names"]))
        if family_name == "topology" and topology_strategy == "cubical_persistence":
            from ..coherence.families.topology.persistence_objective import (
                PERSISTENCE_COMPONENT_KEYS,
                validate_persistence_config,
            )

            component_keys = PERSISTENCE_COMPONENT_KEYS
            if family.get("persistence", {}).get("definition") == "scalable_pooled_v1":
                from ..coherence.families.topology.family import _PooledGeometryObjective

                _PooledGeometryObjective(family, tuple(config["dataset"]["field_names"]))
            else:
                validate_persistence_config(family, tuple(config["dataset"]["field_names"]))
            if family.get("persistence", {}).get("definition") in {
                "finite_primary_v1",
                "conditional_fixed_transform_fair_v1",
            } and (
                config["optimization"].get("execution_strategy") is not None
                or config["optimization"].get("lpc_ordered") is not None
            ):
                raise ValueError(
                    "finite and conditional-fair Shape require full direct filtration execution"
                )
        _reject_unknown(components, set(component_keys), f"{family_name}.components")
        for component_name, settings in components.items():
            _reject_unknown(
                settings,
                component_keys[component_name],
                f"{family_name}.components.{component_name}",
            )
            component_weight = float(settings.get("weight", 1.0))
            component_enabled = _coherence_component_enabled(family_name, component_name, settings)
            if component_weight < 0 or (component_enabled and component_weight <= 0):
                raise ValueError("enabled coherence component weights must be positive")
        if family_enabled and not any(
            _coherence_component_enabled(family_name, component_name, settings)
            and float(settings.get("weight", 1.0)) > 0
            for component_name, settings in components.items()
        ):
            raise ValueError(
                f"enabled coherence family {family_name} requires a positive enabled component"
            )

        if family_name == "cross_spectrum":
            graph = family.get("graph", {})
            _reject_unknown(
                graph,
                {"k_neighbors", "sigma", "num_modes", "exclude_zero", "bands"},
                "cross_spectrum.graph",
            )
            if int(graph.get("k_neighbors", 16)) < 1 or int(graph.get("num_modes", 64)) < 1:
                raise ValueError("cross_spectrum graph sizes must be positive")
            cross_frequency = components.get("cross_frequency", {})
            cross_active = (
                family_enabled
                and family_weight > 0
                and bool(cross_frequency.get("enabled", True))
                and float(cross_frequency.get("weight", 1.0)) > 0
            )
            if cross_active and int(compute["batch_size"]) < 3:
                raise ValueError("cross-frequency coherence requires compute batch_size>=3")
            same_frequency = components.get("same_frequency", {})
            same_active = (
                family_enabled
                and family_weight > 0
                and bool(same_frequency.get("enabled", True))
                and float(same_frequency.get("weight", 1.0)) > 0
            )
            if same_active and int(compute["batch_size"]) < 2:
                raise ValueError("same-frequency coherence requires compute batch_size>=2")
            evaluation_minimum = 3 if cross_active else 2 if same_active else 1
            if int(config.get("evaluation", {}).get("max_samples", 1)) < evaluation_minimum:
                raise ValueError(
                    f"evaluation.max_samples must be >= {evaluation_minimum} for active spectral components"
                )
        elif family_name == "topology":
            geometry = family.get("geometry", {})
            _reject_unknown(
                geometry,
                {
                    "grid_shape",
                    "axes",
                    "neighbors",
                    "power",
                    "periodic",
                    "periods",
                    "allow_projected_collisions",
                    "antialias_downsample",
                    *({"native_masked"} if structured else set()),
                    "raster_mapping",
                },
                "topology.geometry",
            )
            raster_mapping = geometry.get("raster_mapping", "legacy_v1")
            if raster_mapping not in {"legacy_v1", "physical_cell_overlap_v1"}:
                raise ValueError("unknown topology geometry.raster_mapping")
            if raster_mapping == "physical_cell_overlap_v1" and (
                geometry.get("periodic", False) or geometry.get("antialias_downsample", False)
            ):
                raise ValueError(
                    "physical_cell_overlap_v1 requires a complete nonperiodic grid and excludes legacy antialias"
                )
            if not isinstance(geometry.get("antialias_downsample", False), bool):
                raise ValueError("topology geometry.antialias_downsample must be boolean")
            if geometry.get("antialias_downsample", False) and topology_strategy == "betti_curves":
                raise ValueError("topology antialias_downsample requires v2 or v3")
            filtration = family.get("filtration", {})
            filtration_keys = {
                "quantiles",
                "dimensions",
                "directions",
                "sharpness",
                "smoothing_sigma",
            }
            if topology_strategy == "spatial_self_mutual":
                filtration_keys |= {"level_mode", "physical_levels"}
            _reject_unknown(
                filtration,
                filtration_keys,
                "topology.filtration",
            )

    if int(config["optimization"].get("batch_size", 1)) < int(compute["batch_size"]):
        raise ValueError("optimization.batch_size must be >= coherence.compute_budget.batch_size")

    rollout = config["rollout"]
    _reject_unknown(rollout, {"steps", "solver"}, "rollout")
    if int(rollout.get("steps", 0)) < 1 or rollout.get("solver") not in {"euler", "heun"}:
        raise ValueError("rollout requires steps>=1 and solver=euler or heun")
    observation = config["observation_consistency"]
    _reject_unknown(
        observation,
        {"mode", "strength", "sigma", "schedule_power", "final_clamp", "chunk_size"},
        "observation_consistency",
    )
    if observation.get("mode") not in {"none", "hard", "endpoint", "endpoint_smooth", "native"}:
        raise ValueError("invalid observation_consistency.mode")
    if config["observations"].get("protocol") == "structured_block_mean" and (
        observation.get("mode") != "none" or observation.get("final_clamp", False)
    ):
        raise ValueError("block means cannot be used as pointwise observation clamps")
    if config["model"].get("physical_field_transform") and rollout["solver"] != config["model"].get(
        "ode_solver", "euler"
    ):
        raise ValueError("physical CQ rollout.solver must match model.ode_solver")
    trainable = config["trainable"]
    _reject_unknown(trainable, {"scope", "modules"}, "trainable")
    if trainable.get("scope", "full_model") not in {"full_model", "named_modules"}:
        raise ValueError("trainable.scope must be full_model or named_modules")
    if trainable.get("scope") == "named_modules" and not trainable.get("modules"):
        raise ValueError("named_modules scope requires trainable.modules")
    optimization = config["optimization"]
    _reject_unknown(
        optimization,
        {
            "epochs",
            "batch_size",
            "train_fraction",
            "lr",
            "weight_decay",
            "grad_clip",
            "multitask",
            "direct_supervision",
            "adam_betas",
            "fast_lagrangian",
            "execution_strategy",
            "lpc_ordered",
            "gradient_balance",
            "config_missing_behavior",
            "config_data_grad_scale",
            "config_coherence_grad_scale",
            "model_mode",
            "rollout_execution",
            "lr_warmup",
            "component_constraints",
            "training_subset",
            "sampling",
            "steps_per_epoch",
        },
        "optimization",
    )
    direct = optimization.get("direct_supervision")
    if direct is not None:
        if not isinstance(direct, Mapping):
            raise TypeError("optimization.direct_supervision must be a mapping")
        _reject_unknown(direct, {"mode", "units", "source_member_mse", "field_tolerance", "dot_tolerance"}, "optimization.direct_supervision")
        if direct.get("mode") not in {"native", "safeguarded"}:
            raise ValueError("direct_supervision.mode must be native or safeguarded")
        if any(optimization.get(k) is not None for k in ("multitask", "fast_lagrangian", "execution_strategy", "lpc_ordered")):
            raise ValueError("direct_supervision cannot be combined with another optimization policy")
        if optimization.get("gradient_balance", "weighted_sum") != "weighted_sum":
            raise ValueError("direct_supervision requires the weighted_sum route")
        if optimization.get("model_mode", "eval") != "eval":
            raise ValueError("direct_supervision requires matching deterministic eval-mode endpoints")
        units = direct.get("units")
        if not isinstance(units, Mapping) or set(units) != {"native", "state", "scale", "shape"}:
            raise ValueError("direct_supervision.units requires native, state, scale and shape")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in units.values()):
            raise ValueError("direct_supervision units must be positive and finite")
        if direct["mode"] == "safeguarded":
            from ..coherence.compose import three_family_order
            three_family_order(name for name, settings in config["coherence"]["families"].items() if settings.get("enabled", True))
            for key, positive in (("source_member_mse", True), ("field_tolerance", False)):
                values = direct.get(key)
                if not isinstance(values, list) or not values or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or (v <= 0 if positive else v < 0) for v in values):
                    raise ValueError(f"direct_supervision.{key} has invalid field values")
            if len(direct["source_member_mse"]) != len(direct["field_tolerance"]):
                raise ValueError("direct_supervision field arrays differ in length")
            if not config["coherence"].get("scalable_anchored_coherence", {}).get("enabled", False):
                raise ValueError("safeguarded direct supervision requires scalable physical coherence")
        elif config["coherence"].get("scalable_anchored_coherence", {}).get("enabled", False):
            raise ValueError("native direct supervision must disable scalable coherence")
        dot_tolerance = direct.get("dot_tolerance", 0.0)
        if not isinstance(dot_tolerance, (int, float)) or isinstance(dot_tolerance, bool) or not math.isfinite(dot_tolerance) or dot_tolerance < 0:
            raise ValueError("direct_supervision.dot_tolerance must be nonnegative and finite")
        if any(config.get("objectives", {}).get(k, {}).get("enabled", False) for k in ("endpoint", "source_anchor")):
            raise ValueError("direct supervision does not combine extra endpoint objectives")
    if "adam_betas" in optimization:
        betas = optimization["adam_betas"]
        if not isinstance(betas, (list, tuple)) or len(betas) != 2 or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0 <= v < 1 for v in betas):
            raise ValueError("optimization.adam_betas must contain two values in [0,1)")
    _validate_optimization_values(optimization)
    _validate_lr_warmup(optimization)
    _validate_multitask(optimization)
    controller = optimization.get("multitask", {}).get("external_policy", {}).get("lagrangian", {})
    if (controller.get("control_reference") == "paired_source"
            and not coherence.get("scalable_anchored_coherence", {}).get("enabled")):
        raise ValueError("paired_source feedback requires scalable physical fidelity")
    from ..training.fast_lagrangian import validate_fast_lagrangian

    validate_fast_lagrangian(config)
    from ..training.execution_strategy.runtime import validate_execution_strategy

    validate_execution_strategy(config)
    from ..training.lpc_ordered import validate_lpc_ordered

    validate_lpc_ordered(config)
    if "steps_per_epoch" in optimization or optimization.get("sampling") == "random_epoch_subset":
        from ..training.update_budget import post_training_steps_per_epoch

        post_training_steps_per_epoch(config)
    if optimization.get("sampling", "independent_batches") not in {
        "independent_batches",
        "full_pass",
        "random_epoch_subset",
    }:
        raise ValueError("optimization.sampling must be independent_batches, full_pass or random_epoch_subset")
    if (
        optimization.get("sampling") == "full_pass"
        and float(optimization.get("train_fraction", 1.0)) != 1.0
    ):
        raise ValueError(
            "full_pass requires train_fraction=1; training_subset controls the dataset size"
        )
    if "training_subset" in optimization:
        subset = optimization["training_subset"]
        if not isinstance(subset, Mapping):
            raise TypeError("optimization.training_subset must be a mapping")
        _reject_unknown(
            subset,
            {
                "fraction",
                "seed",
                "min_frames_per_trajectory",
                "strata_keys",
                "trajectory_key",
                "time_key",
                "frame_key",
                "split_key",
            },
            "optimization.training_subset",
        )
        strata_keys = subset.get("strata_keys", [])
        if not isinstance(strata_keys, list) or any(
            not isinstance(key, str) or not key for key in strata_keys
        ):
            raise ValueError("training_subset.strata_keys must be a list of metadata column names")
        if len(strata_keys) != len(set(strata_keys)):
            raise ValueError("training_subset.strata_keys must be unique")
        for key in ("trajectory_key", "time_key", "frame_key", "split_key"):
            if key in subset and (not isinstance(subset[key], str) or not subset[key]):
                raise ValueError(f"training_subset.{key} must be a metadata column name")
        if not 0 < float(subset.get("fraction", 0.3)) <= 1:
            raise ValueError("training_subset.fraction must lie in (0,1]")
        minimum = subset.get("min_frames_per_trajectory", 4)
        if isinstance(minimum, bool) or int(minimum) != minimum or minimum < 1:
            raise ValueError("training_subset.min_frames_per_trajectory must be a positive integer")
        seed = subset.get("seed", 42)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("training_subset.seed must be a nonnegative integer")
        if optimization.get("sampling") != "full_pass":
            raise ValueError("training_subset requires full_pass sampling")
    if optimization.get("model_mode", "eval") not in {"eval", "train"}:
        raise ValueError("optimization.model_mode must be eval or train")
    execution = optimization.get("rollout_execution", {})
    if not isinstance(execution, Mapping):
        raise TypeError("optimization.rollout_execution must be a mapping")
    if execution.get("acceleration", "auto") not in ("auto", "reference", "accelerated"):
        raise ValueError("invalid rollout_execution.acceleration")
    _reject_unknown(execution, {"acceleration", "context_cache", "checkpointing", "native_endpoint_reuse", "condition_chunk_size"}, "optimization.rollout_execution")
    if execution:
        model = config["model"]
        # The CLI resolves name-only source templates before validating again.
        if execution.get("context_cache", "none") != "none" and model.get("name") != "gl_rbf_cq":
            raise ValueError("rollout context caching requires a CQ model")
        if "condition_chunk_size" in execution:
            chunk = execution["condition_chunk_size"]
            if (type(chunk) is not int or chunk < 1 or model.get("name") != "gl_rbf_cq"
                    or model.get("prior", "rff") != "rff" or model.get("physical_field_transform")
                    or optimization.get("model_mode", "eval") != "eval"
                    or observation.get("mode") not in {"hard", "endpoint", "endpoint_smooth"}
                    or not observation.get("final_clamp", True)):
                raise ValueError("condition_chunk_size requires positive size, eval GL-RBF/CQ, RFF and final clamp")
        if "checkpointing" in execution and model.get("name") not in {"gl_rbf_cq", "diffusion_pde", "latent_fm"}:
            raise ValueError("rollout checkpointing requires a qualified generative source")
        if execution.get("context_cache", "none") not in {
            "none",
            "condition",
            "geometry",
            "static_features",
        }:
            raise ValueError("invalid rollout_execution.context_cache")
        if (
            execution.get("context_cache", "none") != "none"
            and optimization.get("model_mode", "eval") != "eval"
        ):
            raise ValueError("shared rollout context requires model_mode=eval")
        if "checkpointing" in execution and not isinstance(execution["checkpointing"], bool):
            raise ValueError("rollout_execution.checkpointing must be boolean")
        if "native_endpoint_reuse" in execution and not isinstance(execution["native_endpoint_reuse"], bool):
            raise ValueError("rollout_execution.native_endpoint_reuse must be boolean")
        if execution.get("native_endpoint_reuse", False) and optimization.get("model_mode", "eval") != "eval":
            raise ValueError("native endpoint reuse requires model_mode=eval")
    if any(family.get("strategy") == "cubical_persistence" for family in families.values()):
        if optimization.get("model_mode", "eval") != "eval":
            raise ValueError(
                "cubical_persistence requires inference-mode gradients (model_mode=eval)"
            )
        if int(config.get("evaluation", {}).get("generation_steps", 0)) != int(rollout["steps"]):
            raise ValueError("cubical_persistence requires matching training/evaluation steps")
        if int(config.get("runtime", {}).get("num_workers", 0)) != 0 and config["dataset"].get(
            "augmentation"
        ):
            raise ValueError("resumable persistence augmentation requires num_workers=0")
    gradient_mode = optimization.get("gradient_balance", "weighted_sum")
    if gradient_mode not in {
        "weighted_sum",
        "config",
        "component_constrained",
        "topology_regularized",
    }:
        raise ValueError(
            "optimization.gradient_balance must be weighted_sum, config, "
            "component_constrained, or topology_regularized"
        )
    if "component_constraints" in optimization and gradient_mode not in {
        "component_constrained",
        "topology_regularized",
    }:
        raise ValueError(
            "component_constraints requires component_constrained or topology_regularized mode"
        )
    if gradient_mode in {"component_constrained", "topology_regularized"}:
        from ..training.topology_constraints import CONSTRAINT_DEFAULTS

        settings = optimization.get("component_constraints", {})
        _reject_unknown(settings, set(CONSTRAINT_DEFAULTS), "component_constraints")
        if settings.get("proposal_objective", "topology") not in {"topology", "endpoint"}:
            raise ValueError(
                "component_constraints.proposal_objective must be topology or endpoint"
            )
        if settings.get("correction_selection", "all_violations") not in {
            "all_violations",
            "largest_violation",
        }:
            raise ValueError(
                "component_constraints.correction_selection must be all_violations or largest_violation"
            )
        if settings.get("topology_reduction", "per_sample") not in {"per_sample", "batch_mean"}:
            raise ValueError(
                "component_constraints.topology_reduction must be per_sample or batch_mean"
            )
        if gradient_mode == "topology_regularized":
            if settings.get("topology_reduction") != "batch_mean":
                raise ValueError("topology_regularized requires batch_mean")
            for name in ["anchor_soft_fraction", "endpoint_soft_fraction"]:
                if not 0 < float(settings.get(name, CONSTRAINT_DEFAULTS[name])) < 1:
                    raise ValueError(f"{name} must lie in (0,1)")
            if float(settings.get("fidelity_penalty_weight", 1.0)) <= 0:
                raise ValueError("topology_regularized requires positive fidelity_penalty_weight")
        for key, default in CONSTRAINT_DEFAULTS.items():
            if key in {"proposal_objective", "correction_selection", "topology_reduction"}:
                continue
            value = settings.get(key, default)
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"invalid component_constraints.{key}")
            if (
                key in {"calibration_batches", "max_corrections", "max_active_gradients"}
                and int(value) != value
            ):
                raise ValueError(f"component_constraints.{key} must be integer")
            if (
                key
                in {
                    "calibration_batches",
                    "scale_floor",
                    "max_source_anchor_nmse",
                    "max_active_gradients",
                }
                and value <= 0
            ):
                raise ValueError(f"component_constraints.{key} must be positive")
        if int(settings.get("max_active_gradients", 12)) > 32:
            raise ValueError("component_constraints permits at most 32 correction gradients")
        if int(settings.get("max_corrections", 2)) > 4:
            raise ValueError("component_constraints permits at most four correction rounds")
        if (
            set(families) != {"topology"}
            or families["topology"].get("strategy") != "cubical_persistence"
            or families["topology"].get("target_use") != "paired_supervised"
        ):
            raise ValueError("component constraints require only paired cubical_persistence")
        if any(
            objectives.get(name, {}).get("enabled", name == "data_retention")
            for name in ("data_retention", "endpoint", "source_anchor")
        ):
            raise ValueError(
                "component constraints own fidelity terms; disable separate retention objectives"
            )
        if not math.isfinite(float(objectives["coherence"]["weight"])):
            raise ValueError("component constraints require finite objective weight")
        if not objectives["coherence"].get("enabled", True):
            raise ValueError("component constraints require the topology objective")
        if (
            int(schedule.get("every_n_steps", 1)) != 1
            or int(schedule.get("start_epoch", 1)) != 1
            or int(schedule.get("weight_warmup_epochs", 0)) != 0
        ):
            raise ValueError("component constraints must check every update from step one")
        topology = families["topology"]
        if (
            list(topology["geometry"]["grid_shape"])
            != list(config["dataset"].get("grid_shape", []))
            or not topology["geometry"].get("antialias_downsample", False)
            or float(topology["filtration"].get("smoothing_sigma", 0)) != 0
            or prefit_point_count(config) != math.prod(topology["geometry"]["grid_shape"])
        ):
            raise ValueError(
                "component constraints require complete unsmoothed native grids per update"
            )
        if config.get("posttrain_fidelity", {}).get("max_relative_field_mse_increase") is None:
            raise ValueError("component constraints require per-field source fidelity bounds")
        if family_balance.get("mode", "none") != "none":
            raise ValueError("component constraints use their own fixed component calibration")
        if config.get("checkpointing", {}).get("selection_metric") != "topology_with_fidelity":
            raise ValueError("component constraints require topology_with_fidelity selection")
    if optimization.get("config_missing_behavior", "error") not in {"error", "weighted_sum"}:
        raise ValueError("optimization.config_missing_behavior must be error or weighted_sum")
    _reject_unknown(
        config["runtime"],
        {
            "seed",
            "device",
            "deterministic",
            "strict_algorithms",
            "prefit_frame_chunk_size",
            "num_workers",
            "progress",
            "plot_every_steps",
            "data_strategy",
            "vram_dataset_threshold_gb",
        },
        "runtime",
    )
    _reject_unknown(
        config.get("evaluation", {}),
        {
            "split",
            "max_samples",
            "query_points",
            "generation_steps",
            "seed",
            "preview",
            "sample_selection",
            "sample_indices",
            "sensor_counts",
            "sensor_seed",
            "members",
            "native_topology",
            "group_size",
            "batch_size",
            "external_assessment",
        },
        "evaluation",
    )
    _reject_unknown(config["output"], {"experiment_name"}, "output")
    fidelity = config.get("posttrain_fidelity", {})
    if not isinstance(fidelity, Mapping):
        raise TypeError("posttrain_fidelity must be a mapping")
    _reject_unknown(
        fidelity,
        {
            "max_relative_mse_increase",
            "max_relative_field_mse_increase",
            "max_relative_native_topology_increase",
            "behavior",
        },
        "posttrain_fidelity",
    )
    if (
        fidelity.get("max_relative_mse_increase") is not None
        and float(fidelity["max_relative_mse_increase"]) < 0
    ):
        raise ValueError("posttrain_fidelity.max_relative_mse_increase must be non-negative")
    if fidelity.get("max_relative_mse_increase") is not None and not math.isfinite(
        float(fidelity["max_relative_mse_increase"])
    ):
        raise ValueError("posttrain_fidelity.max_relative_mse_increase must be finite")
    if fidelity.get("behavior", "report") not in {"report", "warn", "error"}:
        raise ValueError("posttrain_fidelity.behavior must be report, warn, or error")
    field_budget = fidelity.get("max_relative_field_mse_increase")
    if field_budget is not None and (
        not math.isfinite(float(field_budget)) or float(field_budget) < 0
    ):
        raise ValueError("per-field fidelity budget must be finite and nonnegative")
    if config.get("checkpointing", {}).get("selection_metric") == "topology_with_fidelity":
        if (
            config.get("evaluation", {}).get("split", "validation") != "validation"
            or int(config.get("evaluation", {}).get("max_samples", 1)) < 2
        ):
            raise ValueError("topology selection requires a multi-sample validation panel")
        if fidelity.get("max_relative_mse_increase") is None or field_budget is None:
            raise ValueError("topology selection requires total and per-field fidelity budgets")
        if "topology" not in families or not families["topology"].get("enabled", True):
            raise ValueError("topology selection requires an enabled topology family")
    if config.get("evaluation", {}).get("sample_selection", "first") not in {"first", "uniform"}:
        raise ValueError("evaluation.sample_selection must be first or uniform")
    if config.get("evaluation", {}).get("native_topology", False):
        if (
            "topology" not in families
            or families["topology"].get("target_use") != "paired_supervised"
            or families["topology"].get("strategy")
            not in {"spatial_self_mutual", "cubical_persistence"}
            or len(config["dataset"].get("grid_shape", [])) != 2
        ):
            raise ValueError("native_topology requires paired topology and a 2D dataset grid")
        if int(config.get("evaluation", {}).get("query_points", 0)) != math.prod(
            config["dataset"]["grid_shape"]
        ):
            raise ValueError("native_topology requires all native grid query points")
    native_budget = fidelity.get("max_relative_native_topology_increase")
    if native_budget is not None:
        if not config.get("evaluation", {}).get("native_topology", False):
            raise ValueError("native topology guard requires evaluation.native_topology")
        if not math.isfinite(float(native_budget)) or float(native_budget) < 0:
            raise ValueError("native topology budget must be finite and nonnegative")
    _validate_external_policy_contract(config)


def _validate_physics_settings(settings: Mapping[str, Any]) -> None:
    _reject_unknown(
        settings,
        {"provider", "domain_length", "temporal_derivative_source", "weights"},
        "physics",
    )
    if settings.get("temporal_derivative_source", "paired_finite_difference") != (
        "paired_finite_difference"
    ):
        raise ValueError("physics temporal derivative must be paired_finite_difference")
    weights = settings.get("weights", {})
    if not isinstance(weights, Mapping) or any(float(value) < 0 for value in weights.values()):
        raise ValueError("physics.weights must be a non-negative mapping")


def _validate_external_policy_contract(config: Mapping[str, Any]) -> None:
    optimization = config["optimization"]
    multitask = optimization.get("multitask", {})
    if not isinstance(multitask, Mapping) or "external_policy" not in multitask:
        return

    if "coherence_aggregation" in multitask:
        families = config.get("coherence", {}).get("families", {})
        from ..coherence.compose import three_family_order

        three_family_order(
            name
            for name, family in families.items()
            if isinstance(family, Mapping) and family.get("enabled", True) is True
        )

    objectives = config["objectives"]
    for name in ("endpoint", "source_anchor"):
        if objectives.get(name, {}).get("enabled", False):
            raise ValueError(f"external_policy cannot combine with objectives.{name}")
    retention = objectives["data_retention"]
    if retention.get("enabled", True) is not False or float(retention.get("weight", 0.0)) != 0:
        raise ValueError(
            "external_policy requires objectives.data_retention disabled with weight 0"
        )
    coherence_objective = objectives["coherence"]
    coherence_weight = float(coherence_objective.get("weight", 0.0))
    if (
        coherence_objective.get("enabled", True) is not True
        or not math.isfinite(coherence_weight)
        or coherence_weight != 1.0
    ):
        raise ValueError("external_policy requires objectives.coherence enabled with weight 1")

    trainable = config["trainable"]
    aggregation = multitask.get("coherence_aggregation", {})
    if trainable.get("scope", "full_model") != "full_model" and not (
        config["coherence"].get("scalable_anchored_coherence", {}).get("enabled", False)
        and aggregation.get("family_vjp") == "factored"
    ):
        raise ValueError(
            "external_policy requires trainable.scope=full_model outside factored scalable coherence"
        )
    if "component_constraints" in optimization:
        raise ValueError("external_policy cannot combine with component_constraints")

    schedule = config["coherence"].get("schedule", {})
    if (
        int(schedule.get("start_epoch", 1)) != 1
        or int(schedule.get("every_n_steps", 1)) != 1
        or int(schedule.get("weight_warmup_epochs", 0)) != 0
        or schedule.get("interval_rescale", False) is not False
    ):
        raise ValueError(
            "external_policy requires coherence every step from epoch one, with no warmup or interval rescaling"
        )

    family_balance = config["coherence"].get("family_balance", {})
    diagnostics_interval = family_balance.get("gradient_diagnostics_every_epochs", 0)
    if (
        isinstance(diagnostics_interval, bool)
        or not isinstance(diagnostics_interval, (int, float))
        or not math.isfinite(float(diagnostics_interval))
        or float(diagnostics_interval) != 0
    ):
        raise ValueError(
            "external_policy requires coherence.family_balance.gradient_diagnostics_every_epochs=0"
        )

    selection_metric = config.get("checkpointing", {}).get(
        "selection_metric", "native_validation_loss"
    )
    if selection_metric not in {"reconstruction_mse", "topology_with_fidelity"}:
        raise ValueError(
            "external_policy requires checkpointing.selection_metric=reconstruction_mse "
            "or topology_with_fidelity"
        )


def _validate_direct_physics(config: Mapping[str, Any]) -> None:
    if config["model"].get("name") != "pinn":
        raise ValueError("first-release direct_physics requires model.name=pinn")
    _validate_physics_settings(config["physics"])
    _reject_unknown(
        config["optimization"],
        {"epochs", "batch_size", "lr", "weight_decay", "grad_clip", "backward_loss_scale"},
        "optimization",
    )
    _validate_optimization_values(config["optimization"])
    _reject_unknown(
        config["runtime"],
        {
            "seed",
            "device",
            "deterministic",
            "num_workers",
            "progress",
            "plot_every_steps",
            "data_strategy",
            "vram_dataset_threshold_gb",
        },
        "runtime",
    )
    _reject_unknown(config["output"], {"experiment_name"}, "output")


def validate_config(config: Mapping[str, Any]) -> None:
    stage = config.get("stage")
    if stage not in STAGE_SCHEMAS:
        raise ValueError(f"stage must be one of {sorted(STAGE_SCHEMAS)}, got {stage!r}")
    schema = STAGE_SCHEMAS[stage]
    missing = sorted(schema.required - config.keys())
    forbidden = sorted(schema.forbidden & config.keys())
    unknown = sorted(set(config) - COMMON_KEYS)
    if missing:
        raise ValueError(f"missing required {stage} keys: {missing}")
    if forbidden:
        raise ValueError(f"forbidden {stage} keys: {forbidden}")
    if unknown:
        raise ValueError(f"unknown top-level config keys: {unknown}")
    if schema.requires_one_of and not (schema.requires_one_of & config.keys()):
        raise ValueError(f"{stage} requires one of {sorted(schema.requires_one_of)}")

    residual = config.get("residual")
    if residual is not None:
        if stage != "post_training" or not isinstance(residual, Mapping):
            raise ValueError("residual requires a post-training configuration")
        _reject_unknown(residual, {"enabled", "coordinate_dim", "field_scales", "width", "max_fraction"}, "residual")
        if not isinstance(residual.get("enabled", False), bool):
            raise ValueError("residual.enabled must be boolean")
        if residual.get("enabled"):
            if any(isinstance(residual.get(k), bool) or not isinstance(residual.get(k), int) or residual[k] <= 0 for k in ("coordinate_dim", "width")):
                raise ValueError("residual dimensions must be positive integers")
            scales = residual.get("field_scales")
            if not isinstance(scales, (list, tuple)) or not scales or any(not math.isfinite(float(v)) or float(v) <= 0 for v in scales):
                raise ValueError("residual.field_scales must be positive finite")
            _method_parameter(residual.get("max_fraction"), "residual.max_fraction")

    _validate_common_sections(config)

    model = config["model"]
    if not isinstance(model, Mapping) or not model.get("name"):
        raise ValueError("model.name is required")
    model_name = str(model.get("name")).lower()
    if model_name == "mimonet":
        conditioned = model.get("conditioning_fields")
        capacities = model.get("sensor_capacities")
        if (
            not isinstance(conditioned, (list, tuple))
            or not isinstance(capacities, (list, tuple))
            or not conditioned
            or len(conditioned) != len(capacities)
            or len(set(conditioned)) != len(conditioned)
        ):
            raise ValueError("mimonet requires one capacity per unique conditioning field")
        observed = config["observations"]["fields"]
        if set(observed) != set(conditioned):
            raise ValueError("mimonet observations must match conditioning_fields exactly")
        if set(conditioned) - set(config["dataset"]["field_names"]):
            raise ValueError("mimonet conditioning_fields must belong to the dataset")
        for name, capacity in zip(conditioned, capacities):
            maximum = observed[name].get("count", observed[name].get("count_max"))
            if int(capacity) < int(maximum):
                raise ValueError(f"mimonet sensor capacity for {name} is below observation count")
        for key in ("basis_dim", "branch_hidden_dim", "trunk_hidden_dim"):
            if key in model and int(model[key]) < 1:
                raise ValueError(f"mimonet {key} must be positive")
        if model.get("merge_type", "mul") not in {"mul", "sum"}:
            raise ValueError("mimonet merge_type must be mul or sum")
        if model.get("sensor_order", "input") not in {"input", "point_index"}:
            raise ValueError("mimonet sensor_order must be input or point_index")
    elif model_name == "voronoi_cnn":
        dataset = config["dataset"]
        grid_shape = dataset.get("grid_shape")
        if dataset.get("reconstruction_unit", "snapshot") != "snapshot" or (
            grid_shape is not None
            and (not isinstance(grid_shape, (list, tuple)) or len(grid_shape) != 2)
        ):
            raise ValueError("Voronoi-CNN requires two-dimensional snapshot grids")
        if config["observations"].get("protocol") == "structured_block_mean":
            raise ValueError("Voronoi-CNN requires point observations, not block means")
        for key in ("hidden_channels", "layers"):
            if key in model and (type(model[key]) is not int or model[key] < 1):
                raise ValueError(f"model.{key} must be a positive integer")
        embedding = model.get("embedding", "voronoi")
        if embedding not in ("voronoi", "mlp"):
            raise ValueError("Voronoi-CNN embedding must be voronoi or mlp")
        if embedding == "mlp":
            capacity = model.get("embedding_sensor_capacity")
            width = model.get("embedding_hidden_dim", 128)
            if type(capacity) is not int or capacity < 1:
                raise ValueError("model.embedding_sensor_capacity must be a positive integer")
            if type(width) is not int or width < 1:
                raise ValueError("model.embedding_hidden_dim must be a positive integer")
            maximum = sum(
                int(settings.get("count", settings.get("count_max")))
                for settings in config["observations"]["fields"].values()
            )
            if maximum > capacity:
                raise ValueError(
                    f"model.embedding_sensor_capacity={capacity} is below the maximum "
                    f"observation count {maximum}"
                )
        elif {"embedding_sensor_capacity", "embedding_hidden_dim"} & model.keys():
            raise ValueError("Voronoi-CNN embedding settings require embedding=mlp")
        evaluation = config.get("evaluation", {})
        if any(
            section.get("query_points") is not None
            for section in (model, evaluation, evaluation.get("preview", {}))
        ):
            raise ValueError("Voronoi-CNN requires query_points: null for native grid queries")
    elif model_name == "pointcloud_ffm":
        backbone = model.get("backbone", "gl_rbf_enh")
        if backbone not in {"gl_rbf_enh", "fno"}:
            raise ValueError("new PointCloudFFM supports only gl_rbf_enh or fno")
        if backbone == "gl_rbf_enh" and model.get("gather_mode", "topk_rbf") != "topk_rbf":
            raise ValueError("new GL_rbf_ENH supports only gather_mode=topk_rbf")
    elif model_name == "diffusion_reconstruct":
        from dataclasses import fields

        from ..models.generative.diffusion_reconstruct import DiffusionReconstructSettings

        _reject_unknown(model, {"name"} | {item.name for item in fields(DiffusionReconstructSettings)}, "model")
        settings = DiffusionReconstructSettings(**{key: value for key, value in model.items() if key != "name"})
        dataset = config["dataset"]
        shape = dataset.get("grid_shape")
        if (
            dataset.get("reconstruction_unit", "snapshot") != "snapshot"
            or (
                shape is not None
                and (
                    not isinstance(shape, (tuple, list))
                    or len(shape) != 2
                    or any(type(size) is not int or size < 2 for size in shape)
                )
            )
        ):
            raise ValueError("DiffusionReconstruct requires two-dimensional snapshot grids")
        protocol = config["observations"].get("protocol", "random_uniform")
        if protocol == "structured_block_mean":
            raise ValueError("DiffusionReconstruct requires point measurements, not block means")
        measure = dataset.get("physical_measure")
        if isinstance(measure, Mapping) and measure.get("provider") == "structured_domain" and protocol != "random_uniform":
            raise ValueError("masked DiffusionReconstruct training requires random_uniform sensors")
        optimization = config["optimization"]
        if optimization.get("adaptive_backward_scaling") or optimization.get("backward_loss_scale", 1) != 1:
            raise ValueError("DiffusionReconstruct microbatch backward requires fixed scale 1")
        evaluation = config["evaluation"]
        for section in (evaluation, evaluation.get("preview", {}), evaluation.get("reconstruction_panel") or {}):
            if section.get("query_points") is not None:
                raise ValueError("DiffusionReconstruct requires query_points: null for native grid queries")
            steps = section.get("generation_steps", evaluation.get("generation_steps", 20))
            if type(steps) is not int or not 1 <= steps <= settings.training_timesteps:
                raise ValueError("DiffusionReconstruct generation_steps must be within model.training_timesteps")
    elif model_name == "diffusion_pde":
        formulation = model.get("formulation", "ddpm")
        if formulation not in {"ddpm", "edm"}:
            raise ValueError("diffusion_pde formulation must be ddpm or edm")
        edm_keys = {
            "sigma_data",
            "sigma_min",
            "sigma_max",
            "rho",
            "p_mean",
            "p_std",
            "high_noise_fraction",
            "train_microbatch_size",
            "precision",
            "model_ema_enabled",
            "model_ema_decay",
            "model_ema_eval",
        }
        if formulation == "ddpm" and edm_keys.intersection(model):
            raise ValueError("EDM model settings require formulation=edm")
        if formulation == "edm":
            if config["observations"].get("protocol") == "structured_block_mean":
                raise ValueError("EDM currently requires point observations, not block means")
            if model.get("backbone", "conditional_unet") != "conditional_unet":
                raise ValueError("EDM requires backbone=conditional_unet")
            if {"hidden_channels", "training_timesteps"}.intersection(model):
                raise ValueError("EDM does not use hidden_channels or training_timesteps")
            for key, default in (
                ("sigma_data", 1.0),
                ("sigma_min", 0.002),
                ("sigma_max", 80.0),
                ("rho", 7.0),
                ("p_std", 1.2),
            ):
                value = float(model.get(key, default))
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"model.{key} must be finite and positive")
            if float(model.get("sigma_min", 0.002)) >= float(model.get("sigma_max", 80.0)):
                raise ValueError("EDM sigma_min must be below sigma_max")
            if not math.isfinite(float(model.get("p_mean", -0.5))):
                raise ValueError("EDM p_mean must be finite")
            if not 0 <= float(model.get("high_noise_fraction", 0.0)) <= 1:
                raise ValueError("EDM high_noise_fraction must be in [0, 1]")
            microbatch = model.get("train_microbatch_size", 32)
            if isinstance(microbatch, bool) or not isinstance(microbatch, int) or microbatch < 1:
                raise ValueError("EDM train_microbatch_size must be a positive integer")
            if model.get("precision", "fp32") not in {"fp32", "bf16"}:
                raise ValueError("EDM precision must be fp32 or bf16")
            for key in ("model_ema_enabled", "model_ema_eval"):
                if key in model and not isinstance(model[key], bool):
                    raise TypeError(f"model.{key} must be boolean")
            if not 0 <= float(model.get("model_ema_decay", 0.999)) < 1:
                raise ValueError("EDM model_ema_decay must be in [0, 1)")
            if config.get("optimization", {}).get("adaptive_backward_scaling", False):
                raise ValueError("EDM microbatch backward does not use adaptive_backward_scaling")
            if float(config.get("optimization", {}).get("backward_loss_scale", 1.0)) != 1:
                raise ValueError("EDM microbatch backward requires backward_loss_scale=1")
            evaluation = config.get("evaluation", {})
            for settings in (
                evaluation,
                evaluation.get("preview", {}),
                evaluation.get("reconstruction_panel", {}),
            ):
                if (
                    int(settings.get("generation_steps", evaluation.get("generation_steps", 32)))
                    < 2
                ):
                    raise ValueError("EDM Heun sampling requires generation_steps >= 2")
        backbone = str(
            model.get("backbone", "conditional_unet" if formulation == "edm" else "plain_cnn")
        ).lower()
        if backbone not in {"plain_cnn", "conditional_unet"}:
            raise ValueError("diffusion_pde backbone must be plain_cnn or conditional_unet")
        if int(model.get("training_timesteps", 1000)) < 2:
            raise ValueError("model.training_timesteps must be at least two")
        if backbone == "plain_cnn":
            hidden_channels = int(model.get("hidden_channels", 32))
            if hidden_channels < 4 or hidden_channels % 4:
                raise ValueError("model.hidden_channels must be a positive multiple of four")
        else:
            base_channels = int(model.get("base_channels", 64))
            multipliers = tuple(
                int(value) for value in model.get("channel_multipliers", (1, 2, 4, 8))
            )
            levels = tuple(int(value) for value in model.get("attention_levels", (2, 3)))
            heads = int(model.get("attention_heads", 4))
            if base_channels < 4:
                raise ValueError("model.base_channels must be at least four")
            if not multipliers or any(value < 1 for value in multipliers):
                raise ValueError("model.channel_multipliers must contain positive integers")
            if int(model.get("num_res_blocks", 2)) < 1:
                raise ValueError("model.num_res_blocks must be positive")
            if int(model.get("time_embed_dim", 256)) < 4:
                raise ValueError("model.time_embed_dim must be at least four")
            if heads < 1:
                raise ValueError("model.attention_heads must be positive")
            dropout = float(model.get("dropout", 0.0))
            if not 0.0 <= dropout < 1.0:
                raise ValueError("model.dropout must lie in [0, 1)")
            if any(level < 0 or level >= len(multipliers) for level in levels):
                raise ValueError("model.attention_levels contains an invalid U-Net level")
            if any(base_channels * multipliers[level] % heads for level in levels):
                raise ValueError(
                    "model attention level channels must be divisible by attention_heads"
                )
    elif model_name == "gl_rbf_cq":
        if model.get("rollout_velocity_limit") is not None:
            _method_parameter(model["rollout_velocity_limit"], "model.rollout_velocity_limit")
        support_mode = model.get("cq_measurement_support_mode", "rbf_value_support")
        if support_mode not in {"none", "rbf_value_support", "rbf_value_coverage"}:
            raise ValueError("invalid gl_rbf_cq cq_measurement_support_mode")
        support_bandwidth = float(model.get("cq_support_bandwidth", 0.05))
        if not math.isfinite(support_bandwidth) or support_bandwidth <= 0:
            raise ValueError("model.cq_support_bandwidth must be finite and positive")
        backbone = str(model.get("backbone", "GL_rbf_ENH_CQ")).lower()
        if backbone != "gl_rbf_enh_cq":
            raise ValueError("gl_rbf_cq requires backbone=GL_rbf_ENH_CQ")
        execution = str(model.get("condition_attention_execution", "cached_kv"))
        if execution not in {"legacy_mha", "cached_kv"}:
            raise ValueError(
                "gl_rbf_cq condition_attention_execution must be legacy_mha or cached_kv"
            )
        if model.get("sensor_attention_padding_mode", "full") != "full":
            raise ValueError("gl_rbf_cq requires sensor_attention_padding_mode=full")
        if str(model.get("gather_mode", "topk_rbf_glres")) != "topk_rbf_glres":
            raise ValueError("gl_rbf_cq requires gather_mode=topk_rbf_glres")
        for key in (
            "gather_topk",
            "gather_query_chunk_size",
            "train_query_microbatch_size",
            "reconstruction_query_chunk_size",
            "cq_query_dim",
            "cq_readout_rank",
            "cq_readout_heads",
        ):
            if key in model and int(model[key]) < 1:
                raise ValueError(f"model.{key} must be positive")
        query_dim = int(model.get("cq_query_dim", 128))
        query_heads = int(model.get("cq_readout_heads", 4))
        readout_rank = int(model.get("cq_readout_rank", 64))
        if query_dim % query_heads != 0:
            raise ValueError("model.cq_query_dim must be divisible by cq_readout_heads")
        if readout_rank % query_heads != 0:
            raise ValueError("model.cq_readout_rank must be divisible by cq_readout_heads")
        backend = str(model.get("neighbor_backend", "torch"))
        if backend not in {"torch", "keops"}:
            raise ValueError("model.neighbor_backend must be torch or keops")
        if "model_ema_decay" in model and not 0.0 <= float(model["model_ema_decay"]) < 1.0:
            raise ValueError("model.model_ema_decay must be in [0, 1)")
    if stage == "base_training" and model_name == "pinn":
        raise ValueError(
            "pinn is available only through direct_physics with a case PhysicsProvider"
        )
    if (
        model_name == "latent_fm"
        and int(model.get("stage", 1)) == 2
        and not model.get("stage1_checkpoint")
    ):
        raise ValueError("latent_fm stage 2 requires model.stage1_checkpoint")
    if model_name == "latent_fm":
        latent_stage = int(model.get("stage", 1))
        native_velocity_limit = model.get("native_velocity_limit")
        if native_velocity_limit is not None:
            if latent_stage != 2:
                raise ValueError("model.native_velocity_limit requires LatentFM stage 2")
            _method_parameter(native_velocity_limit, "model.native_velocity_limit")
        conditioning_mode = model.get("conditioning_mode", "local_raster")
        if conditioning_mode not in ("local_raster", "global_sensor_attention"):
            raise ValueError("invalid model.conditioning_mode for LatentFM")
        global_settings = {
            "condition_attention_width": 64,
            "condition_attention_heads": 4,
            "condition_query_stride": 8,
        }
        if conditioning_mode == "global_sensor_attention":
            if latent_stage != 2:
                raise ValueError("global latent conditioning requires native stage 2")
            for key, default in global_settings.items():
                value = model.get(key, default)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"model.{key} must be a positive integer")
            width = model.get("condition_attention_width", 64)
            heads = model.get("condition_attention_heads", 4)
            if width % heads:
                raise ValueError("model.condition_attention_width must be divisible by heads")
        elif set(global_settings) & model.keys():
            raise ValueError("LatentFM attention settings require global_sensor_attention")
        checkpoint_sha256 = model.get("stage1_checkpoint_sha256")
        if checkpoint_sha256 is not None and (
            latent_stage != 2
            or not isinstance(checkpoint_sha256, str)
            or len(checkpoint_sha256) != 64
            or any(character not in "0123456789abcdef" for character in checkpoint_sha256)
        ):
            raise ValueError("model.stage1_checkpoint_sha256 requires a lowercase SHA-256 in native stage 2")
        if (
            config["runtime"].get("ordered_base_recording")
            and latent_stage == 2
            and checkpoint_sha256 is None
        ):
            raise ValueError("ordered LatentFM native stage 2 requires model.stage1_checkpoint_sha256")

    observations = config["observations"]
    if observations.get("requires_validated_grid_mapping") and not config["dataset"].get(
        "grid_mapping_verified", False
    ):
        raise ValueError("structured sensor protocol requires dataset.grid_mapping_verified=true")
    for key in ("spatial_downsample_ratio", "temporal_downsample_ratio"):
        if key in observations and int(observations[key]) < 1:
            raise ValueError(f"observations.{key} must be a positive integer")
    if stage == "base_training":
        _validate_base_training(config)
    elif stage == "post_training":
        _validate_post_training(config)
    elif stage == "direct_physics":
        _validate_direct_physics(config)
