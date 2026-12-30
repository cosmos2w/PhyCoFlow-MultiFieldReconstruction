"""Terminal progress and live loss figures shared by every training stage."""

from __future__ import annotations

import json
import math
import os
import warnings
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

from tqdm.auto import tqdm

from ..run_logs import history_paths, log_path
from .history_plotting import (
    HISTORY_MUTED_TEXT_COLOR,
    HISTORY_TEXT_COLOR,
    find_calibration_freeze,
    mark_calibration_freeze,
    plot_recorded_trend,
    style_history_axis,
    style_loss_axis,
)

_LOSS_KEYS = ("total", "data_loss", "coherence_loss", "member_dispersion_penalty", "physics_loss", "validation_loss")
_LOSS_LABELS = {
    "total": "total",
    "data_loss": "data",
    "coherence_loss": "coherence",
    "member_dispersion_penalty": "dispersion floor",
    "physics_loss": "physics",
    "validation_loss": "validation",
}
_PLOT_LABELS = {
    "total": "Total objective",
    "data_loss": "Training data",
    "coherence_loss": "Coherence",
    "member_dispersion_penalty": "Member dispersion floor",
    "physics_loss": "Physics",
    "validation_loss": "Fixed validation",
    "data_mse": "Training field MSE",
    "latent_flow_mse": "Latent flow velocity MSE",
    "autoencoder_mse": "Dense codec reconstruction MSE",
    "edm_weighted_mse": "EDM-weighted denoising MSE",
    "edm_clean_mse": "Clean-field estimate MSE",
}
_LOSS_COLORS = {
    "total": "#2563A6",
    "data_loss": "#D97706",
    "coherence_loss": "#16827C",
    "member_dispersion_penalty": "#8E5887",
    "physics_loss": "#C2410C",
    "validation_loss": "#7C5AB8",
    "data_mse": "#D97706",
    "latent_flow_mse": "#2563A6",
    "autoencoder_mse": "#16827C",
    "edm_weighted_mse": "#2563A6",
    "edm_clean_mse": "#16827C",
}
_COHERENCE_FAMILY_PREFIX = "coherence_family/"
_COHERENCE_FAMILY_SUFFIX = "/weighted_contribution"
_OPTIMIZATION_KEYS = (
    "data_grad_norm",
    "coherence_grad_norm",
    "combined_grad_norm",
    "gradient_cosine",
    "gradient_conflict_fraction",
)
_TEXT_COLOR = HISTORY_TEXT_COLOR
_MUTED_TEXT_COLOR = HISTORY_MUTED_TEXT_COLOR
_OPTIMIZATION_COLORS = {
    "data_grad_norm": "#2563A6",
    "coherence_grad_norm": "#16827C",
    "combined_grad_norm": "#384252",
    "gradient_cosine": "#3B6EA8",
    "gradient_conflict_fraction": "#D95F59",
}
EXHAUSTIVE_SCALE_RECORDING_COLUMNS = {
    "scale_exhaustive_self_condition_leaves": {
        "type": "integer",
        "units": "condition-leaf evaluations",
        "meaning": "Exhaustive Scale unary leaves evaluated across training conditions during the reporting epoch.",
    },
    "scale_exhaustive_pair_condition_leaves": {
        "type": "integer",
        "units": "condition-leaf evaluations",
        "meaning": "Exhaustive Scale unordered pair leaves evaluated across training conditions during the reporting epoch.",
    },
}
MEMBER_DISPERSION_RECORDING_COLUMN = {
    "name": "member_dispersion_penalty",
    "type": "number",
    "units": "dimensionless",
    "meaning": "Mean weighted positive deficit below the declared TRAIN SOURCE J2 dispersion floor.",
}
MEMBER_DISPERSION_COMBINED_COLUMN_MEANINGS = {
    "round7_active_field_row": "Any active external field row, combining member-MSE feedback and any active dispersion floor.",
    "round7_active_field_row_fraction": "Fraction of accepted updates with an active external field row, combining member-MSE feedback and any active dispersion floor.",
    "action_constraint_product": "Dot product of the combined member-MSE and dispersion-floor gradient and the actual AdamW displacement, including weight decay.",
}
BASE_RECORDING_COLUMNS = {
    "step": ("integer", "updates", "Cumulative completed optimizer updates."),
    "epoch": ("integer", "reporting_epochs", "Completed reporting epoch."),
    "batches": ("integer", "updates", "Completed optimizer updates in this reporting epoch."),
    "epoch_complete": ("boolean", "boolean", "Whether all updates for this reporting epoch completed."),
    "data_mse": ("number", "model_field_units_squared", "Mean training-batch masked field reconstruction MSE."),
    "autoencoder_mse": ("number", "normalized_field_units_squared", "Mean training-batch dense codec reconstruction MSE. This diagnostic is the optimized objective only in Stage0."),
    "latent_flow_mse": ("number", "latent_velocity_units_squared", "Mean training-batch rectified-flow velocity MSE in Stage1."),
    "edm_weighted_mse": ("number", "dimensionless", "Mean EDM-weighted clean-field MSE on valid native sites, including observed entries."),
    "edm_clean_mse": ("number", "model_field_units_squared", "Mean unweighted clean-field MSE on valid native sites in the dataset's normalized field units."),
    "gradient_norm": ("number", "parameter_gradient_norm", "Mean pre-clipping Euclidean gradient norm after unscaling."),
    "backward_loss_scale": ("number", "dimensionless", "Mean numerical scale applied before backward."),
    "backward_retries": ("number", "retries_per_update", "Mean number of backward retries per update."),
    "objective_condition_visits": ("integer", "condition_visits", "Total dense TRAIN snapshots presented to the objective. Repeat visits count individually."),
    "dataset_pass_equivalents": ("number", "train_split_equivalents", "Objective condition visits divided by the size of TRAIN. This measures exposure."),
    "finite_counts": ("object", "updates", "Per-column number of finite update values used in the epoch accumulator."),
    "update_mode_counts": ("object", "updates", "Per-mode update counts when a model emits update modes."),
}


def _format_duration(seconds: float) -> str:
    """Format long epoch estimates without expanding the progress line excessively."""
    total_seconds = max(0, round(seconds))
    days, remainder = divmod(total_seconds, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, seconds = divmod(remainder, 60)
    if days:
        return f"{days}d{hours:02}h{minutes:02}m"
    if hours:
        return f"{hours}h{minutes:02}m{seconds:02}s"
    if minutes:
        return f"{minutes}m{seconds:02}s"
    return f"{seconds}s"


class TrainingMonitor:
    """Report batch progress and persist compact epoch-level loss diagnostics."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        start_step: int,
        final_step: int,
        configured_steps: int,
        steps_per_epoch: int,
        description: str,
        enabled: bool = True,
        plot_every_steps: int = 10,
        resume_state: Mapping[str, Any] | None = None,
        origin_step: int = 0,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.history_path = log_path(self.run_dir, "history.jsonl")
        self.validation_history_path = log_path(self.run_dir, "validation_history.jsonl")
        self.plot_path = log_path(self.run_dir, "loss_history.png")
        self.optimization_plot_path = log_path(self.run_dir, "optimization_diagnostics.png")
        self.origin_step = int(origin_step)
        self.final_step = int(final_step)
        self.configured_steps = int(configured_steps)
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.total_epochs = max(1, math.ceil((self.configured_steps - self.origin_step) / self.steps_per_epoch))
        # Keep the established config key for compatibility, but interpret its
        # value as an epoch interval.  History and plots should scale with the
        # number of epochs, not with potentially millions of optimizer steps.
        self.plot_every_epochs = max(1, int(plot_every_steps))
        self.description = str(description)
        self.enabled = bool(enabled)
        self._steps: dict[str, list[int]] = defaultdict(list)
        self._values: dict[str, list[float]] = defaultdict(list)
        self._coherence_semantics: set[str] = set()
        self._data_semantics: set[str] = set()
        self._validation_plot_label = "Fixed validation · recorded metric"
        self._epoch_sums: dict[str, float] = defaultdict(float)
        self._epoch_counts: dict[str, int] = defaultdict(int)
        self._epoch_latest: dict[str, Any] = {}
        self._epoch_booleans: dict[str, int] = defaultdict(int)
        self._epoch_modes: dict[str, int] = defaultdict(int)
        self._epoch_missing: set[str] = set()
        self._epoch_batch_count_seen = 0
        self._last_step: int | None = None
        self._last_epoch: int | None = None
        self._pending_epoch_report: dict[str, Any] | None = None
        self.last_epoch_report: dict[str, Any] | None = None
        self._plot_available = True
        self._calibration_freeze_epoch = None
        self._recording_definitions = None
        self._loss_component_order = []
        self._direct_recording = False
        self._member_mse_recording = False
        self._member_dispersion_recording = False
        self._exhaustive_scale_recording = False
        self._ordered_base_recording = False
        self._recording_batch_size = None
        self._recording_definitions_path = self.run_dir / "logs" / "recording_definitions.json"
        config_path = self.run_dir / "resolved_config.yaml"
        if config_path.is_file():
            from ..config import load_config

            self._calibration_freeze_epoch = find_calibration_freeze([], load_config(config_path))
            config = load_config(config_path)
            self._recording_batch_size = config.get("optimization", {}).get("batch_size")
            self._loss_component_order = [name for name, settings in config.get("coherence", {}).get("families", {}).items() if settings.get("enabled", True)]
            fidelity = config.get("optimization", {}).get("multitask", {}).get("fidelity_budget", {})
            self._member_dispersion_recording = config.get("optimization", {}).get("multitask", {}).get("member_dispersion_floor") is not None
            if self._member_dispersion_recording:
                self._loss_component_order.append("member_dispersion_penalty")
            saved_columns = []
            if int(start_step) and self._recording_definitions_path.is_file():
                saved_columns = [column["name"] for column in
                    json.loads(self._recording_definitions_path.read_text()).get("columns", [])]
            history_started = False
            if self.history_path.is_file():
                with self.history_path.open(encoding="utf-8") as history:
                    history_started = any(line.strip() for line in history)
            # Before epoch one, the checkpoint owns the partial accumulators;
            # no column file exists yet. Existing legacy history keeps its mode.
            before_first_record = not self._recording_definitions_path.is_file() and not history_started
            self._member_mse_recording = (fidelity.get("metric") == "physical_member_mse_model_units" and
                (not int(start_step) or before_first_record or "fidelity_estimator" in saved_columns))
            scalable = config.get("coherence", {}).get("scalable_anchored_coherence", {})
            self._exhaustive_scale_recording = scalable.get("scale_additive_mode") == "exhaustive"
            self._ordered_base_recording = config.get("runtime", {}).get(
                "ordered_base_recording", False
            )
            self._ordered_recording = bool(scalable.get("common_prefit") or config.get("optimization", {}).get("direct_supervision") or self._member_mse_recording or self._exhaustive_scale_recording or self._ordered_base_recording)
            if self._ordered_base_recording:
                if config["model"]["name"] == "latent_fm":
                    self._loss_component_order = (
                        ["autoencoder_mse"] if int(config["model"].get("stage", 1)) == 1
                        else ["latent_flow_mse", "autoencoder_mse"]
                    )
                elif config["model"]["name"] == "diffusion_reconstruct":
                    self._loss_component_order = ["edm_weighted_mse", "edm_clean_mse"]
                else:
                    self._loss_component_order = ["data_mse"]
                self._train_split_size = int(json.loads((self.run_dir / "run_manifest.json").read_text())["training_split_sample_count"])
            if config.get("optimization", {}).get("direct_supervision"):
                self._direct_recording = True
                self._loss_component_order = ["native", "state", "scale", "shape"] if config["optimization"]["direct_supervision"]["mode"] == "safeguarded" else ["native"]
        else:
            self._ordered_recording = False
        if self._ordered_recording and int(start_step) % self.steps_per_epoch:
            if resume_state is None or resume_state.get("version") != "ordered_monitor_state_v1" or resume_state.get("step") != int(start_step):
                raise ValueError("ordered recording requires checkpointed partial-epoch loss accumulation")
            self._epoch_sums.update(resume_state["sums"])
            self._epoch_counts.update(resume_state["counts"])
            self._epoch_latest.update(resume_state["latest"])
            self._epoch_booleans.update(resume_state["booleans"])
            self._epoch_modes.update(resume_state["modes"])
            self._epoch_missing.update(resume_state["missing"])
            self._epoch_batch_count_seen = int(resume_state["batch_count"])
            if self._epoch_batch_count_seen != int(start_step) % self.steps_per_epoch:
                raise ValueError("checkpointed loss accumulation cursor mismatch")
        if self._ordered_recording and self._recording_definitions_path.is_file():
            self._recording_definitions = json.loads(self._recording_definitions_path.read_text())
        self._load_existing_history()
        self._load_existing_validation_history()
        self._last_step = int(start_step) if start_step else None
        self.active_epoch = (int(start_step) - self.origin_step) // self.steps_per_epoch + 1
        self._epoch_started = perf_counter()
        self._epoch_observed_batches = 0
        self.progress = self._new_epoch_bar(
            self.active_epoch,
            initial=int(start_step) % self.steps_per_epoch,
        )
        if enabled:
            tqdm.write(f"Run directory: {self.run_dir}")
            tqdm.write(f"Live loss figure: {self.plot_path}")

    def _epoch_batch_count(self, epoch: int) -> int:
        epoch_start = (epoch - 1) * self.steps_per_epoch
        return min(self.steps_per_epoch, self.configured_steps - self.origin_step - epoch_start)

    def checkpoint_state(self) -> dict[str, Any]:
        """Snapshot ordered partial-epoch accumulators at the accepted cursor."""
        return {"version": "ordered_monitor_state_v1", "step": self._last_step or 0,
                "sums": dict(self._epoch_sums), "counts": dict(self._epoch_counts),
                "latest": dict(self._epoch_latest), "booleans": dict(self._epoch_booleans),
                "modes": dict(self._epoch_modes), "missing": sorted(self._epoch_missing),
                "batch_count": self._epoch_batch_count_seen}

    def _new_epoch_bar(self, epoch: int, *, initial: int):
        self._epoch_started = perf_counter()
        self._epoch_observed_batches = 0
        return tqdm(
            total=self._epoch_batch_count(epoch),
            initial=initial,
            desc=f"{self.description} epoch {epoch}/{self.total_epochs}",
            unit="batch",
            dynamic_ncols=True,
            disable=not self.enabled,
        )

    def _load_existing_history(self) -> None:
        for path in history_paths(self.run_dir, "history.jsonl"):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        self._capture(json.loads(line))

    def _load_existing_validation_history(self) -> None:
        for path in history_paths(self.run_dir, "validation_history.jsonl"):
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        self._capture(json.loads(line))

    def _capture(self, row: Mapping[str, Any]) -> None:
        freeze = find_calibration_freeze([dict(row)])
        if freeze is not None:
            self._calibration_freeze_epoch = (
                freeze if self._calibration_freeze_epoch is None
                else min(freeze, self._calibration_freeze_epoch)
            )
        if row.get("validation_plot_label"):
            self._validation_plot_label = str(row["validation_plot_label"])
        step = int(row.get("step", 0))
        coherence = row.get("coherence_loss")
        if isinstance(coherence, (int, float)) and math.isfinite(float(coherence)):
            self._coherence_semantics.add(
                "direction"
                if row.get("total_semantics") == "parameter_direction_without_scalar_objective"
                else "scalar"
            )
        data = row.get("data_loss")
        if isinstance(data, (int, float)) and math.isfinite(float(data)):
            self._data_semantics.add(
                "paired"
                if row.get("data_retention_objective") == "paired_endpoint_field_budget"
                else "other"
            )
        family_keys = (
            key
            for key in row
            if key.startswith(_COHERENCE_FAMILY_PREFIX) and key.endswith(_COHERENCE_FAMILY_SUFFIX)
        )
        base_losses = self._loss_component_order if self._ordered_base_recording else ()
        for key in (*_LOSS_KEYS, *base_losses, *_OPTIMIZATION_KEYS, *family_keys):
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                self._steps[key].append(step)
                self._values[key].append(float(value))

    def _epoch_coordinates(self, steps: list[int]) -> list[float]:
        """Express completed optimizer batches as fractional training epochs."""
        return [(step - self.origin_step) / self.steps_per_epoch for step in steps]

    def _accumulate_epoch(self, row: Mapping[str, Any]) -> None:
        self._epoch_batch_count_seen += 1
        for key, value in row.items():
            if key == "step":
                continue
            if isinstance(value, bool):
                self._epoch_booleans[key] += int(value)
            elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                self._epoch_sums[key] += float(value)
                self._epoch_counts[key] += 1
            elif value is None or isinstance(value, (int, float)):
                self._epoch_missing.add(key)
            elif key == "update_mode":
                self._epoch_modes[str(value)] += 1
            else:
                self._epoch_latest[key] = value

    def _flush_epoch(self, *, epoch: int, step: int) -> dict[str, Any]:
        batches = self._epoch_batch_count_seen
        if batches < 1:
            raise RuntimeError("cannot flush an empty training-history epoch")
        row = {
            "step": int(step),
            **({"absolute_epoch": int((step - 1) // self.steps_per_epoch + 1)} if self.origin_step else {}),
            "epoch": int(epoch),
            "batches": int(batches),
            "epoch_complete": batches == self._epoch_batch_count(epoch),
            **{key: value / self._epoch_counts[key] for key, value in self._epoch_sums.items()},
            **self._epoch_latest,
            **{key: None for key in sorted(self._epoch_missing) if key not in self._epoch_counts},
            **{key: count > 0 for key, count in self._epoch_booleans.items()},
            **{f"{key}_fraction": count / batches for key, count in self._epoch_booleans.items()},
            "finite_counts": dict(self._epoch_counts),
            "update_mode_counts": dict(self._epoch_modes),
        }
        if self._epoch_modes:
            row["update_mode"] = (
                next(iter(self._epoch_modes)) if len(self._epoch_modes) == 1 else "mixed"
            )
        if "attempted_condition_visits" in self._epoch_sums:
            row["attempted_condition_visits"] = int(self._epoch_sums["attempted_condition_visits"])
            row["accepted_objective_condition_visits"] = int(self._epoch_sums["accepted_objective_condition_visits"])
            row["accepted_actions"] = int(self._epoch_booleans.get("update_accepted", batches))
        if self._exhaustive_scale_recording:
            for name in EXHAUSTIVE_SCALE_RECORDING_COLUMNS:
                if self._epoch_counts.get(name) != batches:
                    raise ValueError(f"exhaustive Scale recording requires a count for every update: {name}")
                row[name] = int(self._epoch_sums[name])
        if self._ordered_base_recording:
            visits = int(self._epoch_sums["objective_condition_visits"])
            row["objective_condition_visits"] = visits
            row["dataset_pass_equivalents"] = visits / self._train_split_size
        if self._ordered_recording:
            if self._recording_definitions is not None:
                order = self._recording_definitions["accumulation_order"]
                current = dict(self._epoch_sums)
                self._epoch_sums.clear()
                self._epoch_sums.update({key: current[key] for key in order if key in current})
                self._epoch_sums.update({key: value for key, value in current.items() if key not in order})
            def kind(value):
                if value is None:
                    return "nullable"
                if isinstance(value, bool):
                    return "bool"
                if isinstance(value, (int, float)):
                    return "number"
                if isinstance(value, str):
                    return "string"
                return "object"
            def definition(key, value):
                if self._ordered_base_recording:
                    if key == "total":
                        objective = self._loss_component_order[0]
                        units = BASE_RECORDING_COLUMNS[objective][1]
                        return {"name": key, "type": "number", "units": units, "meaning": f"Mean optimized {objective} over training updates."}
                    column_type, units, meaning = BASE_RECORDING_COLUMNS[key]
                    return {"name": key, "type": column_type, "units": units, "meaning": meaning}
                if key in EXHAUSTIVE_SCALE_RECORDING_COLUMNS:
                    return {"name": key, **EXHAUSTIVE_SCALE_RECORDING_COLUMNS[key]}
                if key == "member_dispersion_penalty":
                    return dict(MEMBER_DISPERSION_RECORDING_COLUMN)
                # Existing histories own their exact recording definitions.
                # Retain these known predecessor descriptions on resume, while
                # giving newly created member-risk runs their actual clock.
                if self._member_mse_recording and self._recording_definitions is not None:
                    prior = next((column for column in self._recording_definitions["columns"]
                                  if column["name"] == key), None)
                    legacy = {
                        "field_violation": ("normalized_field_risk", "Field-ordered member-MSE excess above its frozen bound divided by the declared positive field scale."),
                        "field_signed_mean_risk": ("model_field_units_squared", "Field-ordered signed mean-risk diagnostic on the same training action, unavailable for a single member."),
                    }
                    if key in {"step", "epoch", "absolute_epoch", "batches", "completed_updates"}:
                        legacy[key] = ("reporting_epochs" if key in {"epoch", "absolute_epoch"} else "updates", "Completed clock or count in the saved B64/12 reporting convention.")
                    if prior is not None and key in legacy and (prior.get("units"), prior.get("meaning")) == legacy[key]:
                        return {"name": key, "type": kind(value), "units": prior["units"], "meaning": prior["meaning"]}
                if self.origin_step and key in {"step", "epoch", "absolute_epoch"}:
                    meanings = {
                        "step": f"Absolute accepted updates, including the {self.origin_step} accepted parent updates before this fork.",
                        "epoch": "Reporting epoch within this new fork phase, starting at 1.",
                        "absolute_epoch": f"Absolute reporting epoch including the {self.origin_step / self.steps_per_epoch:g} parent epochs before this fork.",
                    }
                    return {"name": key, "type": kind(value),
                            "units": "updates" if key == "step" else "reporting_epochs",
                            "meaning": meanings[key]}
                if self._direct_recording:
                    units = "dimensionless"
                    meaning = "Finite numeric values are averaged over attempted updates, including rejected attempts; structured values retain the last attempt."
                    if key in {"step", "batches", "attempted_updates"}:
                        units, meaning = "attempts", "Completed attempted updates, including consumed rejections."
                    elif key == "epoch":
                        units, meaning = "reporting_epochs", "Completed reporting epoch."
                    elif key in {"accepted_actions", "accepted_updates"}:
                        units, meaning = "actions", "Number of accepted optimizer actions in this reporting epoch."
                    elif key == "attempted_condition_visits":
                        units, meaning = "condition_visits", "Sum of condition visits in attempted updates, including rejections."
                    elif key == "accepted_objective_condition_visits":
                        units, meaning = "condition_visits", "Sum of objective-bearing condition visits for accepted actions."
                    elif key.endswith("_seconds"):
                        units, meaning = "seconds", "Measured wall duration averaged over attempted updates; update and data-wait durations are recorded separately."
                    elif key in {"native_data_loss", "data_loss"}:
                        units, meaning = "native_objective_units", "Raw sampled mean-squared bridge-velocity error in model-field velocity units squared, averaged over attempted updates before the native outer unit is applied."
                    elif key in {"total", "direct_scalar"}:
                        units, meaning = "normalized_scalar", "Attempt-mean optimized scalar: native divided by its fixed unit, plus the equally weighted unit-normalized State, Scale and Shape terms for the safeguarded route."
                    elif key in {"field_excess_pre", "field_excess_post", "field_source_risk", "field_tolerance"}:
                        units, meaning = "model_field_units_squared", "Last attempted batch values, ordered by the saved dataset field order; excess is the paired live-minus-immutable-SOURCE signed mean risk and tolerance is the fixed replay-derived numerical allowance."
                    elif key == "action_dot":
                        units, meaning = "normalized_scalar", "Attempt-mean dot product of the unclipped direct-objective gradient and the complete proposed AdamW displacement, including weight decay."
                    elif key == "action_norm":
                        units, meaning = "parameter_space_norm", "Attempt-mean Euclidean norm of the complete proposed AdamW displacement before any half action."
                    elif key == "action_alpha":
                        units, meaning = "displacement_fraction", "Attempt-mean applied fraction: 1 for full action, 0.5 for half action, 0 for rejection or no-op."
                    elif key == "action_reason":
                        units, meaning = "category", "Reason for the last attempted proposal; per-attempt reasons are in direct_updates.jsonl."
                    elif key in {"field_source_ensemble_checks", "field_post_ensemble_checks"}:
                        units, meaning = "ensemble_checks_per_attempt", "Mean count of no-gradient SOURCE or post-proposal J2 field checks per attempted update."
                    elif key in {"update_accepted", "update_accepted_fraction"}:
                        units, meaning = "boolean_or_fraction", "Any accepted action in the epoch, or the fraction of all attempts accepted."
                    elif key == "optimizer_lr":
                        units, meaning = "optimizer_step_scale", "AdamW learning rate used by the attempted proposal, averaged over attempts."
                    elif key.startswith("coherence_family/") or "coherence" in key:
                        units, meaning = "declared_representation_units", "Sampled coherence diagnostic under the frozen family definitions, averaged over attempts."
                    elif key.endswith(("_grad_norm", "_direction_norm")):
                        units, meaning = "parameter_gradient_norm", "Attempt-mean norm in the declared trainable parameter space."
                    return {"name": key, "type": kind(value), "units": units, "meaning": meaning}
                units, meaning = "dimensionless", "Accepted-update epoch diagnostic; structured values retain their named axes."
                if self._member_mse_recording and key == "fidelity_estimator":
                    units, meaning = "configuration", "Selected risk, sampled physical quadrature and genuine member count for the accepted training action."
                elif self._member_mse_recording and key in {"field_risk", "field_member_mse", "field_reference_risk", "field_upper_bound"}:
                    units, meaning = "model_field_units_squared", "Field-ordered pooled member MSE on the training batch, frozen SOURCE reference, or accepted bound as named; structured values retain the last accepted action."
                elif self._member_mse_recording and key == "field_control_upper_bound":
                    units, meaning = "model_field_units_squared", "Field-ordered temporary controller bound for the last accepted action; the separate frozen upper bound remains the final fidelity allowance."
                elif self._member_mse_recording and key == "field_control_violation":
                    units, meaning = "normalized_field_risk", "Field-ordered member-MSE excess over the temporary controller bound divided by the declared positive field scale for the last accepted batch."
                elif self._member_mse_recording and key == "field_measured_risk_drift":
                    units, meaning = "normalized_field_risk", "Field-ordered sampled member-MSE difference from the SOURCE reference divided by the declared positive field scale for the last accepted batch."
                elif self._member_mse_recording and key == "field_paired_source_risk":
                    units, meaning = "model_field_units_squared", "Frozen SOURCE member MSE on the live action's conditions, observations, member streams and quadrature."
                elif self._member_mse_recording and key == "field_paired_risk_drift":
                    units, meaning = "normalized_field_risk", "Live minus same-batch SOURCE member MSE divided by the frozen positive field scale for the last accepted batch."
                elif self._member_mse_recording and key == "fidelity_control_epoch":
                    units, meaning = "reporting_epochs", "Mean absolute pre-action reporting age used by the fidelity-control schedule over accepted updates in this epoch."
                elif self._member_mse_recording and key == "fidelity_control_fraction":
                    units, meaning = "fraction", "Mean released fraction of the final relative fidelity allowance over accepted updates in this epoch."
                elif self._member_mse_recording and key == "field_signed_mean_risk":
                    units, meaning = "model_field_units_squared", "Field-ordered signed mean-risk diagnostic from the last accepted batch, unavailable for a single member."
                elif self._member_mse_recording and key == "field_violation":
                    units, meaning = "normalized_field_risk", "Field-ordered member-MSE excess above its frozen bound divided by the declared positive field scale for the last accepted batch."
                elif self._member_mse_recording and key == "field_quadrature":
                    units, meaning = "native_grid_points", "Declared selected support and rotating without-replacement complement for field-risk feedback."
                elif self._member_mse_recording and key in {"step", "epoch", "absolute_epoch", "batches", "completed_updates"}:
                    units = "reporting_epochs" if key in {"epoch", "absolute_epoch"} else "updates"
                    meaning = (f"Completed clock or count with {self.steps_per_epoch} updates per reporting epoch "
                               f"and an optimization batch cap of {self._recording_batch_size} conditions.")
                elif key == "round7_executor":
                    units, meaning = "configuration", "Executor row-chunk, checkpoint and rollout context-cache policies, fixed Scale objective, and SHA-256 identity of the selected-complement field reference."
                elif key == "round7_scale_kappa":
                    units, meaning = "dimensionless", "Fixed TRAIN-derived multiplier of raw joint Scale; one for the composite control."
                elif key in {"round7_active_field_row", "round7_active_field_row_fraction"}:
                    units, meaning = "boolean_or_fraction", "Any active multiplier-weighted field row, or fraction of accepted updates with that row."
                elif key in {"step", "epoch", "absolute_epoch", "batches", "completed_updates"}:
                    units, meaning = "reporting_epochs" if key in {"epoch", "absolute_epoch"} else "updates", "Completed clock or count in the saved B64/12 reporting convention."
                elif key == "data_wait_seconds":
                    units, meaning = "seconds", "Mean host time from completed callbacks to the next yielded batch, including batch-source waiting and host-to-device enqueue; no GPU synchronization is added."
                elif key.endswith("_seconds"):
                    units, meaning = "seconds", "Measured wall duration averaged over accepted updates in this epoch."
                elif key == "field_quadrature":
                    units, meaning = "native_grid_points", "Declared fixed SSS support and rotating without-replacement native complement for signed field-risk feedback."
                elif key == "field_risk" or key == "field_reference_risk" or key == "field_upper_bound":
                    units, meaning = "model_field_units_squared", "Field-ordered physical risk under the saved point/member/signed-mean contract."
                elif key.startswith("coherence_family/") or "coherence" in key or key.endswith("_loss"):
                    units, meaning = "declared_representation_units", "Sampled training coherence or loss diagnostic under frozen family units and coefficients; evaluation is recorded separately."
                elif key == "total":
                    units, meaning = "configured_scalar_units_or_null", "Optimized scalar only when defined; ConFIG parameter-direction updates have no scalar objective."
                elif key.endswith(("_grad_norm", "_direction_norm")):
                    units, meaning = "parameter_gradient_norm", "Norm in the declared trainable parameter space before the documented clipping/update stage."
                elif key == "optimizer_lr":
                    units, meaning = "optimizer_step_scale", "AdamW learning rate actually used for the accepted update."
                elif key == "action_family_products":
                    units, meaning = "family_units_times_parameter_action", "Last accepted action products of each fixed-unit family gradient with fresh ConFIG, composed and clipped gradients (positive denotes first-order descent for their negation), and the actual AdamW displacement (negative denotes first-order descent)."
                elif key == "action_constraint_product":
                    units, meaning = "normalized_constraint_units", "Dot product of the current multiplier-weighted combined field gradient and the actual AdamW displacement, including weight decay."
                elif key == "action_displacement_norm":
                    units, meaning = "parameter_space_norm", "Euclidean norm of the actual accepted AdamW parameter displacement, including weight decay."
                if self._member_dispersion_recording:
                    meaning = MEMBER_DISPERSION_COMBINED_COLUMN_MEANINGS.get(key, meaning)
                return {"name": key, "type": kind(value), "units": units, "meaning": meaning}
            if self._recording_definitions is None:
                self._recording_definitions = {
                    "version": "ordered_epoch_recording_v1",
                    "columns": [definition(k, v) for k, v in row.items()],
                    "accumulation_order": list(self._epoch_sums),
                    "loss_component_accumulation_order": self._loss_component_order,
                    "aggregation": ("finite numeric values averaged over attempted updates including consumed rejections; structured values retain the last attempt; booleans recorded as any and fraction; explicit visit and action counts are summed" if self._direct_recording else "finite values averaged in accepted update order; booleans recorded as any and fraction"),
                }
                self._recording_definitions_path.write_text(json.dumps(self._recording_definitions, indent=2) + "\n")
            else:
                columns = self._recording_definitions["columns"]
                old, new = [c["name"] for c in columns], list(row)
                added, missing = [k for k in new if k not in old], [k for k in old if k not in new]
                # JSON/dictionary order does not redefine the saved columns.
                reordered = self._recording_definitions.get("loss_component_accumulation_order", self._loss_component_order) != self._loss_component_order
                semantic = []
                for column in columns:
                    name = column["name"]
                    if name not in row:
                        continue
                    current = definition(name, row[name])
                    type_changed = column["type"] not in ("nullable", current["type"]) and current["type"] != "nullable"
                    if type_changed or any(column.get(key) != current[key] for key in ("units", "meaning")):
                        semantic.append(name)
                if added or missing or reordered or semantic or list(self._epoch_sums) != self._recording_definitions["accumulation_order"]:
                    raise ValueError(f"recording definitions incompatible: added={added}, missing={missing}, reordered={reordered}, semantic={semantic}, accumulation_order_changed={list(self._epoch_sums) != self._recording_definitions['accumulation_order']}")
                row = {k: row[k] for k in old}
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=not self._ordered_recording) + "\n")
        self._capture(row)
        self._epoch_sums.clear()
        self._epoch_counts.clear()
        self._epoch_latest.clear()
        self._epoch_booleans.clear()
        self._epoch_modes.clear()
        self._epoch_missing.clear()
        self._epoch_batch_count_seen = 0
        return row

    def _live_postfix(
        self,
        row: Mapping[str, Any],
        *,
        epoch: int,
        epoch_estimate: float,
        lr: float | None,
    ) -> dict[str, str | int]:
        postfix: dict[str, str | int] = {
            "epochs_left": max(0, self.total_epochs - epoch),
            "epoch_est": _format_duration(epoch_estimate),
        }
        for key in _LOSS_KEYS:
            value = row.get(key)
            if isinstance(value, (int, float)):
                postfix[_LOSS_LABELS[key]] = f"{float(value):.4e}"
        if lr is not None:
            postfix["lr"] = f"{float(lr):.3e}"
        return postfix

    def _complete_pending_epoch(self, *, start_next: bool = True) -> None:
        pending = self._pending_epoch_report
        if pending is None:
            return
        wall_seconds = perf_counter() - float(pending["started_at"])
        train_seconds = float(pending["train_seconds"])
        batches = int(pending["batches"])
        checkpoint_checked = bool(pending["checkpoint_checked"])
        best_saved = bool(pending["best_checkpoint_saved"])
        best_status = (
            "saved" if best_saved else "unchanged" if checkpoint_checked else "not_checked"
        )
        summary = dict(pending["summary"])
        report = {
            "epoch": int(pending["epoch"]),
            "step": int(pending["step"]),
            "train_seconds": train_seconds,
            "wall_seconds": wall_seconds,
            "batches_per_second": batches / train_seconds if train_seconds > 0.0 else 0.0,
            "best": best_status,
            **{
                key: float(summary[key])
                for key in _LOSS_KEYS
                if isinstance(summary.get(key), (int, float))
            },
        }
        # This separate append-only operational journal includes the data
        # stream wait and leaves the existing scientific history unchanged.
        timing = {
            "version": "complete_epoch_timing_v2",
            "epoch": int(pending["epoch"]),
            "step": int(pending["step"]),
            "attempted_updates": int(summary["batches"]),
            "accepted_updates": int(summary.get("accepted_actions", summary["batches"])),
            "timed_updates": batches,
            "complete_epoch_duration": bool(summary["epoch_complete"] and batches == int(summary["batches"])),
            "duration_scope": "current-process epoch span including callbacks; excludes prior-process time and offline pauses",
            "train_seconds": train_seconds,
            "wall_seconds": wall_seconds,
            "callback_and_reporting_seconds": max(0.0, wall_seconds - train_seconds),
        }
        with log_path(self.run_dir, "epoch_timing.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(timing, allow_nan=False) + "\n")
        postfix: dict[str, str] = {
            f"{_LOSS_LABELS[key]}_avg": f"{report[key]:.4e}" for key in _LOSS_KEYS if key in report
        }
        postfix.update(
            {
                "train": _format_duration(train_seconds),
                "wall": _format_duration(wall_seconds),
                "rate": f"{report['batches_per_second']:.2f}batch/s",
                "best": best_status,
            }
        )
        self.progress.set_postfix(postfix, refresh=True)
        self.progress.close()
        self.last_epoch_report = report
        self._pending_epoch_report = None

        if start_next and int(pending["step"]) < self.final_step:
            self.active_epoch = int(pending["epoch"]) + 1
            self.progress = self._new_epoch_bar(self.active_epoch, initial=0)

    def record(self, row: Mapping[str, Any], *, lr: float | None = None) -> None:
        """Update batch progress and persist one mean row at each epoch boundary."""
        # Be defensive for callers outside the built-in trainers: an epoch
        # report that was not explicitly finished is emitted as not checked
        # before the next batch starts.
        self._complete_pending_epoch()
        step = int(row["step"])
        epoch = (max(step - self.origin_step, 1) - 1) // self.steps_per_epoch + 1
        self._last_step = step
        self._last_epoch = epoch
        if epoch != self.active_epoch:
            self.progress.close()
            self.active_epoch = epoch
            self.progress = self._new_epoch_bar(epoch, initial=0)
        batch_in_epoch = (step - 1) % self.steps_per_epoch + 1
        increment = max(0, batch_in_epoch - self.progress.n)
        # Count record calls independently of tqdm; disabled bars do not advance n.
        self._epoch_observed_batches += 1
        elapsed = perf_counter() - self._epoch_started
        epoch_estimate = (
            elapsed * self._epoch_batch_count(epoch) / self._epoch_observed_batches
            if self._epoch_observed_batches
            else 0.0
        )
        self.progress.set_postfix(
            self._live_postfix(row, epoch=epoch, epoch_estimate=epoch_estimate, lr=lr),
            refresh=False,
        )
        self.progress.update(increment)
        self._accumulate_epoch(row)
        epoch_finished = batch_in_epoch == self._epoch_batch_count(epoch)
        if epoch_finished or (step == self.final_step and not self._ordered_recording):
            train_seconds = perf_counter() - self._epoch_started
            summary = self._flush_epoch(epoch=epoch, step=step)
            if (epoch == 1 or epoch % self.plot_every_epochs == 0 or step == self.final_step
                    or (self._exhaustive_scale_recording and not self.plot_path.is_file())):
                self._plot()
            self._pending_epoch_report = {
                "epoch": epoch,
                "step": step,
                "batches": self._epoch_observed_batches,
                "started_at": self._epoch_started,
                "train_seconds": train_seconds,
                "summary": summary,
                "checkpoint_checked": False,
                "best_checkpoint_saved": False,
            }

    def finish_step(
        self,
        *,
        checkpoint_checked: bool = False,
        best_checkpoint_saved: bool = False,
    ) -> None:
        """Finalize an epoch line after its optional validation/checkpoint work."""
        if self._pending_epoch_report is None:
            return
        self._pending_epoch_report["checkpoint_checked"] |= bool(checkpoint_checked)
        self._pending_epoch_report["best_checkpoint_saved"] |= bool(best_checkpoint_saved)
        if int(self._pending_epoch_report["step"]) < self.final_step:
            self._complete_pending_epoch()

    def record_validation(self, report: Mapping[str, Any] | None) -> None:
        """Persist and plot a fixed validation loss without adding training-history rows."""
        if report is None:
            return
        step = int(report["global_step"])
        row = {
            "step": step,
            "epoch": float(report["training_epoch"]),
            "validation_loss": float(report["loss"]),
            "components": dict(report.get("components", {})),
            "validation_plot_label": str(
                report.get("validation_plot_label", "Fixed validation · recorded metric")
            ),
        }
        with self.validation_history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self._capture(row)
        if (
            self._pending_epoch_report is not None
            and int(self._pending_epoch_report["step"]) == step
        ):
            self._pending_epoch_report["summary"]["validation_loss"] = row["validation_loss"]
        self._plot()

    def _plot(self) -> None:
        if not self._plot_available or not self._values:
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn(
                "matplotlib is unavailable; terminal progress and JSONL history remain enabled, "
                "but loss_history.png cannot be generated. Install the project plot extra.",
                stacklevel=2,
            )
            self._plot_available = False
            return

        plt.rcParams["svg.fonttype"] = "none"
        figure = self._build_loss_figure(plt)
        if figure is not None:
            temporary = self.plot_path.with_name(f".{self.plot_path.name}.tmp")
            figure.savefig(temporary, dpi=180, format="png")
            figure.savefig(self.plot_path.with_suffix(".pdf"))
            plt.close(figure)
            os.replace(temporary, self.plot_path)
        optimization_figure = self._build_optimization_figure(plt)
        if optimization_figure is not None:
            temporary = self.optimization_plot_path.with_name(
                f".{self.optimization_plot_path.name}.tmp"
            )
            optimization_figure.savefig(temporary, dpi=180, format="png")
            optimization_figure.savefig(self.optimization_plot_path.with_suffix(".pdf"))
            plt.close(optimization_figure)
            os.replace(temporary, self.optimization_plot_path)
        from .coherence_history_plotting import render_coherence_history

        render_coherence_history(self.run_dir, description=self.description, pyplot=plt)
        from .fidelity_history_plotting import render_fidelity_history

        render_fidelity_history(self.run_dir, pyplot=plt)
        from .training_score_components import render_score_component_history

        render_score_component_history(self.run_dir, pyplot=plt)

    def _shown_loss_series(self, key: str) -> tuple[list[float], list[float]]:
        values = self._values[key]
        steps = self._steps[key]
        return self._epoch_coordinates(steps), values

    def _stage_label(self) -> str:
        stage = self.description.partition(":")[0].replace("_", " ").strip()
        labels = {
            "base": "Base training",
            "base training": "Base training",
            "post": "Post-training",
            "post training": "Post-training",
            "physics post": "Physics post-training",
            "physics post training": "Physics post-training",
        }
        return labels.get(stage, stage.title() or "Training")

    def _build_loss_figure(self, plt):
        """Build a non-redundant small-multiples view of scalar objectives."""
        loss_keys = (
            (*self._loss_component_order, "validation_loss")
            if self._ordered_base_recording else _LOSS_KEYS
        )
        available = [key for key in loss_keys if self._values.get(key)]
        if not available:
            return None
        individual_rows = math.ceil(len(available) / 2)
        epoch_max = max(
            (
                max(self._epoch_coordinates(self._steps[key]))
                for key in available
                if self._steps.get(key)
            ),
            default=1.0,
        )
        figure = plt.figure(
            figsize=(12.4, 3.0 + 2.55 * individual_rows),
            constrained_layout=True,
            facecolor="white",
        )
        grid = figure.add_gridspec(
            individual_rows + 1,
            2,
            # Reserve visible breathing room between the figure heading and
            # the first row's left-aligned panel titles.
            height_ratios=(0.34, *([1.0] * individual_rows)),
        )
        has_direction = "direction" in self._coherence_semantics
        direction_only = self._coherence_semantics == {"direction"}
        title_axis = figure.add_subplot(grid[0, :])
        title_axis.set_axis_off()
        title_axis.text(
            0.5,
            0.64,
            f"{self._stage_label()} {'diagnostics' if has_direction else 'objectives'}",
            ha="center",
            va="center",
            color=_TEXT_COLOR,
            fontsize=14,
            fontweight="medium",
        )
        title_axis.text(
            0.5,
            0.08,
            "Independent y axes · heights are not additive or a measure of gradient/update influence",
            ha="center",
            va="bottom",
            color=_MUTED_TEXT_COLOR,
            fontsize=8.3,
        )
        post_training = (
            self.description.partition(":")[0].replace("_", " ").strip().lower() == "post training"
        )
        for index, key in enumerate(available):
            row = 1 + index // 2
            column = index % 2
            grid_cell = (
                grid[row, :]
                if index == len(available) - 1 and len(available) % 2
                else grid[row, column]
            )
            axis = figure.add_subplot(grid_cell)
            shown_epochs, shown_values = self._shown_loss_series(key)
            plot_recorded_trend(axis, shown_epochs, shown_values, color=_LOSS_COLORS[key])
            axis.set_xlabel(
                "Training epoch"
                + (
                    f" · dotted: freeze at epoch {self._calibration_freeze_epoch:g}"
                    if self._calibration_freeze_epoch is not None
                    and epoch_max >= self._calibration_freeze_epoch
                    else ""
                ),
                labelpad=3,
            )
            axis.set_ylabel("Objective value", labelpad=3)
            if key == "validation_loss":
                title = "Fixed validation objective"
            elif key == "coherence_loss" and has_direction:
                title = (
                    "Coherence reporting sum"
                    if direction_only
                    else "Coherence values · includes reporting sums"
                )
                axis.set_ylabel("Recorded value", labelpad=3)
            elif key == "data_loss" and self._data_semantics == {"paired"}:
                title = "Sampled TRAIN paired-endpoint data diagnostic"
                axis.set_ylabel("Recorded value", labelpad=3)
            elif post_training and key == "total" and has_direction:
                title = "Combined reporting value · not an optimized scalar"
                axis.set_ylabel("Recorded value", labelpad=3)
            elif post_training and key == "total":
                title = "Weighted combined objective"
            elif post_training and key == "data_loss":
                title = "Data objective · pre-update weight"
            elif post_training and key == "coherence_loss":
                title = "Coherence objective · family-weighted"
            else:
                title = _PLOT_LABELS[key]
            if key == "autoencoder_mse" and "latent_flow_mse" in loss_keys:
                title = "Frozen codec reconstruction MSE (diagnostic)"
            axis.set_title(
                title,
                loc="left",
                color=_TEXT_COLOR,
                fontsize=11.2,
                fontweight="medium",
                pad=7,
            )
            style_loss_axis(axis, shown_values, x_max=epoch_max)
            mark_calibration_freeze(axis, self._calibration_freeze_epoch, x_max=epoch_max)
            if len(shown_values) >= 8:
                axis.legend(loc="best", frameon=False, fontsize=7)
            if key == "validation_loss":
                axis.text(
                    1.0,
                    1.015,
                    self._validation_plot_label,
                    transform=axis.transAxes,
                    ha="right",
                    va="bottom",
                    color=_MUTED_TEXT_COLOR,
                    fontsize=8.1,
                )
        return figure

    def _build_optimization_figure(self, plt):
        """Plot gradient magnitudes and alignment separately from objective losses."""
        norm_keys = [
            key
            for key in ("data_grad_norm", "coherence_grad_norm", "combined_grad_norm")
            if self._values.get(key)
        ]
        cosine_available = bool(self._values.get("gradient_cosine"))
        conflict_available = bool(self._values.get("gradient_conflict_fraction"))
        if not (norm_keys or cosine_available or conflict_available):
            return None
        epoch_max = max(
            (
                max(self._epoch_coordinates(self._steps[key]))
                for key in _OPTIMIZATION_KEYS
                if self._steps.get(key)
            ),
            default=1.0,
        )
        figure = plt.figure(figsize=(12.4, 6.8), constrained_layout=True, facecolor="white")
        grid = figure.add_gridspec(2, 2, height_ratios=(1.15, 1.0))
        norm_axis = figure.add_subplot(grid[0, :])
        cosine_axis = figure.add_subplot(grid[1, 0])
        conflict_axis = figure.add_subplot(grid[1, 1])
        figure.suptitle(
            "Optimization diagnostics", color=_TEXT_COLOR, fontsize=14, fontweight="medium"
        )
        labels = {
            "data_grad_norm": "Data objective",
            "coherence_grad_norm": "Coherence objective",
            "combined_grad_norm": "Combined update",
        }
        norm_values: list[float] = []
        for key in norm_keys:
            epochs, values = self._shown_loss_series(key)
            norm_values.extend(values)
            norm_axis.plot(
                epochs,
                values,
                color=_OPTIMIZATION_COLORS[key],
                linewidth=1.6,
                label=labels[key],
            )
        norm_axis.set_title(
            "Gradient norms · epoch means", loc="left", color=_TEXT_COLOR, fontsize=11.2
        )
        norm_axis.set_ylabel("Gradient norm")
        norm_axis.set_xlabel("Training epoch")
        style_history_axis(norm_axis, norm_values, x_max=epoch_max)
        if norm_axis.lines:
            norm_axis.legend(
                loc="upper right", frameon=False, ncol=len(norm_axis.lines), fontsize=8.4
            )

        if cosine_available:
            epochs, values = self._shown_loss_series("gradient_cosine")
            cosine_axis.plot(
                epochs,
                values,
                color=_OPTIMIZATION_COLORS["gradient_cosine"],
                linewidth=1.5,
            )
            cosine_axis.axhline(0.0, color="#667085", linewidth=0.85, linestyle="--", zorder=0)
            style_history_axis(cosine_axis, values, x_max=epoch_max)
            cosine_axis.set_yscale("linear")
            cosine_axis.set_ylim(-1.0, 1.0)
            cosine_axis.set_title(
                "Data / coherence gradient cosine", loc="left", color=_TEXT_COLOR, fontsize=10.6
            )
            cosine_axis.set_ylabel("Mean cosine")
            cosine_axis.set_xlabel("Training epoch")
        else:
            cosine_axis.set_visible(False)

        if conflict_available:
            from matplotlib.ticker import PercentFormatter

            epochs, values = self._shown_loss_series("gradient_conflict_fraction")
            conflict_axis.plot(
                epochs,
                values,
                color=_OPTIMIZATION_COLORS["gradient_conflict_fraction"],
                linewidth=1.5,
            )
            style_history_axis(conflict_axis, values, x_max=epoch_max)
            conflict_axis.set_yscale("linear")
            conflict_axis.set_ylim(0.0, 1.0)
            conflict_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
            conflict_axis.set_title(
                "Gradient conflict frequency", loc="left", color=_TEXT_COLOR, fontsize=10.6
            )
            conflict_axis.set_ylabel("Updates with conflict")
            conflict_axis.set_xlabel("Training epoch")
        else:
            conflict_axis.set_visible(False)
        return figure

    def close(
        self,
        *,
        checkpoint_checked: bool = False,
        best_checkpoint_saved: bool = False,
    ) -> None:
        """Write the latest figure and leave a completed terminal progress line."""
        if self._epoch_batch_count_seen and not self._ordered_recording:
            assert self._last_epoch is not None and self._last_step is not None
            summary = self._flush_epoch(epoch=self._last_epoch, step=self._last_step)
            self._pending_epoch_report = {
                "epoch": self._last_epoch,
                "step": self._last_step,
                "batches": self._epoch_observed_batches,
                "started_at": self._epoch_started,
                "train_seconds": perf_counter() - self._epoch_started,
                "summary": summary,
                "checkpoint_checked": False,
                "best_checkpoint_saved": False,
            }
        if self._pending_epoch_report is not None:
            self._pending_epoch_report["checkpoint_checked"] |= bool(checkpoint_checked)
            self._pending_epoch_report["best_checkpoint_saved"] |= bool(best_checkpoint_saved)
        self._plot()
        if self._pending_epoch_report is not None:
            self._complete_pending_epoch(start_next=False)
        else:
            self.progress.close()
