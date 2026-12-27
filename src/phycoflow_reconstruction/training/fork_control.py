"""Create independently recorded child runs from exact parent checkpoints."""

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

import torch
import yaml

from ..config import validate_config
from ..run_logs import history_paths
from .internal_calibration import InternalCalibration
from .monitoring import EXHAUSTIVE_SCALE_RECORDING_COLUMNS
from .run_store import RunStore, config_digest, file_sha256, load_project_checkpoint
from .update_budget import resolve_external_policy_settings

SCALE_FORK_TRANSITION = "scale_additive_estimator_v1"
FIDELITY_MARGIN_FORK_TRANSITION = "paired_source_control_allowance_v1"


def _record_history_prefix(path, completed_step, *, cursor_key="step", copy_to=None):
    """Bind the exact log bytes through a checkpoint, without reading later rows."""
    digest = hashlib.sha256()
    count = byte_count = 0
    last_step = None
    with path.open("rb") as stream:
        for line in stream:
            step = json.loads(line)[cursor_key]
            if type(step) is not int or (last_step is not None and step < last_step):
                raise ValueError(f"invalid parent journal cursor in {path}")
            if step > completed_step:
                break
            digest.update(line)
            count += 1
            byte_count += len(line)
            last_step = step
            if copy_to is not None:
                copy_to.write(line)
    return {"sha256": digest.hexdigest(), "byte_count": byte_count,
            "rows": count, "last_step": last_step}


def create_scale_fork(
    case_dir: str | Path,
    parent_run: str | Path,
    *,
    parent_checkpoint: str | Path,
    parent_checkpoint_sha256: str,
    experiment_name: str,
    start_epoch: int,
    end_epoch: int,
    device: str | None = None,
    scale_additive_mode: str = "exhaustive",
) -> Path:
    """Initialize a Scale estimator child with the parent's absolute epoch clock."""
    return _create_absolute_fork(
        case_dir, parent_run, parent_checkpoint=parent_checkpoint,
        parent_checkpoint_sha256=parent_checkpoint_sha256, experiment_name=experiment_name,
        start_epoch=start_epoch, end_epoch=end_epoch, device=device,
        scale_additive_mode=scale_additive_mode,
    )


def create_fidelity_margin_fork(
    case_dir: str | Path,
    parent_run: str | Path,
    *,
    parent_checkpoint: str | Path,
    parent_checkpoint_sha256: str,
    experiment_name: str,
    start_epoch: int,
    end_epoch: int,
    control_allowance_fraction: float,
    field_control_allowance_fractions: dict[str, float] | None = None,
    device: str | None = None,
) -> Path:
    """Give paired PI a stricter control setpoint while preserving the full recovery state."""
    if (isinstance(control_allowance_fraction, bool)
            or not isinstance(control_allowance_fraction, (int, float))
            or not 0.0 < control_allowance_fraction < 1.0):
        raise ValueError("fidelity-margin fork requires a control allowance fraction in (0, 1)")
    return _create_absolute_fork(
        case_dir, parent_run, parent_checkpoint=parent_checkpoint,
        parent_checkpoint_sha256=parent_checkpoint_sha256, experiment_name=experiment_name,
        start_epoch=start_epoch, end_epoch=end_epoch, device=device,
        scale_additive_mode="sampled", control_allowance_fraction=control_allowance_fraction,
        field_control_allowance_fractions=field_control_allowance_fractions,
    )


def _create_absolute_fork(
    case_dir, parent_run, *, parent_checkpoint, parent_checkpoint_sha256,
    experiment_name, start_epoch, end_epoch, device, scale_additive_mode,
    control_allowance_fraction=None, field_control_allowance_fractions=None,
):
    """Create a public-trainer child with the parent's absolute epoch clock.

    The supplied SHA binds the literal rolling checkpoint. Derive the child's
    settings from the parent's resolved config and carry the complete recovery
    payload. The child's epoch journal starts with a byte-identical historical
    prefix. Action journals start after the fork cursor.
    """
    if type(start_epoch) is not int or type(end_epoch) is not int or not 0 < start_epoch < end_epoch:
        raise ValueError("Scale fork requires a positive starting epoch and a greater absolute end epoch")
    output_name = Path(experiment_name)
    if not output_name.parts or output_name.is_absolute() or ".." in output_name.parts:
        raise ValueError("Scale fork experiment_name must be a relative path below case runs")
    if scale_additive_mode not in ("sampled", "exhaustive"):
        raise ValueError("scale_additive_mode must be sampled or exhaustive")
    parent = Path(parent_run).resolve(strict=True)
    checkpoint_path = Path(parent_checkpoint).resolve(strict=True)
    if checkpoint_path.parent != parent / "checkpoints":
        raise ValueError("Scale fork checkpoint must belong to the declared parent run")
    if file_sha256(checkpoint_path) != parent_checkpoint_sha256:
        raise ValueError("Scale fork parent checkpoint SHA-256 differs")
    checkpoint = load_project_checkpoint(checkpoint_path)
    manifest = json.loads((parent / "run_manifest.json").read_text())
    config = yaml.safe_load((parent / "resolved_config.yaml").read_text())
    parent_config_digest = config_digest(config)
    if checkpoint.get("config_sha256") != parent_config_digest or manifest.get("config_sha256") != parent_config_digest:
        raise ValueError("Scale fork parent checkpoint does not bind the parent's saved config")
    parent_fork = checkpoint.get("fork_origin")
    if parent_fork != manifest.get("fork_origin"):
        raise ValueError("absolute-clock fork parent manifest and checkpoint lineage differ")
    if parent_fork and (not field_control_allowance_fractions
                        or parent_fork.get("scientific_transition") != FIDELITY_MARGIN_FORK_TRANSITION):
        raise ValueError("Scale fork requires an original run with absolute epoch recording")
    scalable = config.get("coherence", {}).get("scalable_anchored_coherence", {})
    if (config.get("stage") != "post_training" or not scalable.get("enabled")
            or scalable.get("scale_objective", "composite") != "composite"
            or scalable.get("scale_additive_mode", "sampled") != "sampled"
            or not config.get("evaluation", {}).get("external_assessment")):
        raise ValueError("Scale fork requires the sampled composite scalable post-training profile with external assessment")
    steps_per_epoch = manifest.get("steps_per_epoch")
    if type(steps_per_epoch) is not int or steps_per_epoch < 1:
        raise ValueError("Scale fork parent does not record its reporting clock")
    origin = start_epoch * steps_per_epoch
    runtime_state = checkpoint["scalable_runtime"]
    if (checkpoint["global_step"] != origin or runtime_state["step"] != origin
            or checkpoint["external_policy"]["completed_updates"] != origin):
        raise ValueError("Scale fork starting epoch does not match the parent recovery cursors")
    monitor = checkpoint["training_monitor"]
    calibration = InternalCalibration.from_state_dict(runtime_state["calibration"])
    if (monitor["version"] != "ordered_monitor_state_v1" or monitor["step"] != origin
            or monitor["batch_count"] != 0 or calibration.coefficients is None):
        raise ValueError("Scale fork requires frozen calibration and a complete parent reporting epoch")

    parent_recording = parent / "logs/recording_definitions.json"
    definitions = json.loads(parent_recording.read_text())
    if definitions.get("version") != "ordered_epoch_recording_v1":
        raise ValueError("Scale fork requires the parent's ordered recording definitions")
    parent_history, = history_paths(parent, "history.jsonl")
    config["output"]["experiment_name"] = experiment_name
    config["optimization"]["epochs"] = end_epoch
    if device is not None:
        config.setdefault("runtime", {})["device"] = device
    if control_allowance_fraction is not None:
        settings = config["optimization"]["multitask"]["external_policy"]
        policy_state = checkpoint["external_policy"]
        lagrangian = settings.get("lagrangian", {})
        parent_settings = resolve_external_policy_settings(config, steps_per_epoch=steps_per_epoch)
        if (lagrangian.get("control_reference") != "paired_source"
                or parent_settings != policy_state.get("settings")):
            raise ValueError("fidelity-margin fork requires the original paired SOURCE controller state")
        if field_control_allowance_fractions:
            if (lagrangian.get("control_allowance_fraction") != control_allowance_fraction
                    or "field_control_allowance_fractions" in lagrangian):
                raise ValueError("field-margin fork requires an existing unchanged global control fraction")
            lagrangian["field_control_allowance_fractions"] = deepcopy(field_control_allowance_fractions)
        elif "control_allowance_fraction" in lagrangian:
            raise ValueError("the parent already uses a global control fraction")
        lagrangian["control_allowance_fraction"] = control_allowance_fraction
        policy_state["settings"] = resolve_external_policy_settings(config, steps_per_epoch=steps_per_epoch)
        milestones = config["checkpointing"].setdefault("epochs", [])
        if end_epoch not in milestones:
            milestones.append(end_epoch)
    if scale_additive_mode == "exhaustive":
        scalable["scale_additive_mode"] = scale_additive_mode
        runtime_state["scale_additive_mode"] = scale_additive_mode
        definitions["columns"].extend(
            {"name": key, **definition} for key, definition in EXHAUSTIVE_SCALE_RECORDING_COLUMNS.items()
        )
        definitions["accumulation_order"].extend(EXHAUSTIVE_SCALE_RECORDING_COLUMNS)
    validate_config(config)

    store = RunStore.create(case_dir, experiment_name, config, parent_run=str(parent))
    try:
        shutil.copytree(parent / "artifacts", store.run_dir / "artifacts", dirs_exist_ok=True)
        child_recording = store.run_dir / "logs/recording_definitions.json"
        if scale_additive_mode == "exhaustive":
            child_recording.write_text(json.dumps(definitions, indent=2) + "\n")
        else:
            shutil.copy2(parent_recording, child_recording)

        with (store.run_dir / "logs/history.jsonl").open("xb") as child_history:
            prefix = _record_history_prefix(parent_history, origin, copy_to=child_history)
        if (prefix["rows"], prefix["last_step"]) != (start_epoch, origin):
            raise ValueError("Scale fork parent epoch history is incomplete through the checkpoint")
        histories = {str(parent_history.relative_to(parent)): prefix}
        for name in (
            "validation_history", "epoch_timing", "checkpoint_timing", "epoch_calibrated_pi_updates",
            "scalable_updates", "score_components", "training_coupling", "lr_warmup_updates",
        ):
            for path in history_paths(parent, f"{name}.jsonl"):
                histories[str(path.relative_to(parent))] = _record_history_prefix(
                    path, origin, cursor_key="global_step" if name == "checkpoint_timing" else "step",
                )
        receipt = store.write_json("artifacts/parent_history_prefixes.json", {
            "parent_run": str(parent), "through_step": origin, "through_epoch": start_epoch,
            "parent_recording_definitions_sha256": file_sha256(parent_recording),
            "child_recording_definitions_sha256": file_sha256(child_recording),
            "histories": histories,
        })
        fork_origin = {
            "scientific_transition": SCALE_FORK_TRANSITION,
            "parent_run": str(parent),
            "parent_checkpoint": str(checkpoint_path),
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "parent_config_sha256": parent_config_digest,
            "child_config_sha256": store.config_hash,
            "parent_history_prefixes_sha256": file_sha256(receipt),
            "absolute_step": origin,
            "absolute_epoch": start_epoch,
            "absolute_end_epoch": end_epoch,
            "scale_additive_mode": scale_additive_mode,
        }
        if control_allowance_fraction is not None:
            fork_origin["scientific_transition"] = FIDELITY_MARGIN_FORK_TRANSITION
            fork_origin["control_allowance_fraction"] = control_allowance_fraction
            if field_control_allowance_fractions:
                fork_origin["field_control_allowance_fractions"] = deepcopy(field_control_allowance_fractions)
        checkpoint["config_sha256"] = store.config_hash
        checkpoint["fork_origin"] = fork_origin
        store.update_manifest(
            **{name: manifest[name] for name in (
                "coherence_calibration_sha256", "coherence_family_state_sha256s",
                "common_core_receipt_sha256", "source_hashes",
            ) if name in manifest},
            fork_origin=fork_origin,
            steps_per_epoch=steps_per_epoch,
            last_checkpoint_step=origin,
            last_checkpoint_epoch=start_epoch,
        )
        store.save_checkpoint("last", checkpoint)
        store.set_status("fork_initialized", global_step=origin, reporting_epoch=start_epoch,
                         absolute_reporting_epoch=start_epoch, steps_per_epoch=steps_per_epoch)
    except Exception as error:
        store.set_status("fork_initialization_failed", error=str(error))
        raise
    return store.run_dir


def _science(config):
    config = deepcopy(config)
    config.pop('output', None)
    config.get('runtime', {}).pop('device', None)
    return config


def create_control_fork(case_dir, config, parent_run, *, parent_checkpoint_sha256):
    """Create a new identical-science empty-log continuation."""
    return _create_fork(case_dir, config, parent_run, parent_checkpoint_sha256=parent_checkpoint_sha256, quadrature=False)


def create_fidelity_quadrature_fork(case_dir, config, parent_run, *, parent_checkpoint_sha256):
    """Create the one explicitly admitted fixed-SSS/rotating-complement candidate."""
    return _create_fork(case_dir, config, parent_run, parent_checkpoint_sha256=parent_checkpoint_sha256, quadrature=True)


def _create_fork(case_dir, config, parent_run, *, parent_checkpoint_sha256, quadrature):
    parent = Path(parent_run).resolve(strict=True)
    old = yaml.safe_load((parent/'resolved_config.yaml').read_text())
    current = _science(config)
    if quadrature:
        budget = current.get('optimization', {}).get('multitask', {}).get('fidelity_budget', {})
        if budget.pop('rotating_complement', None) != {'points': 512, 'seed': 20261125}:
            raise ValueError('candidate requires the reviewed 512-point rotating complement')
    if _science(old) != current:
        raise ValueError('fork requires identical science except the explicitly admitted field quadrature')
    checkpoint_path = parent/'checkpoints/epoch_500.pt'
    if file_sha256(checkpoint_path) != parent_checkpoint_sha256:
        raise ValueError('parent checkpoint changed')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    origin = int(checkpoint['global_step'])
    if origin != 6000 or checkpoint['external_policy']['completed_updates'] != origin or checkpoint['scalable_runtime']['step'] != origin:
        raise ValueError('parent checkpoint is not the expected action-6000 state')
    if checkpoint['training_monitor']['step'] != origin or checkpoint['training_monitor']['batch_count'] != 0:
        raise ValueError('parent is not on an ordered recording epoch boundary')
    parent_manifest = json.loads((parent/'run_manifest.json').read_text())
    store = RunStore.create(case_dir, config['output']['experiment_name'], config, parent_run=str(parent))
    shutil.copytree(parent/'artifacts', store.run_dir/'artifacts', dirs_exist_ok=True)
    for name in ('coherence_calibration_sha256', 'coherence_family_state_sha256s', 'common_core_receipt_sha256',
                 'native_prefit_sha256', 'sss_spatial_support', 'increment_sha256'):
        if name in parent_manifest:
            store.update_manifest(**{name:parent_manifest[name]})
    # Legacy parents bound the calibration only in the pinned checkpoint.
    if 'increment_sha256' not in parent_manifest and 'increment_sha256' in checkpoint['scalable_runtime']:
        store.update_manifest(increment_sha256=checkpoint['scalable_runtime']['increment_sha256'])
    checkpoint['config_sha256'] = store.config_hash
    checkpoint['fork_origin'] = {'parent_run':str(parent), 'parent_checkpoint_sha256':parent_checkpoint_sha256, 'absolute_step':origin}
    if quadrature:
        checkpoint['fork_origin']['scientific_transition'] = 'rotating_complement_field_quadrature_512_v1'
    store.save_checkpoint('last', checkpoint)
    store.update_manifest(fork_origin=checkpoint['fork_origin'])
    store.set_status('fork_initialized', global_step=origin, reporting_epoch=0, absolute_reporting_epoch=origin/12)
    return store.run_dir
