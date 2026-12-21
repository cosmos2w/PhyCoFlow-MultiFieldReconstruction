"""The public trainer must recover an exhaustive child from its saved state."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from helpers.coherence import _base_config, _post_config, _write_fixture
from helpers.pointcloud import _small_core_config

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.training.base_training import run_base_training
from phycoflow_reconstruction.training.fork_control import (
    create_fidelity_margin_fork,
    create_scale_fork,
)
from phycoflow_reconstruction.training.monitoring import EXHAUSTIVE_SCALE_RECORDING_COLUMNS
from phycoflow_reconstruction.training.post_training import run_post_training
from phycoflow_reconstruction.training.run_store import file_sha256, load_project_checkpoint
from scripts.posttraining.qualify_car_round2_resume import (
    differences,
    rows,
    scientific_checkpoint_view,
    scientific_history_view,
)

START_EPOCH = 10
END_EPOCH = 12
STEPS_PER_EPOCH = 2
START_STEP = START_EPOCH * STEPS_PER_EPOCH
PAUSE_STEP = START_STEP + STEPS_PER_EPOCH + 1


def _make_parent(root, case, architecture):
    path = root / "fixture.h5"
    _write_fixture(path)
    base = _base_config(path)
    base["dataset"].update(coordinate_dim=2)
    base["runtime"]["progress"] = False
    if architecture == "senseiver":
        base["model"] = {"name": "senseiver", "width": 8, "num_latents": 4, "heads": 2, "depth": 1}
    else:
        model = _small_core_config(2)
        model.pop("model_name")
        model.pop("coord_dim")
        base["model"] = {**model, "name": "gl_rbf_cq", "query_points": 16, "model_ema_enabled": True}
    source = run_base_training(base, case_dir=case)
    parent = _post_config(path, source)
    parent.update(inherit_base_config=False, model=base["model"])
    parent["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    parent["optimization"].update(epochs=START_EPOCH + 1, steps_per_epoch=STEPS_PER_EPOCH, sampling="full_pass")
    parent["coherence"]["families"] = {}
    parent = deep_merge(parent, load_config("configs/defaults/field_constrained_sss.yaml"))
    if architecture == "gl_rbf_cq":
        parent["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"] = "joint_selected_family_field"
    parent["optimization"]["multitask"]["fidelity_budget"].update(calibration_batches=1, calibration_draws=2)
    parent["coherence"]["compute_budget"].update(point_count=16, batch_size=2)
    parent["coherence"]["families"]["multiscale_spectrum"]["bands"]["count"] = 1
    parent["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    parent["coherence"]["families"]["topology"]["persistence"]["projections"] = 4
    parent["evaluation"].update(query_points=16, external_assessment=True, preview={"enabled": False})
    parent["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    parent["checkpointing"] = {"every_epochs": 10, "selection_metric": "reconstruction_mse"}
    parent["runtime"].update(progress=False, strict_algorithms=True)
    parent["output"]["experiment_name"] = "Sampled_Scale_Parent"
    run = run_post_training(parent, case_dir=case, max_steps=START_STEP)
    shutil.copy2(run / "checkpoints/last.pt", run / "checkpoints/epoch_010_rolling.pt")
    run_post_training(load_config(run / "resolved_config.yaml"), case_dir=case, resume=run)
    return run


def _worker(root, phase, architecture):
    # Every invocation imports and reconstructs the trainer from scratch.
    torch.set_num_threads(2)
    case = root / "case"
    case.mkdir(exist_ok=True)
    if phase == "parent":
        run = _make_parent(root, case, architecture)
    elif phase in ("uninterrupted", "pause"):
        parent = Path((root / "parent.path").read_text())
        checkpoint = parent / "checkpoints/epoch_010_rolling.pt"
        run = create_scale_fork(
            case, parent, parent_checkpoint=checkpoint,
            parent_checkpoint_sha256=file_sha256(checkpoint),
            experiment_name=("Exhaustive_Scale_Uninterrupted" if phase == "uninterrupted"
                             else "Exhaustive_Scale_Paused_And_Resumed"),
            start_epoch=START_EPOCH, end_epoch=END_EPOCH, device="cpu",
        )
        if phase == "pause":
            shutil.copy2(run / "checkpoints/last.pt", root / "initial_child.pt")
        run_post_training(
            load_config(run / "resolved_config.yaml"), case_dir=case, resume=run,
            budget_stop_requested=(lambda step, _: step == PAUSE_STEP) if phase == "pause" else None,
            capture_score_components=True,
        )
    else:
        run = Path((root / "pause.path").read_text())
        # Key order in a supplied config must leave the saved append order in charge.
        sorted_config = yaml.safe_load(yaml.safe_dump(load_config(run / "resolved_config.yaml"), sort_keys=True))
        run_post_training(sorted_config, case_dir=case, resume=run, capture_score_components=True)
    (root / f"{phase}.path").write_text(str(run))


def _launch_worker(root, phase, architecture):
    repo = Path(__file__).resolve().parents[1]
    pythonpath = os.pathsep.join((str(repo), str(repo / "src"), os.environ.get("PYTHONPATH", "")))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=pythonpath)
    proc = subprocess.run(
        [sys.executable, __file__, str(root), phase, architecture],
        cwd=repo, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return Path((root / f"{phase}.path").read_text())


@pytest.mark.parametrize("architecture", ["senseiver", "gl_rbf_cq"])
def test_exhaustive_scale_fork_reloads_and_appends_in_fresh_trainer_process(tmp_path, architecture):
    pytest.importorskip("cooper")
    pytest.importorskip("torchjd")
    pytest.importorskip("gudhi")

    def launch(phase):
        return _launch_worker(tmp_path, phase, architecture)

    parent = launch("parent")
    parent_checkpoint = parent / "checkpoints/epoch_010_rolling.pt"
    history = "logs/history.jsonl"
    definitions = "logs/recording_definitions.json"
    inherited_paths = [history, definitions, "resolved_config.yaml", "checkpoints/epoch_010_rolling.pt", "checkpoints/last.pt"]
    before = {name: file_sha256(parent / name) for name in inherited_paths}
    continuous = launch("uninterrupted")
    paused = launch("pause")
    prefix = {name: (paused / name).read_bytes() for name in (history, definitions, "resolved_config.yaml")}
    paused_state = load_project_checkpoint(paused / "checkpoints/last.pt")
    assert paused_state["global_step"] == PAUSE_STEP
    assert paused_state["training_monitor"]["batch_count"] == 1
    assert set(EXHAUSTIVE_SCALE_RECORDING_COLUMNS) <= paused_state["training_monitor"]["sums"].keys()
    launch("resume")

    assert {name: file_sha256(parent / name) for name in inherited_paths} == before
    assert (paused / history).read_bytes().startswith(prefix[history])
    for name in (definitions, "resolved_config.yaml"):
        assert (paused / name).read_bytes() == prefix[name]
    child = load_project_checkpoint(tmp_path / "initial_child.pt")
    lineage = child.pop("fork_origin")
    assert lineage["parent_checkpoint_sha256"] == before["checkpoints/epoch_010_rolling.pt"]
    assert lineage["child_config_sha256"] == child["config_sha256"]
    assert lineage["absolute_step"] == START_STEP
    child.pop("config_sha256")
    assert child["scalable_runtime"].pop("scale_additive_mode") == "exhaustive"
    original = load_project_checkpoint(parent_checkpoint)
    original.pop("config_sha256")
    if architecture == "gl_rbf_cq":
        assert original["training_aux_state"]["model_ema"]["num_updates"] > START_STEP
    assert not differences(child, original, atol=0, rtol=0)

    state = []
    for run in (continuous, paused):
        final = scientific_checkpoint_view(load_project_checkpoint(run / "checkpoints/last.pt"))
        final.pop("fork_origin")
        assert final["global_step"] == END_EPOCH * STEPS_PER_EPOCH
        state.append(final)
    assert not differences(*state, atol=0, rtol=0)

    parent_definitions = json.loads((parent / definitions).read_text())
    child_definitions = json.loads(prefix[definitions])
    extra = list(EXHAUSTIVE_SCALE_RECORDING_COLUMNS)
    assert child_definitions["columns"][:-len(extra)] == parent_definitions["columns"]
    assert child_definitions["accumulation_order"] == parent_definitions["accumulation_order"] + extra
    assert child_definitions["loss_component_accumulation_order"] == parent_definitions["loss_component_accumulation_order"]
    parent_prefix = b"".join((parent / history).read_bytes().splitlines(keepends=True)[:START_EPOCH])
    assert (paused / history).read_bytes().startswith(parent_prefix)
    resumed_history = rows(paused / history)
    assert [row["epoch"] for row in resumed_history] == list(range(1, END_EPOCH + 1))
    for row in resumed_history[START_EPOCH:]:
        assert list(row) == [column["name"] for column in child_definitions["columns"]]
        assert [row[name] for name in extra] == [8, 4]
    assert not differences(
        scientific_history_view(rows(continuous / history), child_definitions),
        scientific_history_view(resumed_history, child_definitions), atol=0, rtol=0,
    )
    for name in ("metrics/training_coupling.jsonl", "logs/scalable_updates.jsonl",
                 "logs/epoch_calibrated_pi_updates.jsonl", "logs/score_components.jsonl"):
        left, right = rows(continuous / name), rows(paused / name)
        assert [row["step"] for row in right] == list(range(START_STEP + 1, END_EPOCH * STEPS_PER_EPOCH + 1))
        assert not differences(left, right, atol=0, rtol=0), name
    for run in (continuous, paused):
        for name in ("loss_history.png", "loss_history.pdf"):
            assert (run / "logs" / name).stat().st_size > 0


def test_fidelity_margin_fork_preserves_derived_pi_clock_and_resume_state(tmp_path):
    pytest.importorskip("cooper")
    pytest.importorskip("torchjd")
    pytest.importorskip("gudhi")
    parent = _launch_worker(tmp_path, "parent", "senseiver")
    checkpoint = parent / "checkpoints/epoch_010_rolling.pt"
    checkpoint_hash = file_sha256(checkpoint)
    history = (parent / "logs/history.jsonl").read_bytes()
    config = load_config(parent / "resolved_config.yaml")
    lagrangian = config["optimization"]["multitask"]["external_policy"]["lagrangian"]
    assert "steps_per_epoch" not in lagrangian["epoch_calibrated_pi"]
    assert "epochs" not in config["checkpointing"]

    child = create_fidelity_margin_fork(
        tmp_path / "case", parent, parent_checkpoint=checkpoint,
        parent_checkpoint_sha256=checkpoint_hash, experiment_name="Paired_Fidelity_Margin",
        start_epoch=START_EPOCH, end_epoch=END_EPOCH, device="cpu",
        control_allowance_fraction=0.75, field_control_allowance_fractions={"u": 0.50},
    )
    original = load_project_checkpoint(checkpoint)
    fork_state = load_project_checkpoint(child / "checkpoints/last.pt")
    child_policy = fork_state["external_policy"]
    new_lagrangian = child_policy["settings"]["lagrangian"]
    assert new_lagrangian["epoch_calibrated_pi"]["steps_per_epoch"] == STEPS_PER_EPOCH
    assert new_lagrangian["field_control_allowance_fractions"] == {"u": 0.50}
    for key in ("model", "optimizer", "rng_state"):
        assert not differences(original[key], fork_state[key], atol=0, rtol=0)
    for key in ("reference", "multipliers", "epoch_calibrated_pi", "completed_updates"):
        assert not differences(original["external_policy"][key], child_policy[key], atol=0, rtol=0)

    (tmp_path / "pause.path").write_text(str(child))
    assert _launch_worker(tmp_path, "resume", "senseiver") == child
    final = load_project_checkpoint(child / "checkpoints/last.pt")
    assert final["global_step"] == END_EPOCH * STEPS_PER_EPOCH
    assert final["external_policy"]["completed_updates"] == final["global_step"]
    assert final["external_policy"]["settings"] == child_policy["settings"]
    assert [row["step"] for row in rows(child / "logs/epoch_calibrated_pi_updates.jsonl")] == list(
        range(START_STEP + 1, final["global_step"] + 1)
    )
    assert (child / "checkpoints/epoch_012.pt").is_file()
    history_prefix = b"".join(history.splitlines(keepends=True)[:START_EPOCH])
    assert (child / "logs/history.jsonl").read_bytes().startswith(history_prefix)
    assert [row["epoch"] for row in rows(child / "logs/history.jsonl")] == list(range(1, END_EPOCH + 1))
    assert file_sha256(checkpoint) == checkpoint_hash
    assert (parent / "logs/history.jsonl").read_bytes() == history


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
