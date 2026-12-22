"""Real fresh-process partial-epoch recording distinguishes observed timer scope."""
import json
import os
import subprocess
import sys

import pytest


def test_recovery_archives_epoch_timings_beyond_the_checkpoint(tmp_path):
    from phycoflow_reconstruction.training.run_store import RunStore

    logs = tmp_path / "logs"
    logs.mkdir()
    timing = logs / "epoch_timing.jsonl"
    saved_epoch = {"step": 12, "epoch": 1, "wall_seconds": 11.0}
    interrupted_epoch = {"step": 24, "epoch": 2, "wall_seconds": 29.0}
    original_timing = "".join(json.dumps(row) + "\n" for row in (saved_epoch, interrupted_epoch))
    timing.write_text(original_timing)

    RunStore(tmp_path, {}).recover_metric_histories(12)

    assert timing.read_text() == json.dumps(saved_epoch) + "\n"
    archived, = (logs / "recovery").glob("epoch_timing.*.jsonl")
    assert archived.read_text() == original_timing
    replayed_epoch = {"step": 24, "epoch": 2, "wall_seconds": 18.0}
    with timing.open("a") as stream:
        stream.write(json.dumps(replayed_epoch) + "\n")
    assert [json.loads(line) for line in timing.read_text().splitlines()] == [saved_epoch, replayed_epoch]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("recording_profile", ["common_prefit", "member_mse"])
def test_partial_epoch_timing_preserves_full_scientific_history(tmp_path, enabled, recording_profile):
    worker=tmp_path/'worker.py'
    worker.write_text('''
import json,os,sys
from pathlib import Path
from phycoflow_reconstruction.training.monitoring import TrainingMonitor
root,mode,profile=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
(root/'logs').mkdir(parents=True,exist_ok=True)
config=root/'resolved_config.yaml'
if not config.exists():
 common="  scalable_anchored_coherence:\\n    common_prefit: {path: unused}\\n" if profile=='common_prefit' else ""
 config.write_text("coherence:\\n  families:\\n    state: {enabled: true}\\n    scale: {enabled: true}\\n"+common+
  "optimization:\\n  batch_size: 4\\n  multitask:\\n    fidelity_budget:\\n      metric: physical_member_mse_model_units\\n")
TrainingMonitor._plot=lambda self: None
state_path=root/'state.json'
state=json.loads(state_path.read_text()) if mode=='resume' else None
start=2 if mode=='resume' else 0
monitor=TrainingMonitor(root,start_step=start,final_step=8,configured_steps=8,
 steps_per_epoch=4,description='timing fixture',enabled=os.environ['TIMING_TEST_PROGRESS']=='1',resume_state=state)
steps=range(1,9) if mode=='full' else range(1,3) if mode=='partial' else range(3,9)
for step in steps:
 monitor.record({'step':step,'coherence_loss':float(step),'update_accepted':True,
                 'fidelity_estimator':{'metric':'physical_member_mse_model_units','members':2},
                 'field_risk':{'u':float(step)},
                 'attempted_condition_visits':64,'accepted_objective_condition_visits':64})
 monitor.finish_step()
if mode=='partial':state_path.write_text(json.dumps(monitor.checkpoint_state()))
monitor.close()
''')
    for name,mode in [('full','full'),('resumed','partial'),('resumed','resume')]:
        subprocess.run([sys.executable,str(worker),str(tmp_path/name),mode,recording_profile],env=dict(os.environ, TIMING_TEST_PROGRESS='1' if enabled else '0'),check=True)
    full=tmp_path/'full/logs';resumed=tmp_path/'resumed/logs'
    assert (full/'history.jsonl').read_bytes()==(resumed/'history.jsonl').read_bytes()
    assert (full/'recording_definitions.json').read_bytes()==(resumed/'recording_definitions.json').read_bytes()
    original=[json.loads(x) for x in (full/'epoch_timing.jsonl').read_text().splitlines()]
    rows=[json.loads(x) for x in (resumed/'epoch_timing.jsonl').read_text().splitlines()]
    assert len(original)==len(rows)==2
    assert [x['timed_updates'] for x in original]==[4,4]
    assert [x['complete_epoch_duration'] for x in original]==[True,True]
    assert [x['attempted_updates'] for x in rows]==[4,4]
    assert [x['accepted_updates'] for x in rows]==[4,4]
    assert [x['timed_updates'] for x in rows]==[2,4]
    assert [x['complete_epoch_duration'] for x in rows]==[False,True]
    assert all(x['version']=='complete_epoch_timing_v2' for x in rows)
    assert all(x['duration_scope']=='current-process epoch span including callbacks; excludes prior-process time and offline pauses' for x in rows)
    assert all(x['wall_seconds']>=x['train_seconds']>0 for x in rows)


def test_member_mse_resume_keeps_existing_legacy_history(tmp_path, monkeypatch):
    from phycoflow_reconstruction.training.monitoring import TrainingMonitor

    (tmp_path / "logs").mkdir()
    (tmp_path / "resolved_config.yaml").write_text(
        "optimization:\n  multitask:\n    fidelity_budget:\n"
        "      metric: physical_member_mse_model_units\n"
    )
    history = tmp_path / "logs/history.jsonl"
    prefix = '{"step": 1, "epoch": 1, "coherence_loss": 2.0}\n'
    history.write_text(prefix)
    monkeypatch.setattr(TrainingMonitor, "_plot", lambda self: None)
    monitor = TrainingMonitor(tmp_path, start_step=1, final_step=2, configured_steps=4,
                              steps_per_epoch=4, description="legacy history", enabled=False)
    assert not monitor._member_mse_recording and not monitor._ordered_recording
    monitor.record({"step": 2, "coherence_loss": 1.0})
    monitor.close()
    assert history.read_text().startswith(prefix)
    assert not (tmp_path / "logs/recording_definitions.json").exists()


def test_member_mse_first_epoch_resume_requires_partial_checkpoint(tmp_path):
    from phycoflow_reconstruction.training.monitoring import TrainingMonitor

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/history.jsonl").write_text("\n  \n")
    (tmp_path / "resolved_config.yaml").write_text(
        "optimization:\n  multitask:\n    fidelity_budget:\n"
        "      metric: physical_member_mse_model_units\n"
    )
    with pytest.raises(ValueError, match="checkpointed partial-epoch loss accumulation"):
        TrainingMonitor(tmp_path, start_step=1, final_step=4, configured_steps=4,
                        steps_per_epoch=4, description="missing state", enabled=False)
