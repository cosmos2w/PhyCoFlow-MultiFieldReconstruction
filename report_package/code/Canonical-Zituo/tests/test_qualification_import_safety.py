"""Historical qualification commands must be safe in spawned worker imports."""

import argparse
import importlib.util
import io
import json
import multiprocessing
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    ROOT / "scripts/qualification/car_round3_exact_compute.py",
    ROOT / "scripts/qualification/car_round3_exact_epoch.py",
)


def _load_script(path):
    spec = importlib.util.spec_from_file_location(f"qualification_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _import_in_spawn(path, result):
    try:
        # Fail before a regression could read a checkpoint or enter CUDA work.
        with patch.object(
            argparse.ArgumentParser,
            "parse_args",
            side_effect=AssertionError("qualification parsed arguments during import"),
        ):
            module = _load_script(path)
            spawned = runpy.run_path(str(path), run_name="__mp_main__")
        assert callable(module.main)
        assert callable(spawned["main"])
        output = io.StringIO()
        with redirect_stdout(output):
            try:
                module.main(["--help"])
            except SystemExit as error:
                assert error.code == 0
            else:
                raise AssertionError("explicit --help did not exit")
        result.send({"passed": True, "help": output.getvalue()})
    except BaseException as error:
        result.send({"passed": False, "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        result.close()


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_qualification_import_in_real_spawn_and_bootstrap_name(script):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_import_in_spawn, args=(script, sender))
    process.start()
    sender.close()
    try:
        assert receiver.poll(45), "qualification import did not finish"
        result = receiver.recv()
        process.join(10)
        assert process.exitcode == 0
        assert result["passed"], result.get("error")
        assert "--baseline-ref" in result["help"]
        assert "--device" in result["help"]
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
            process.join(10)


@pytest.mark.parametrize("implementation", ("historical", "reused"))
def test_epoch_main_retains_recipe_and_explicit_training_dispatch(
    tmp_path, monkeypatch, implementation
):
    module = _load_script(SCRIPTS[1])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "optimization": {"steps_per_epoch": 3},
        "runtime": {"device": "cuda:0"},
        "output": {"experiment_name": "Example_Qualification"},
    }))
    receipt_path = tmp_path / "receipt.json"
    baseline = "def group_projection_scores(*args, **kwargs):\n    return None\n"
    monkeypatch.setattr(
        module, "subprocess", SimpleNamespace(check_output=lambda *args, **kwargs: baseline)
    )
    monkeypatch.setattr(module, "query_runtime", SimpleNamespace(score=lambda *args: None))
    monkeypatch.setattr(
        module, "scalable_runtime", SimpleNamespace(group_projection_scores=lambda *args: None)
    )
    monkeypatch.setattr(module, "torch", SimpleNamespace(
        device=lambda name: name,
        cuda=SimpleNamespace(get_device_name=lambda device: "CPU dispatch fixture"),
    ))
    calls = []

    def trainer(config, *, case_dir, max_steps):
        context = {"_reuse_scale_for_expanded": True}
        module.query_runtime.score(None, None, None, None, None, context)
        calls.append((config, case_dir, max_steps, context))
        return tmp_path / "child"

    monkeypatch.setattr(module, "run_post_training", trainer)
    module.main([
        "--config", str(config_path), "--case-dir", str(tmp_path),
        "--receipt", str(receipt_path), "--implementation", implementation,
        "--device", "cpu",
    ])

    assert len(calls) == 1
    config, case_dir, max_steps, context = calls[0]
    assert (case_dir, max_steps) == (tmp_path, 3)
    assert config["runtime"]["device"] == "cpu"
    assert config["output"]["experiment_name"] == (
        "coherence_adaptive_repair/round_3/runs/qualification/"
        f"FFM_ExactCompute_{implementation}"
    )
    assert ("_reuse_scale_for_expanded" in context) == (implementation == "reused")
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "completed"
    assert receipt["steps_per_epoch"] == 3
    assert receipt["implementation"] == implementation
    assert receipt["baseline_ref"] == "e1366b9"
    assert receipt["device"] == "cpu"
