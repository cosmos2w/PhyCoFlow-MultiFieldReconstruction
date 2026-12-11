"""The local catalog must preserve native checkpoints and existing entries."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools/storage/run_catalog.py"


def run_tool(root, action):
    return subprocess.run(
        [sys.executable, str(TOOL), action, "--root", str(root), "--hash"],
        capture_output=True, text=True,
    )


@pytest.fixture
def catalog(tmp_path):
    attempt = tmp_path / "original/attempt"
    checkpoint = attempt / "checkpoints/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"published weights")
    (attempt / "resolved_config.yaml").write_text("case: example\n")
    (tmp_path / "run_catalog.json").write_text(json.dumps({
        "endpoints": [{
            "entry": "01_Pretrained/Selected", "epoch": 10, "role": "Selected parent",
            "run": "original/attempt", "checkpoint": "original/attempt/checkpoints/best.pt",
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }],
        "collections": [{"entry": "03_Archive/Older/Round_01", "target": "original"}],
    }))
    return tmp_path


def test_repeated_install_and_read_only_hash_check(catalog):
    assert run_tool(catalog, "check").returncode
    assert not (catalog / "01_Pretrained").exists()
    for action in ("install", "install", "check"):
        result = run_tool(catalog, action)
        assert result.returncode == 0, result.stderr
    link = catalog / "01_Pretrained/Selected/checkpoint.pt"
    assert not link.readlink().is_absolute()
    assert link.samefile(catalog / "original/attempt/checkpoints/best.pt")
    link.resolve().write_bytes(b"new training weights")
    assert "digest mismatch" in run_tool(catalog, "check").stderr


def test_conflict_in_last_collection_prevents_partial_install(catalog):
    existing = catalog / "03_Archive/Older/Round_01"
    existing.mkdir(parents=True)
    (existing / "notes.md").write_text("original decision")
    assert run_tool(catalog, "install").returncode
    assert (existing / "notes.md").read_text() == "original decision"
    assert not (catalog / "01_Pretrained").exists()
