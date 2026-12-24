"""Long experiment jobs detach from the tool session without duplicating live work."""

import os
import sys
import time
from pathlib import Path

from test_kolmogorov_physics import load_case_module


def test_durable_job_is_its_own_session_and_launch_reuses_live_identity(tmp_path, monkeypatch):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    module = load_case_module("durable_job")
    command = [sys.executable, "-c", "import time; time.sleep(1); print('finished probe')"]
    first = module.launch_job(command, tmp_path / "job", cwd=tmp_path)
    assert os.getsid(first["pid"]) == first["pid"]
    assert module.job_state(tmp_path / "job")["live"]
    second = module.launch_job(command, tmp_path / "job", cwd=tmp_path)
    assert first == second
    deadline = time.monotonic() + 10
    while module.job_state(tmp_path / "job")["live"] and time.monotonic() < deadline:
        time.sleep(0.05)
    state = module.job_state(tmp_path / "job")
    assert state["state"] == "complete" and not state["live"]
    assert (tmp_path / "job" / first["log"]).read_text().strip() == "finished probe"
