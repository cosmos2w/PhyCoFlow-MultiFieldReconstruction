"""Logged, separate-session experiment jobs with authoritative Linux liveness checks."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _process(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], fields[19]
    except FileNotFoundError:
        return None, None


def job_state(directory):
    directory = Path(directory)
    record = json.loads((directory / "launch.json").read_text())
    if record["host"] != socket.gethostname():
        raise RuntimeError("job is on another host; inspect that host before restarting")
    state, start = _process(record["pid"])
    live = start == record["start_ticks"] and state not in {None, "Z", "X"}
    result = directory / record["result"]
    outcome = (
        json.loads(result.read_text())
        if result.exists()
        else {"state": "running" if live else "stopped"}
    )
    return {**record, **outcome, "live": live}


def launch_job(command, directory, *, cwd, resume=False):
    directory, cwd = Path(directory).resolve(), Path(cwd).resolve()
    identity = hashlib.sha256(json.dumps([list(command), str(cwd)]).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "launch.json").exists():
        current = job_state(directory)
        if current["identity"] != identity:
            raise ValueError("job command changed; use a distinct directory")
        if current["live"] or current["state"] == "complete":
            return json.loads((directory / "launch.json").read_text())
        if not resume:
            raise RuntimeError("job stopped or failed; inspect logs and explicitly request resume")
    attempt = uuid.uuid4().hex
    config = directory / f"{attempt}.json"
    result = f"{attempt}.result.json"
    log = f"{attempt}.log"
    _write(config, {"command": list(command), "cwd": str(cwd), "result": str(directory / result)})
    with (directory / log).open("ab") as output:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(config)],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _, start = _process(process.pid)
    record = {
        "pid": process.pid,
        "start_ticks": start,
        "host": socket.gethostname(),
        "allocation": os.environ.get("SLURM_JOB_ID"),
        "identity": identity,
        "command": list(command),
        "cwd": str(cwd),
        "log": log,
        "result": result,
    }
    _write(directory / "launch.json", record)
    return record


def worker(config):
    settings = json.loads(Path(config).read_text())
    try:
        code = subprocess.call(settings["command"], cwd=settings["cwd"])
    except BaseException as error:
        _write(Path(settings["result"]), {"state": "failed", "error": repr(error)})
        raise
    _write(
        Path(settings["result"]),
        {"state": "complete" if code == 0 else "failed", "exit_code": code},
    )
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    sys.exit(worker(parser.parse_args().worker))
