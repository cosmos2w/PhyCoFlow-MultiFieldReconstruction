"""CPU-only checks for runtime admission and the existing lease signal path."""
import json
import signal
from argparse import Namespace
from pathlib import Path

import pytest

from scripts.posttraining import lease_car_round11_runtime as guard


@pytest.fixture
def admitted(tmp_path):
    campaign = tmp_path / "round_11"
    operations = campaign / "operations"
    policy_dir = operations / "runtime_policy"
    policy_dir.mkdir(parents=True)
    runtime = operations / "runtime_gpu1.json"
    runtime.write_text(json.dumps({"cuda_visible_devices": "1"}))
    snapshot = policy_dir / "lease_car_round11_runtime.py"
    snapshot.write_bytes(Path(guard.__file__).read_bytes())
    relative_ref = lambda path: {"path": str(path.relative_to(campaign)), "sha256": guard.reference(path)["sha256"]}
    policy = policy_dir / "policy.json"
    policy.write_text(json.dumps({"schema": "car_round11_runtime_device_policy_v1", "status": "enforced",
        "identifier_kind": "physical_index", "allowed_cuda_visible_devices": ["1"], "protected_runtime": relative_ref(runtime)}))
    (operations / "runtime_policy_active.json").write_text(json.dumps({
        "schema": "car_round11_active_runtime_policy_v1", "status": "active", "policy": relative_ref(policy), "guard": relative_ref(snapshot)}))
    ledger = operations / "gpu_ledger.json"
    ledger.write_bytes(b'{"closed":[{"token":"retained","seconds":100}],"active":{}}\n')
    code = campaign / "sources/code/qualified"
    lease = code / "scripts/posttraining/lease_car_round11.py"
    lease.parent.mkdir(parents=True)
    lease.write_text("# CPU fixture: never executed\n")
    receipt = code / "execution_receipt.json"
    receipt.write_text(json.dumps({"status": "frozen", "code_root": str(code), "files": [
        {"path": "scripts/posttraining/lease_car_round11.py", "sha256": guard.reference(lease)["sha256"]}]}))
    args = Namespace(campaign=campaign, runtime=runtime, code_receipt=receipt, phase="learning",
        label="Runtime_Policy_CPU_Qualification", max_seconds=1., validate_only=False, command=["--", "qualified_worker"])
    return args, ledger, snapshot


@pytest.mark.parametrize("selector", ["0", "2", "0,1"])
def test_denied_selector_never_reaches_lease_or_reservation(admitted, monkeypatch, selector):
    args, ledger, snapshot = admitted
    previous = ledger.read_bytes()
    candidate = args.campaign / "operations/candidate_runtime.json"
    candidate.write_text(json.dumps({"cuda_visible_devices": selector}))
    args.runtime = candidate
    def forbidden(*_args, **_kwargs):
        pytest.fail("denied selector reached lease/device admission")
    monkeypatch.setattr(guard, "frozen_lease", forbidden)
    monkeypatch.setattr(guard, "invoke_lease", forbidden)
    with pytest.raises(ValueError, match="no probe or lease attempted"):
        guard.run(args)
    assert ledger.read_bytes() == previous
    assert not (snapshot.parent / "runtime_admissions").exists()


def test_gpu1_validation_does_not_probe_or_reserve(admitted, monkeypatch, capsys):
    args, ledger, snapshot = admitted
    previous = ledger.read_bytes()
    args.validate_only = True
    monkeypatch.setattr(guard, "invoke_lease", lambda *_args, **_kwargs: pytest.fail("validation launched a lease"))
    guard.run(args)
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "allowed" and result["selector"] == "1"
    assert result["device_probe"] is False and result["lease_attempted"] is False
    assert ledger.read_bytes() == previous
    assert not (snapshot.parent / "runtime_admissions").exists()


def test_unavailable_device_has_one_attempt_and_no_fallback(admitted, monkeypatch):
    args, ledger, snapshot = admitted
    previous = ledger.read_bytes()
    invocations = []
    def unavailable(command, env):
        invocations.append(command)
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        admitted_runtime = Path(command[command.index("--runtime")+1])
        assert json.loads(admitted_runtime.read_text())["cuda_visible_devices"] == "1"
        assert admitted_runtime.stat().st_mode & 0o222 == 0
        return 7
    monkeypatch.setattr(guard, "invoke_lease", unavailable)
    with pytest.raises(RuntimeError, match="No fallback or reservation retry"):
        guard.run(args)
    assert len(invocations) == 1
    admissions = list((snapshot.parent / "runtime_admissions").glob("*_admission.json"))
    assert len(admissions) == 1
    record = json.loads(admissions[0].read_text())
    assert record["status"] == "failed_or_paused" and record["exit_code"] == 7
    assert record["no_fallback"] and record["no_reservation_retry"]
    assert ledger.read_bytes() == previous


def test_signals_forward_to_lease_then_wait_for_safe_cleanup(monkeypatch):
    old = {signal.SIGTERM: object(), signal.SIGINT: object()}
    installed = dict(old)
    events = []
    def set_handler(sig, handler):
        previous = installed[sig]
        installed[sig] = handler
        return previous
    class Lease:
        def poll(self):
            return None
        def send_signal(self, sig):
            events.append(("forward", sig))
        def wait(self):
            events.append("waiting")
            installed[signal.SIGTERM](signal.SIGTERM, None)
            installed[signal.SIGINT](signal.SIGINT, None)
            events.append("lease_safe_save_and_cleanup_completed")
            return 143
    starts = []
    def start(command, env):
        starts.append((command, env))
        return Lease()
    monkeypatch.setattr(guard.signal, "signal", set_handler)
    monkeypatch.setattr(guard.subprocess, "Popen", start)
    assert guard.invoke_lease(["frozen_lease"], env={"CUDA_VISIBLE_DEVICES": "1"}) == 143
    assert len(starts) == 1
    assert events == ["waiting", ("forward", signal.SIGTERM), ("forward", signal.SIGINT),
        "lease_safe_save_and_cleanup_completed"]
    assert installed == old
