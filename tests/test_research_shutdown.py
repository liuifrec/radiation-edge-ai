"""Exercise nested process teardown with real pipes and a private synthetic lock."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from radiation_edge_ai import research_resident as resident
from radiation_edge_ai import research_session_pipe as pipe
from radiation_edge_ai import research_usb_session as usb
from radiation_edge_ai.research_desktop import Workspace
from radiation_edge_ai.research_usb_worker import NASA, device_lock


def _emit(frame, role, fault, key):
    # Tamper with only one hop. Preserve the actual receipt and request ID.
    if frame["event"] == "result" and not frame["ok"] and fault == role + "-missing-owner":
        del frame["shutdown_owner"]
    if frame["event"] == "result" and frame["ok"]:
        if fault == role + "-result-key":
            frame["shutdown_owner"] = dict(frame["shutdown_owner"], device_key=key ^ 1)
        if fault == role + "-result-session":
            frame["shutdown_owner"] = dict(frame["shutdown_owner"], session_id=uuid4().hex)
    if frame["event"] == "closed":
        if fault == role + "-session":
            frame["session_id"] = uuid4().hex
        if fault == role + "-key":
            frame["device_key"] = key ^ 1
        if fault == role + "-omit-key":
            del frame["device_key"]
        if fault == role + "-omit-session":
            del frame["session_id"]
    print(json.dumps(frame), flush=True)


def _worker(root, key, case, fault):
    session = usb.Session(root, NASA)
    session.kn = key

    def disconnect():
        if case in ("stalled", "host_exit"):
            time.sleep(30)
        if case == "slow":
            time.sleep(10.5)
        if case == "disconnect_error":
            raise RuntimeError("disconnect exception")
        (root / "disconnected").touch(exist_ok=False)

    def execute(req, plan_path, out, cancel_path, state, emit):
        if case == "before_lock":
            raise usb.Cancelled("cancel before lock")
        if session.owned_key is None:
            session.ownership.enter_context(device_lock(root, key))
            session.owned_key = key
            session.ownership.callback(disconnect)
            session.load_request_id = req["request_id"]
            state.update(connection_attempts=1, device_connections=1,
                         model_upload_attempts=1, model_uploads=1)
        state.update(device={"kn_number": key}, resident_reused=bool(session.sent),
                     model_id=32770, version=1, nef_sha256="a" * 64)
        if case == "cancel" or (session.sent and case == "warm_cancel"):
            raise usb.Cancelled("cancel after connection")
        if case == "error" or (session.sent and case == "warm_error"):
            raise RuntimeError("synthetic failure after connection")
        header = dict(product_id=0x720, inference_number=session.sent)
        row = dict(inference_number=session.sent, raw={"header": header})
        state.update(physical_execution=True, submitted=1, replies_received=1, rows=[row])

    def emit(frame):
        if frame["event"] == "closed":
            if case == "missing":
                return
            if case == "stale":
                frame["session_id"] = uuid4().hex
            if case == "wrong_request":
                frame["request_id"] = uuid4().hex
        _emit(frame, "worker", fault, key)

    session._execute = execute
    usb.serve(session, sys.stdin, emit)


def _host(root, key, case, fault):
    from radiation_edge_ai import research_usb_batch as batch

    if case == "stalled":
        pipe.WORKER_CLOSE_SECONDS = 0.2

    def worker(command, *, role, root):
        assert role == "worker"
        return pipe.Link(
            [sys.executable, "-Bu", __file__, role, str(root), str(key), case, fault],
            role=role, root=root,
        )

    def prepare(model, source, stage, root):
        if case == "before_dispatch":
            raise InterruptedError("cancel before worker launch")
        plan = dict(model=model, nef_sha256="a" * 64, rows=[{}])
        (stage / "plan.json").write_text(json.dumps(plan))
        return plan

    def output(line, **kwargs):
        _emit(json.loads(line), "host", fault, key)

    # Keep the real exchange, terminal handling and receipt checks on both hops.
    # Only plan generation, the hardware execution and scientific export are fake.
    batch.prepare = prepare
    batch.export = lambda *args, **kwargs: ([{}], {})
    resident._identity = lambda *args: ("synthetic",)
    resident.Link = worker
    resident.print = output
    close = resident.Transport.close

    def delayed(self):
        if case == "host_exit":
            os._exit(7)  # Simulate an abrupt host exit with an outstanding worker.
        if case == "slow":
            time.sleep(0.15)
        return close(self)

    resident.Transport.close = delayed
    resident._serve()


def _workspace(root, monkeypatch, case, fault="none"):
    key = uuid4().int
    source = Path(resident.__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(source))
    src = root / "source.csv"
    src.touch()
    owner = resident.WorkspaceSession()
    host = pipe.Link(
        [sys.executable, "-Bu", __file__, "host", str(root), str(key), case, fault],
        role="host", root=root,
    )
    owner._start = Mock(return_value=host)

    def submit(name="first"):
        output = root / name
        job = SimpleNamespace(
            output=output, assay_id=NASA, action="research-workflow", hardware_requested=True,
            argv=(sys.executable, "-B", "-u", "-m", resident.BATCH, "--execute",
                  "--data-root", str(root), "--model", NASA, "--out", str(output),
                  "--input", str(src), "--plus-python", sys.executable),
        )
        return owner.execute(job, root, {}, lambda _: None, root / "cancel")

    return key, owner, host, submit


def _assert_one_export(root, host, *, reason, verified):
    folder = root / "first"
    original = (folder / "receipt.json").read_bytes()
    receipt = json.loads(original)
    close = json.loads((folder / "session-close.json").read_bytes())
    assert close["session_id"] == receipt["session_id"]
    assert close["reason"] == reason and close["last_request_id"] == host.last_request
    assert close["exports"] == [dict(request_id=receipt["request_id"],
                                     receipt_sha256=hashlib.sha256(original).hexdigest())]
    assert close["observations"] == host.shutdown_observations
    assert close["cleanup"] == ("verified" if verified else "unverified")
    assert all(close["observations"].values()) is verified


@pytest.mark.parametrize("case", [
    "normal", "slow", "disconnect_error", "missing", "stale", "wrong_request", "stalled", "host_exit",
])
def test_nested_shutdown(tmp_path, monkeypatch, case):
    key, owner, host, submit = _workspace(tmp_path, monkeypatch, case)
    ui = Mock(session=owner, busy=False)

    try:
        assert submit() == 0
        with pytest.raises(ValueError, match="already owned"), device_lock(tmp_path, key):
            pass
        if case == "host_exit":
            monkeypatch.setattr(pipe, "HOST_CLOSE_SECONDS", 0.6)
        success = case in ("normal", "slow")
        assert Workspace.release_session(ui) is success
        _assert_one_export(tmp_path, host, reason="release", verified=success)
        assert not owner.active and not owner.needs_close
        assert host.process.poll() is not None and not host._reader.is_alive()
        with device_lock(tmp_path, key):
            pass  # No grace period after returning from Release.
        if success:
            ui.session_text.set.assert_called_with("KL720 released")
            assert not owner.shutdown_error and (tmp_path / "disconnected").exists()
        else:
            assert owner.shutdown_error
            assert not host.shutdown_observations["close_authenticated"]
            assert not host.shutdown_observations["lock_free"]
            ui.session_text.set.assert_called_with("KL720 shutdown unverified")
            if case == "stalled":
                assert "forced cleanup" in owner.shutdown_error
            if case == "disconnect_error":
                assert "disconnect exception" in owner.shutdown_error
            with pytest.raises(RuntimeError):
                submit()
            owner._start.assert_called_once()
            assert json.loads((tmp_path / "first/receipt.json").read_bytes())["status"] == "complete"
    finally:
        if owner.needs_close:
            owner.close()


@pytest.mark.parametrize("fault", [
    "worker-result-session", "worker-result-key", "host-result-session", "host-result-key",
])
def test_contradictory_success_cannot_be_reused(tmp_path, monkeypatch, fault):
    key, owner, host, submit = _workspace(tmp_path, monkeypatch, "normal", fault)
    try:
        with pytest.raises(RuntimeError):
            submit()
        assert owner.shutdown_error and not owner.active
        assert host.process.poll() is not None
        with device_lock(tmp_path, key), pytest.raises(RuntimeError):
            submit("retry")
        owner._start.assert_called_once()
    finally:
        if owner.needs_close:
            owner.close()


@pytest.mark.parametrize("case,fault", [
    ("before_dispatch", "none"),
    ("before_dispatch", "host-omit-session"),
    ("before_lock", "none"),
    ("before_lock", "worker-omit-key"),
    ("lock_conflict", "none"),
    ("cancel", "none"),
    ("error", "none"),
    ("warm_cancel", "none"),
    ("warm_error", "none"),
    ("cancel", "worker-session"),
    ("cancel", "worker-key"),
    ("error", "worker-session"),
    ("error", "worker-key"),
    ("cancel", "host-session"),
    ("cancel", "host-key"),
    ("error", "host-session"),
    ("error", "host-key"),
    ("cancel", "worker-missing-owner"),
    ("error", "host-missing-owner"),
    ("warm_cancel", "worker-key"),
    ("warm_error", "host-session"),
    ("warm_error", "worker-missing-owner"),
    ("warm_cancel", "host-missing-owner"),
])
def test_shutdown_after_failed_request(tmp_path, monkeypatch, case, fault):
    key, owner, host, submit = _workspace(tmp_path, monkeypatch, case, fault)
    warm = case.startswith("warm_")
    cancelled = case in ("before_dispatch", "before_lock", "cancel", "warm_cancel")
    acquired = case not in ("before_dispatch", "before_lock", "lock_conflict")
    try:
        if warm:
            assert submit() == 0
            assert owner.active
        if case == "lock_conflict":
            with device_lock(tmp_path, key), pytest.raises(RuntimeError, match="already owned"):
                submit("failed")
        elif cancelled and fault == "none":
            assert submit("failed") == 130
        else:
            with pytest.raises(RuntimeError) as exc:
                submit("failed")
            if fault == "none":
                assert "synthetic failure after connection" in str(exc.value)

        path = tmp_path / "failed/transport/receipt.json"
        if case == "before_dispatch":
            assert not path.exists()
        else:
            receipt = json.loads(path.read_bytes())
            assert receipt["status"] == ("cancelled" if cancelled else "failed")
            assert receipt["submitted"] == 0
            assert receipt["device_connections"] == receipt["model_uploads"] == int(acquired and not warm)
            assert receipt["session_submitted"] == int(warm)
        assert (tmp_path / "disconnected").exists() is acquired
        # A failed request is the terminal request, never a completed export.
        assert not (tmp_path / "failed/session-close.json").exists()
        if warm:
            # The workspace cannot accept a cancellation from a host result
            # without terminal ownership. It retires for protocol failure.
            stop = cancelled and fault != "host-missing-owner"
            _assert_one_export(tmp_path, host, reason="stop" if stop else "failure", verified=fault == "none")
            assert host.last_request != json.loads((tmp_path / "first/receipt.json").read_bytes())["request_id"]
        assert not owner.active and not owner.needs_close
        # A protocol rejection must not pass this test by crashing the host.
        assert host.process.poll() == 0 and not host._reader.is_alive()
        with device_lock(tmp_path, key):
            pass  # Cleanup really finished, even when the protocol proof was invalid.
        if fault == "none":
            assert not owner.shutdown_error
            assert host.shutdown_observations == dict(
                process_tree_exited=True, reader_stopped=True, close_authenticated=True, lock_free=acquired,
            )
        else:
            assert owner.shutdown_error
            ui = Mock(session=owner)
            assert not Workspace.release_session(ui)
            ui.session_text.set.assert_called_with("KL720 shutdown unverified")
            assert owner.shutdown_error in ui.status.set.call_args.args[0]
            with pytest.raises(RuntimeError):
                submit("retry")
            assert not (tmp_path / "retry").exists()
        owner._start.assert_called_once()
    finally:
        if owner.needs_close:
            owner.close()


def test_close_after_failed_request_keeps_disconnect_failure(tmp_path):
    session = usb.Session(tmp_path, NASA)
    fail = Mock(side_effect=RuntimeError("disconnect error"))
    session.ownership.callback(fail)
    frames = []

    def record(frame):
        if frame["event"] == "result":
            fail.assert_not_called()  # The close deadline must begin before disconnect.
        frames.append(frame)

    usb.serve(session, io.StringIO('{"request_id": "bad"}\n'), record)
    assert [event["event"] for event in frames] == ["result", "closed"]
    assert not any(event["ok"] for event in frames)
    assert "disconnect error" in frames[-1]["error"]
    fail.assert_called_once()


def test_no_ownership_claim_on_first_lock_conflict(tmp_path, monkeypatch):
    from test_research_usb_session import setup_device, batch

    sdk = setup_device(monkeypatch, tmp_path)
    session = usb.Session(tmp_path, NASA)
    message = batch(tmp_path, "pending")
    frames = []
    key = uuid4().int
    monkeypatch.setattr(usb.worker, "device_lock", lambda root, kn: device_lock(root, key))
    with device_lock(tmp_path, key):
        usb.serve(session, io.StringIO(json.dumps(message) + "\n"), frames.append)
    assert not sdk.connected and "already owned" in frames[-2]["error"]
    assert frames[-1]["ok"] and frames[-1]["device_key"] is None


@pytest.mark.parametrize("role", ["host", "worker"])
@pytest.mark.parametrize("order", ["valid", "early", "warm_early"])
def test_terminal_precedes_correlated_close(tmp_path, role, order):
    # One flush can deliver both frames before request() consumes the result.
    # Only their wire order, not the timing of close() or _bind_owner(), matters.
    code = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    owner = msg['shutdown_owner']
    result = json.dumps(dict(msg, event='result', ok=msg['warmup']))
    if msg['warmup']:
        print(result, flush=True)
        continue
    close = json.dumps(dict(event='closed', role=msg['role'], request_id=msg['request_id'], ok=True, **owner))
    frames = [close, result] if msg['early'] else [result, close]
    print(*frames, sep='\\n', flush=True)
    break
"""
    link = pipe.Link([sys.executable, "-Bu", "-c", code], role=role, root=tmp_path)
    owner = dict(session_id=uuid4().hex, device_key=uuid4().int)

    def send(warmup):
        msg = dict(request_id=uuid4().hex, role=role, shutdown_owner=owner,
                   warmup=warmup, early=order != "valid")
        return link.request(msg, lambda _: None, timeout=5)

    if order == "warm_early":
        assert send(True)["ok"]
    if order == "valid":
        assert send(False)["ok"] is False
        assert link.close()["ok"]
    else:
        with pytest.raises(RuntimeError, match="before.*terminal"):
            send(False)
        with pytest.raises(RuntimeError, match="before.*terminal"):
            link.close()
    assert link.process.poll() == 0 and not link._reader.is_alive()
    assert link.shutdown_observations == dict(
        process_tree_exited=True, reader_stopped=True,
        close_authenticated=order == "valid", lock_free=order == "valid",
    )


@pytest.mark.parametrize("role", ["host", "worker"])
@pytest.mark.parametrize("fault", ["duplicate_result", "result_after_close", "stale_close"])
def test_conflicting_terminals_poison_shutdown(tmp_path, role, fault):
    code = """
import json, sys
msg = json.loads(input())
owner = msg['shutdown_owner']
result = dict(msg, event='result', ok=True)
print(json.dumps(result), flush=True)
# This second frame contradicts the owner but preserves the first request ID.
extra = dict(result, ok=False, shutdown_owner=dict(owner, device_key=owner['device_key'] ^ 1))
close = dict(event='closed', role=msg['role'], request_id=msg['request_id'], ok=True, **owner)
if msg['fault'] == 'stale_close':
    input()  # Previous request's close arrives while the next request waits.
    print(json.dumps(close), flush=True)
    sys.stdin.read()  # Stay alive until Link rejects the stale acknowledgement.
else:
    frames = (extra, close) if msg['fault'] == 'duplicate_result' else (close, extra)
    for frame in frames:
        print(json.dumps(frame), flush=True)
"""
    link = pipe.Link([sys.executable, "-Bu", "-c", code], role=role, root=tmp_path)
    owner = {"session_id": uuid4().hex, "device_key": uuid4().int}
    msg = {"request_id": uuid4().hex, "role": role, "shutdown_owner": owner, "fault": fault}
    assert link.request(msg, lambda _: None, timeout=5)["ok"]
    if fault == "stale_close":
        with pytest.raises(RuntimeError, match="before.*terminal"):
            link.request(dict(msg, request_id=uuid4().hex), lambda _: None, timeout=2)
    expected = {
        "duplicate_result": "Duplicate KL720 terminal result",
        "result_after_close": "terminal result arrived after close",
        "stale_close": "before its terminal result",
    }
    for _ in range(2):
        with pytest.raises(RuntimeError, match=f"Unverified KL720 shutdown.*{expected[fault]}"):
            link.close()
    assert link.process.poll() == 0 and not link._reader.is_alive() and not link.alive
    assert link.shutdown_observations == {
        "process_tree_exited": True, "reader_stopped": True, "close_authenticated": False, "lock_free": False,
    }


@pytest.mark.parametrize("role", ["host", "worker"])
@pytest.mark.parametrize("fault", ["result_type", "ok", "device_key"])
def test_ambiguous_frames_never_confirm_shutdown(tmp_path, role, fault):
    code = """
import json, sys
msg = json.loads(input())
fault = msg['fault']
owner = msg['shutdown_owner']
print(json.dumps(dict(msg, event='result', ok='false' if fault == 'result_type' else True)), flush=True)
sys.stdin.read()
close = json.dumps(dict(event='closed', role=msg['role'], request_id=msg['request_id'], ok=True, **owner))
if fault != 'result_type':
    close = json.dumps({fault: False})[:-1] + ',' + close[1:]
print(close, flush=True)
"""
    link = pipe.Link([sys.executable, "-Bu", "-c", code], role=role, root=tmp_path)
    owner = {"session_id": uuid4().hex, "device_key": uuid4().int}
    msg = {"request_id": uuid4().hex, "role": role, "shutdown_owner": owner, "fault": fault}
    if fault == "result_type":
        with pytest.raises(RuntimeError, match="boolean"):
            link.request(msg, lambda _: None, timeout=5)
    else:
        assert link.request(msg, lambda _: None, timeout=5)["ok"]
    with pytest.raises(RuntimeError, match="Unverified KL720 shutdown"):
        link.close()
    assert link.process.poll() == 0 and not link._reader.is_alive()
    assert not link.shutdown_observations["close_authenticated"]


def test_lock_reacquired_by_another_owner_is_not_available(tmp_path):
    key = uuid4().int
    code = (
        "import json,sys;msg=json.loads(input());"
        "print(json.dumps(dict(msg,event='result',ok=True)),flush=True);sys.stdin.read();"
        "print(json.dumps(dict(msg,event='closed',ok=True,role='host',**msg['shutdown_owner'])))"
    )
    link = pipe.Link([sys.executable, "-Bu", "-c", code], role="host", root=tmp_path)
    owner = dict(session_id=uuid4().hex, device_key=key)
    link.request(dict(request_id=uuid4().hex, shutdown_owner=owner), lambda _: None)
    with device_lock(tmp_path, key):
        with pytest.raises(RuntimeError, match="already owned"):
            link.close()
    assert link.shutdown_observations == dict(
        process_tree_exited=True, reader_stopped=True, close_authenticated=True, lock_free=False,
    )
    with pytest.raises(RuntimeError, match="already owned"):
        link.close()  # A later free lock cannot retroactively verify this shutdown.


if __name__ == "__main__":
    _, role, folder, number, mode, mutation = sys.argv
    (_host if role == "host" else _worker)(Path(folder), int(number), mode, mutation)
