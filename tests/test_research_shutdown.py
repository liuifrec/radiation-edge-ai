"""Exercise nested process teardown with real pipes and a private synthetic lock."""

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


def _worker(root, key, case):
    session = usb.Session(root, NASA)
    session.kn = key

    def disconnect():
        if case in ("stalled", "host_exit"):
            time.sleep(30)
        if case == "slow":
            time.sleep(10.5)
        if case == "disconnect_error":
            raise RuntimeError("disconnect exception")
        (root / "disconnected").touch()

    def request(message, emit, *, close_on_failure):
        session.ownership.enter_context(device_lock(root, key))
        session.owned_key = key
        session.ownership.callback(disconnect)
        return dict(event="result", request_id=message["request_id"], ok=True,
                    session_id=session.session_id)

    def emit(frame):
        if frame["event"] == "closed":
            if case == "missing":
                return
            if case == "stale":
                frame["session_id"] = uuid4().hex
        print(json.dumps(frame), flush=True)

    session.request = request
    usb.serve(session, sys.stdin, emit)


def _host(root, key, case):
    from radiation_edge_ai import research_usb_batch as batch

    if case == "stalled":
        pipe.WORKER_CLOSE_SECONDS = 0.2

    def run(args, transport):
        # Substitute only the physical inference and scientific export work.
        child = pipe.Link(
            [sys.executable, "-Bu", __file__, "worker", str(root), str(key), case],
            role="worker", root=root,
        )
        transport.link = child
        event = child.request(dict(request_id=args.request_id), lambda _: None)
        child.session_id = event["session_id"]
        child.device_key = key
        transport.binding = (child.session_id,)
        receipt = dict(request_id=args.request_id, session_id=child.session_id, model=NASA,
                       backend="kl720", status="complete", physical_execution=True)
        (root / "receipt.json").write_text(json.dumps(receipt))

    batch.run = run
    close = resident.Transport.close

    def delayed(self):
        if case == "host_exit":
            os._exit(7)  # Simulate an abrupt host exit with an outstanding worker.
        if case == "slow":
            time.sleep(0.15)
        return close(self)

    resident.Transport.close = delayed
    resident._serve()


@pytest.mark.parametrize("case", [
    "normal", "slow", "disconnect_error", "missing", "stale", "stalled", "host_exit",
])
def test_nested_shutdown(tmp_path, monkeypatch, case):
    key = uuid4().int
    source = Path(resident.__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(source))
    job = SimpleNamespace(
        output=tmp_path, assay_id=NASA, action="research-workflow", hardware_requested=True,
        argv=(sys.executable, "-B", "-u", "-m", resident.BATCH, "--execute",
              "--data-root", str(tmp_path), "--model", NASA, "--out", str(tmp_path),
              "--input", str(tmp_path), "--plus-python", sys.executable),
    )
    owner = resident.WorkspaceSession()
    host = pipe.Link(
        [sys.executable, "-Bu", __file__, "host", str(tmp_path), str(key), case],
        role="host", root=tmp_path,
    )
    owner._start = Mock(return_value=host)
    ui = Mock(session=owner, busy=False)

    def submit():
        return owner.execute(job, tmp_path, {}, lambda _: None, tmp_path / "cancel")

    try:
        assert submit() == 0
        with pytest.raises(ValueError, match="already owned"), device_lock(tmp_path, key):
            pass
        if case == "host_exit":
            monkeypatch.setattr(pipe, "HOST_CLOSE_SECONDS", 0.6)
        success = case in ("normal", "slow")
        assert Workspace.release_session(ui) is success
        assert not owner.active and not owner.needs_close
        assert host.process.poll() is not None and not host._reader.is_alive()
        with device_lock(tmp_path, key):
            pass  # No grace period after returning from Release.
        if success:
            ui.session_text.set.assert_called_with("KL720 released")
            assert not owner.shutdown_error and (tmp_path / "disconnected").exists()
        else:
            assert owner.shutdown_error
            ui.session_text.set.assert_called_with("KL720 shutdown unverified")
            if case == "stalled":
                assert "forced cleanup" in owner.shutdown_error
            if case == "disconnect_error":
                assert "disconnect exception" in owner.shutdown_error
            with pytest.raises(RuntimeError):
                submit()
            owner._start.assert_called_once()
            assert json.loads((tmp_path / "receipt.json").read_bytes())["status"] == "complete"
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
    with device_lock(tmp_path, 1234):
        usb.serve(session, io.StringIO(json.dumps(message) + "\n"), frames.append)
    assert not sdk.connected and "already owned" in frames[-2]["error"]
    assert frames[-1]["ok"] and frames[-1]["device_key"] is None


def test_lock_reacquired_by_another_owner_is_not_available(tmp_path):
    key = uuid4().int
    code = (
        "import json,sys;msg=json.loads(input());"
        "print(json.dumps(dict(msg,event='result',ok=True)),flush=True);sys.stdin.read();"
        f"print(json.dumps(dict(msg,event='closed',ok=True,role='host',device_key={key})))"
    )
    link = pipe.Link([sys.executable, "-Bu", "-c", code], role="host", root=tmp_path)
    link.request(dict(request_id=uuid4().hex), lambda _: None)
    with device_lock(tmp_path, key):
        with pytest.raises(RuntimeError, match="already owned"):
            link.close()
    with pytest.raises(RuntimeError, match="already owned"):
        link.close()  # A later free lock cannot retroactively verify this shutdown.


if __name__ == "__main__":
    _, role, folder, number, mode = sys.argv
    (_host if role == "host" else _worker)(Path(folder), int(number), mode)
