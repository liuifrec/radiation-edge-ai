"""Exercise the actual Tk audit window without a device or inference."""

import hashlib
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from radiation_edge_ai import research_session_dialog as dialog
from radiation_edge_ai.research_session_close import CHECKS, save_close
from test_research_session_audit import export


@pytest.fixture(scope="module")
def interpreter():
    try:
        import tkinter as tk
    except ImportError as exc:
        if os.name == "nt":
            pytest.fail(f"Windows requires Tk: {exc}")
        pytest.skip("Tk is unavailable")
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        if os.name == "nt":
            pytest.fail(f"Windows requires a Tk display: {exc}")
        pytest.skip("No Tk display")
    window.withdraw()
    try:
        yield window
    finally:
        window.destroy()


@pytest.fixture
def root(interpreter):
    # Like the application, use one Tcl interpreter and distinct native windows.
    import tkinter as tk

    window = tk.Toplevel(interpreter)
    window.withdraw()
    errors = []
    interpreter.report_callback_exception = lambda *exc: errors.append(exc)
    try:
        yield window
    finally:
        if not getattr(window, "destroyed", False):
            window.destroy()
        assert not errors


def drain(root, audit):
    deadline = time.monotonic() + 6
    while audit.pending is not None and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    root.update()
    assert audit.pending is None


def test_real_tk_verify_session(root, tmp_path, monkeypatch):
    from tkinter import filedialog

    upload = export(tmp_path)
    warm = export(tmp_path, 1, images=2)
    recent = [str(warm)]
    audit = dialog.show_session_audit(root, recent, warm)
    root.update()
    assert audit.pending is None and audit.paths == (warm,)
    assert dialog.show_session_audit(root, (), None) is audit
    audit.run.invoke()
    drain(root, audit)
    assert "incomplete" in audit.status.cget("text").lower()
    assert "load_request_id" in audit.details.get("1.0", "end")

    monkeypatch.setattr(filedialog, "askdirectory", lambda **kwargs: str(upload))
    audit.add.invoke()
    audit.add.invoke()
    assert audit.paths == (warm, upload)
    assert not audit.details.get("1.0", "end").strip()
    audit.run.invoke()
    drain(root, audit)
    text = audit.details.get("1.0", "end")
    assert "verified" in audit.status.cget("text").lower()
    assert "cleanup unknown" in audit.status.cget("text").lower()
    assert "later jobs may be missing" in text.lower()
    assert "batches 2" in text and "images 3" in text and "tensors 3" in text
    assert text.index(str(upload)) < text.index(str(warm))
    assert recent == [str(warm)]
    audit.remove.invoke()
    assert audit.folders.size() == 0 and audit.run.instate(["disabled"])
    assert (upload / "receipt.json").is_file()


def test_audit_worker_errors_and_recovery(root, tmp_path, monkeypatch):
    original = dialog.verify_session
    started, release = threading.Event(), threading.Event()
    calls = []

    def blocked(paths):
        calls.append((threading.get_ident(), paths))
        started.set()
        if not release.wait(4):
            raise TimeoutError
        raise RuntimeError("read interrupted")

    monkeypatch.setattr(dialog, "verify_session", blocked)
    paths = tuple(tmp_path / str(i) for i in range(33))
    audit = dialog.show_session_audit(root, paths, None)
    audit.all.invoke()
    try:
        audit.run.invoke()
        assert started.wait(2)
        audit.verify()
        root.update()
        assert audit.run.instate(["disabled"]) and audit.add.instate(["disabled"])
        assert len(calls) == 1 and calls[0][0] != threading.get_ident() and calls[0][1] == paths
    finally:
        release.set()
    drain(root, audit)
    assert "read interrupted" in audit.details.get("1.0", "end")
    assert audit.run.instate(["!disabled"]) and audit.add.instate(["!disabled"])
    monkeypatch.setattr(dialog, "verify_session", original)
    audit.run.invoke()
    drain(root, audit)
    assert "incomplete" in audit.status.cget("text").lower()


@pytest.mark.parametrize("close_parent", [False, True])
def test_close_during_audit(root, tmp_path, monkeypatch, close_parent):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = dialog.verify_session

    def blocked(paths):
        started.set()
        try:
            release.wait(4)
            return original(paths)
        finally:
            finished.set()

    monkeypatch.setattr(dialog, "verify_session", blocked)
    audit = dialog.show_session_audit(root, [], tmp_path)
    audit.run.invoke()
    try:
        assert started.wait(2)
        assert audit.timer is not None
        if close_parent:
            root.destroy()
            root.destroyed = True
        else:
            audit.window.destroy()
        assert audit.timer is None and root._session_audit is None
    finally:
        release.set()
    assert finished.wait(3)
    if not close_parent:
        reopened = dialog.show_session_audit(root, [], None)
        root.update()
        assert reopened is not audit and reopened.run.instate(["disabled"])


@pytest.mark.parametrize("outcome", ["verified", "unverified", "mixed"])
def test_history_and_cleanup_are_separate(root, tmp_path, outcome):
    folder = export(tmp_path)
    data = (folder / "receipt.json").read_bytes()
    receipt = json.loads(data)
    job = (folder, receipt["request_id"], hashlib.sha256(data).hexdigest())
    healthy = outcome == "verified"
    observations = dict.fromkeys(CHECKS, True)
    observations["close_authenticated"] = healthy
    link = SimpleNamespace(last_request=job[1], shutdown_observations=observations)
    save_close([job], receipt["session_id"], link, "release", None if healthy else "Missing ACK")
    paths = [folder]
    if outcome == "mixed":
        paths.append(export(tmp_path, session=2))

    audit = dialog.show_session_audit(root, paths, folder)
    audit.all.invoke()
    audit.run.invoke()
    drain(root, audit)
    status = audit.status.cget("text").lower()
    assert "history verified" in status and "cleanup " + outcome in status
    details = audit.details.get("1.0", "end").lower()
    assert "release" in details
    assert ("check the device and shutdown log" in details) == (not healthy)
    assert ("unknown cleanup" in details) == (outcome == "mixed")


def test_workspace_button_preserves_current_selection(root, tmp_path, monkeypatch):
    from copy import deepcopy
    from radiation_edge_ai import research_desktop as desktop

    # The workspace normally schedules a hardware scan at startup. The
    # verification action must also work offline, before any discovery.
    monkeypatch.setattr(desktop.Workspace, "scan", lambda self: None)
    for name in ("discover", "make_job", "run_workflow", "save_preferences"):
        monkeypatch.setattr(desktop, name, lambda *a, **kw: pytest.fail("Unexpected workspace operation"))
    monkeypatch.setattr(desktop, "source_checkout", lambda: tmp_path / "checkout")
    app = desktop.Workspace(root, tmp_path / "data")
    try:
        first, second = export(tmp_path), export(tmp_path, 1)
        app.preferences["recent_results"] = [str(first), str(second)]
        app.update_recents()
        app.recent.set(str(second))
        before = deepcopy(app.preferences)
        app.book.select(app.results_tab)
        app.verify_session.invoke()
        audit = root._session_audit
        assert audit.paths == (second,) and audit.pending is None
        audit.all.invoke()
        audit.run.invoke()
        drain(root, audit)
        assert "batches 2" in audit.details.get("1.0", "end")
        assert app.preferences == before and app.recent.get() == str(second)
        assert app.result_dir is None and not app.session.needs_close
    finally:
        root.after_cancel(app._poll_id)
