"""Queue Stop on both sides of the resident host's last cancellation check."""

import json
import sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
from test_research_usb_session import setup_device

from radiation_edge_ai import research_desktop as desktop
from radiation_edge_ai import research_resident as resident
from radiation_edge_ai import research_usb_batch as batch
from radiation_edge_ai import research_usb_session as usb
from radiation_edge_ai import research_usb_worker as worker
from radiation_edge_ai.audit_utils import sha256_file


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    """Use the actual Tk handlers with widgets and the two subprocess links replaced."""
    session = resident.WorkspaceSession()
    ui = Mock(
        current=desktop.NASA, session=session, data=tmp_path, events=Queue(), inventory=None,
        busy=False, scanning=False, selectors=[Mock() for _ in range(3)],
        input_buttons=[Mock() for _ in range(4)],
    )
    ui.backend.get.return_value = desktop.NPU
    ui.mode.get.return_value = desktop.RESEARCH
    ui.keep_loaded.get.return_value = True
    ui.model.get.return_value = desktop.MODELS[desktop.NASA][0]
    ui.scope.get.return_value = ""
    ui.selected = lambda: desktop.Workspace.selected(ui)
    ui.release_session = lambda *args: desktop.Workspace.release_session(ui, *args)
    # No Tk, device or child process. Execute the job deterministically, leaving
    # its completion queued until the test drives the next event-loop turn.
    tk = SimpleNamespace(Misc=SimpleNamespace, messagebox=Mock())
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    monkeypatch.setattr(
        desktop, "threading",
        SimpleNamespace(Thread=lambda target, daemon: SimpleNamespace(start=target)),
    )
    sdk = setup_device(monkeypatch, tmp_path)
    monkeypatch.setattr(batch, "catalogue", worker.catalogue)
    lock, key = worker.device_lock, uuid4().int
    monkeypatch.setattr(worker, "device_lock", lambda root, kn: lock(root, key))

    class Worker:
        def __init__(self, command, **kwargs):
            self.device = usb.Session(tmp_path, desktop.NASA)

        def request(self, message, emit):
            return self.device.request(message, lambda event: None)

        def close(self):
            assert not self.device.closed
            self.device.close()

    class Host:
        def __init__(self, *args):
            self.transport = resident.Transport()
            self.alive = True

        def request(self, message, emit):
            args = batch.arguments(message["args"])
            args.request_id = message["request_id"]
            args.cancel_file = Path(message["cancel_path"])
            batch.run(args, transport=self.transport)
            path = args.out / "receipt.json"
            return dict(
                ok=True, request_id=args.request_id, receipt=str(path),
                receipt_sha256=sha256_file(path),
            )

        def close(self):
            assert self.alive
            self.transport.close()
            self.alive = False

    monkeypatch.setattr(resident, "Link", Worker)
    monkeypatch.setattr(session, "_start", Host)

    def launch(job, settings, repo, emit, *, session, cancel_file):
        result = session.execute(job, tmp_path, {}, lambda line: None, cancel_file)
        path = job.output / "launcher_receipt.json"
        path.write_text(json.dumps({"exit_code": result}))
        return path

    monkeypatch.setattr(desktop, "run_workflow", launch)

    def submit(n):
        source = tmp_path / f"input-{n}.csv"
        rng = np.random.default_rng(n)
        for channel in ("fitc", "dapi"):
            np.save(tmp_path / f"{n}-{channel}.npy", rng.integers(0, 65536, (48, 51), np.uint16))
        source.write_text(
            "item_id,sample_id,source_id,fitc,dapi\n"
            f"item-{n},sample,source,{n}-fitc.npy,{n}-dapi.npy\n"
        )
        out = tmp_path / f"batch-{n}"
        argv = (
            sys.executable, "-B", "-u", "-m", resident.BATCH, "--execute",
            "--model", desktop.NASA, "--data-root", str(tmp_path), "--input", str(source),
            "--out", str(out), "--plus-python", sys.executable,
        )
        job = SimpleNamespace(
            assay_id=desktop.NASA, output=out, backend=desktop.NPU,
            action="research-workflow", hardware_requested=True, argv=argv,
        )
        monkeypatch.setattr(desktop, "make_job", Mock(return_value=(None, job)))
        desktop.Workspace.submit(ui)
        return out

    try:
        yield ui, sdk, submit
    finally:
        if session.needs_close:
            session.close()


@pytest.mark.parametrize("stop", ["during_export", "before_poll", "none"])
def test_stop_preserves_export_and_next_job_identity(monkeypatch, workspace, stop):
    ui, sdk, submit = workspace
    original_table = batch._table

    def table(path, *args):
        if path.parent.name == "batch-1" and path.name == "measurements.csv":
            assert ui.events.empty() and ui.busy
            desktop.Workspace.stop(ui)
        return original_table(path, *args)

    if stop == "during_export":
        monkeypatch.setattr(batch, "_table", table)
    first = submit(1)
    completion = ui.events.get_nowait()
    assert completion[0] == "done", completion
    ui.events.put(completion)
    ui.events.put(completion)  # Processing the same completion twice must be harmless.
    before = (first / "receipt.json").read_bytes()
    one = json.loads(before)
    assert one["status"] == "complete"
    marker = ui.cancel_path
    if stop == "before_poll":
        assert not marker.exists() and ui.session.active
        desktop.Workspace.stop(ui)
        desktop.Workspace.stop(ui)
    desktop.Workspace.poll(ui)
    ui.error.assert_not_called()
    ui.review.assert_called_once_with(first, launcher={"exit_code": 0})
    stopped = stop != "none"
    assert len(sdk.closed) == int(stopped)
    assert ui.session.active is not stopped
    assert marker.exists() == stopped
    record = first / "session-close.json"
    assert record.exists() == stopped
    if stopped:
        saved = json.loads(record.read_bytes())
        assert saved["reason"] == "stop" and saved["last_request_id"] == one["request_id"]
        assert saved["exports"] == [dict(request_id=one["request_id"], receipt_sha256=sha256_file(first / "receipt.json"))]
    assert not ui.busy and ui.cancel_path is None
    desktop.Workspace.stop(ui)
    marker.parent.mkdir(exist_ok=True)
    marker.touch(exist_ok=True)  # A past marker is never a Stop for the next submission.

    ui.events.put(completion)  # Stale event arrives while the next job is busy.
    second = submit(2)
    desktop.Workspace.poll(ui)
    ui.error.assert_not_called()
    assert ui.review.call_count == 2 and ui.result_dir == second
    assert len(sdk.closed) == int(stopped) and ui.session.active
    assert len(sdk.loads) == 1 + int(stopped)
    assert sdk.sends == [0, 0 if stopped else 1]
    two = json.loads((second / "receipt.json").read_bytes())
    assert two["request_id"] != one["request_id"]
    assert (two["session_id"] != one["session_id"]) == stopped
    assert two["model_uploads"] == int(stopped)
    assert (first / "receipt.json").read_bytes() == before
    assert all(sha256_file(first / name) == digest for name, digest in one["outputs"].items())


def test_stale_session_is_not_closed_by_late_stop(workspace):
    ui, sdk, submit = workspace
    submit(1)
    desktop.Workspace.stop(ui)
    ui.session.session_id = uuid4().hex
    desktop.Workspace.poll(ui)
    assert ui.session.active and not sdk.closed
    ui.review.assert_called_once()


def test_late_stop_failed_shutdown_preserves_export_and_blocks_submission(workspace):
    ui, sdk, submit = workspace
    out = submit(1)
    close = ui.session._link.close

    def missing_ack():
        close()
        raise RuntimeError("Missing disconnect confirmation")

    ui.session._link.close = missing_ack
    desktop.Workspace.stop(ui)
    desktop.Workspace.poll(ui)
    assert ui.session.shutdown_error and len(sdk.closed) == 1
    assert "shutdown unverified" in ui.session_text.set.call_args.args[0]
    ui.review.assert_called_once_with(out, launcher={"exit_code": 0})
    submit(2)
    ui.error.assert_called_once()
    assert "shutdown unverified" in ui.error.call_args.args[0]
    assert not ui.busy and len(sdk.loads) == 1 and sdk.sends == [0]


def test_cancelled_job_cannot_claim_release_after_failed_shutdown(workspace, tmp_path):
    ui, _, _ = workspace
    ui.session = Mock(shutdown_error="Missing confirmation", active=False, model=None, needs_close=False)
    launcher = tmp_path / "launcher_receipt.json"
    launcher.write_text('{"exit_code": 130}')
    ui.job = SimpleNamespace(
        action="research-workflow", hardware_requested=True, output=tmp_path,
    )
    ui.busy, ui.cancel_path = True, None
    ui.events.put(("done", launcher))
    desktop.Workspace.poll(ui)
    assert "shutdown unverified" in ui.status.set.call_args.args[0]


@pytest.mark.parametrize("boundary,damage", [
    ("queued", None), ("export", None), ("rotation", None),
    ("export", "modified_table"), ("rotation", "missing_table"),
    ("rotation", "changed_receipt"), ("queued", "changed_receipt"),
    ("rotation", "summary_changed"), ("queued", "summary_missing"),
    ("export", "array_changed"), ("rotation", "array_missing"),
    ("rotation", "host_list"), ("rotation", "worker_null"),
    ("rotation", "raw_missing"), ("rotation", "raw_changed"),
    ("queued", "input_missing"), ("queued", "input_changed"),
    ("export", "output_missing"), ("export", "output_changed"),
])
def test_shutdown_error_keeps_launcher_and_export_outcomes_separate(monkeypatch, workspace, boundary, damage):
    """Use real launcher and review callbacks with a synthetic single-image run."""
    from radiation_edge_ai import research_kl720_review as review
    from radiation_edge_ai import research_workflow
    from radiation_edge_ai.desktop_runtime import Job, Settings

    ui, sdk, submit = workspace
    monkeypatch.setattr(review, "catalogue", batch.catalogue)
    ui.repo = Path(desktop.__file__).resolve().parents[2]
    ui.table.get_children.return_value = ()
    ui.review = lambda *args, **kwargs: desktop.Workspace.review(ui, *args, **kwargs)
    for variable in (ui.status, ui.session_text):
        variable.get.side_effect = lambda var=variable: var.set.call_args.args[0]

    def launch(job, settings, repo, emit, *, session, cancel_file):
        source = job.argv[job.argv.index("--input") + 1]
        command = Job(job.action, job.argv, source, sha256_file(Path(source)), job.backend,
                      job.assay_id, job.hardware_requested, str(job.output))
        return research_workflow.run_workflow(
            command, Settings(data_root=str(ui.data)), repo, emit,
            session=session, cancel_file=cancel_file,
        )

    monkeypatch.setattr(desktop, "run_workflow", launch)
    original_table = batch._table

    def table(path, *args):
        if path.name == "measurements.csv":
            close = ui.session._link.close

            def missing_ack():
                close()
                raise RuntimeError("Missing host acknowledgement")

            ui.session._link.close = missing_ack
            if boundary == "export":
                desktop.Workspace.stop(ui)
        return original_table(path, *args)

    monkeypatch.setattr(batch, "_table", table)
    if boundary == "rotation":
        monkeypatch.setattr(resident, "MAX_SUBMISSIONS", 1)
    out = submit(1)
    launcher, = (ui.data / "desktop_jobs").glob("*/launcher_receipt.json")
    before = launcher.read_bytes()
    result = json.loads(before)
    if boundary == "queued":
        # The launcher has already returned before the operator clicks Stop.
        assert result["exit_code"] == 0 and not result["error"]
        desktop.Workspace.stop(ui)
    else:
        assert result["status"] == "FAILED" and result["exit_code"] is None
        assert "Missing host acknowledgement" in result["error"]
    receipt = (out / "receipt.json").read_bytes()
    record = json.loads(receipt)
    assert record["status"] == "complete"
    assert all(sha256_file(out / name) == digest for name, digest in record["outputs"].items())
    if damage == "modified_table":
        (out / "measurements.csv").write_bytes(b"invalid")
    elif damage == "missing_table":
        (out / "measurements.csv").unlink()
    elif damage == "changed_receipt":
        # A semantically identical replacement still differs from the verified export.
        receipt += b"\n"
        (out / "receipt.json").write_bytes(receipt)
    elif damage == "summary_changed":
        (out / "sample_measurements.csv").write_bytes(b"invalid")
    elif damage == "summary_missing":
        (out / "sample_measurements.csv").unlink()
    elif damage == "array_changed":
        (out / "case-00000/burden.npy").write_bytes(b"invalid")
    elif damage == "array_missing":
        (out / "case-00000/burden.npy").unlink()
    elif damage == "host_list":
        receipt = b"[]"
        (out / "receipt.json").write_bytes(receipt)
    elif damage == "worker_null":
        (out / "transport/receipt.json").write_bytes(b"null")
    elif damage:
        part, change = damage.split("_")
        file = out / {"input": "inputs/input-00000.npy", "output": "transport/output-00000.npy",
                      "raw": "transport/00000.bin"}[part]
        if change == "missing":
            file.unlink()
        else:
            file.write_bytes(b"changed")
    ui.root.after.reset_mock()
    desktop.Workspace.poll(ui)
    ui.root.after.assert_called_with(100, ui.poll)
    assert ui.session.shutdown_error and not ui.session.active
    assert "shutdown unverified" in ui.session_text.get().lower()
    status = ui.status.get().lower()
    if damage:
        ui.error.assert_called_once()
        ui.remember_review.assert_not_called()
        assert "export saved" not in status and "shutdown unverified" in status
    else:
        ui.error.assert_not_called()
        ui.remember_review.assert_called_once_with(out)
        ui.progress.set.assert_called_with(100)
        assert "run failed" not in status and "shutdown unverified" in status
        assert "saved" in status or "complete" in status
        assert all(sha256_file(out / name) == digest for name, digest in record["outputs"].items())

    # Refreshing controls cannot clear an unresolved disconnect or replay work.
    error = ui.session.shutdown_error
    ui.selected()
    ui.error.reset_mock()
    submit(2)
    ui.error.assert_called_once()
    assert ui.session.shutdown_error == error and not ui.busy and ui.events.empty()
    assert len(sdk.closed) == len(sdk.loads) == 1 and sdk.sends == [0]
    assert launcher.read_bytes() == before and (out / "receipt.json").read_bytes() == receipt


def test_reopen_checks_the_summary_even_with_normal_shutdown(workspace, monkeypatch):
    from radiation_edge_ai import research_kl720_review as review

    ui, _, submit = workspace
    monkeypatch.setattr(review, "catalogue", batch.catalogue)
    ui.table.get_children.return_value = ()
    out = submit(1)
    desktop.Workspace.poll(ui)
    ui.session.close()
    assert not ui.session.shutdown_error
    (out / "sample_measurements.csv").write_bytes(b"changed")
    desktop.Workspace.review(ui, out)
    ui.error.assert_called_once()
    assert "sample_measurements.csv" in ui.error.call_args.args[0]
    ui.remember_review.assert_not_called()


@pytest.mark.parametrize("bad_name,body", [("receipt.json", "[]"), ("transport/receipt.json", "null")])
def test_failed_job_with_non_object_diagnostics_keeps_polling(workspace, tmp_path, bad_name, body):
    ui, _, _ = workspace
    ui.job = SimpleNamespace(action="research-workflow", hardware_requested=True, output=tmp_path)
    ui.busy, ui.cancel_path = True, None
    launcher = tmp_path / "launcher_receipt.json"
    launcher.write_text('{"exit_code": 1, "error": "Failed upload"}')
    (tmp_path / "transport").mkdir()
    (tmp_path / bad_name).write_text(body)
    ui.events.put(("done", launcher))
    desktop.Workspace.poll(ui)
    assert "Failed upload" in ui.status.set.call_args.args[0]
    ui.root.after.assert_called_with(100, ui.poll)
