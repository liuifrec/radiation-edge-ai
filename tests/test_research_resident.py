"""Successive workspace jobs must never silently retry or borrow a previous receipt."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from radiation_edge_ai.research_resident import BATCH, WorkspaceSession
from radiation_edge_ai.research_session_pipe import Link, check_receipt
from radiation_edge_ai.research_session_proof import upload_verified



@pytest.mark.parametrize("case", ["rotation", "environment", "late_stop"])
def test_boundary_releases_after_verified_result(tmp_path, monkeypatch, case):
    from radiation_edge_ai import research_resident as resident

    monkeypatch.setattr(resident, "MAX_SUBMISSIONS", 2)
    job = SimpleNamespace(
        argv=("py", "-B", "-u", "-m", BATCH, "--execute"),
        output=tmp_path, action="research-workflow", hardware_requested=True, assay_id="first",
    )
    session, children = WorkspaceSession(), []
    cancel = tmp_path / "stop"
    path = tmp_path / "receipt.json"

    class Child:
        alive = True

        def close(self):
            self.alive = False

        def request(self, message, emit):
            data = dict(
                model=job.assay_id, backend="kl720", status="complete", physical_execution=True,
                session_id=str(len(children)), request_id=message["request_id"],
            )
            path.write_text(json.dumps(data))
            if case == "late_stop":
                cancel.touch()
            return dict(
                ok=True, receipt=str(path), request_id=message["request_id"],
                receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )

    def spawn(*args):
        assert not any(link.alive for link in children)
        children.append(Child())
        return children[-1]

    monkeypatch.setattr(session, "_start", spawn)
    env = {"NUMBA_NUM_THREADS": "2"}

    def run():
        assert session.execute(job, tmp_path, env, lambda line: None, cancel) == 0
        assert json.loads(path.read_bytes())["status"] == "complete"

    run()
    if case == "environment":
        env["NUMBA_NUM_THREADS"] = "4"
    elif case == "rotation":
        assert session.active
        run()
    if case != "environment":
        assert not session.active
    cancel.unlink(missing_ok=True)
    run()
    assert len(children) == 2 and not children[0].alive
    session.close()


def test_spot_processing_and_geometry_invalidate_before_send(tmp_path, monkeypatch):
    from radiation_edge_ai import research_resident as resident
    from radiation_edge_ai import research_usb_batch as batch
    from radiation_edge_ai import research_usb_worker as worker
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "1")
    monkeypatch.setattr(batch, "spot_threshold", lambda root: 0.42)
    plan = {"nef_sha256": "a" * 64}
    args = SimpleNamespace(model=batch.SPOT, data_root=tmp_path)
    transport = resident.Transport()
    transport.link = object()  # no exchange may be attempted
    transport.identity = resident._identity(args.model, plan, tmp_path)
    for attr, key, replacement in (
        (batch, "spot_threshold", lambda root: 0.43),
        (importlib.metadata, "version", lambda name: "2" if name == "spotiflow" else "1"),
        (worker, "INPUT_SHAPES", {batch.SPOT: (1, 1, 256, 256)}),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(attr, key, replacement)
            with pytest.raises(ValueError, match="processing"):
                transport.exchange(args, plan, "digest", tmp_path)


def test_failed_batch_reports_real_resident_command(tmp_path, monkeypatch):
    from radiation_edge_ai import research_usb_batch as batch

    from pathlib import Path

    out = tmp_path / "result"
    args = SimpleNamespace(
        input=tmp_path / "source", out=out, data_root=tmp_path, model=batch.NASA,
        request_id="x", cancel_file=tmp_path / "stop", plus_python=Path(sys.executable),
        execute=True, port=None,
    )
    args.input.touch()

    def prepare(model, source, stage, root):
        (stage / "plan.json").write_text("{}")
        return {"nef_sha256": "hash", "rows": [{}]}

    class Failure:
        command = ["python", "-m", "radiation_edge_ai.research_usb_session"]

        def exchange(self, *args):
            raise RuntimeError("disconnected")

    monkeypatch.setattr(batch, "prepare", prepare)
    with pytest.raises(RuntimeError, match="disconnected"):
        batch.run(args, transport=Failure())
    assert json.loads((out / "receipt.json").read_bytes())["command"] == Failure.command


def test_wrong_terminal_retires_child():
    code = (
        "import json;input();print(json.dumps(dict(event='result',request_id='other')),flush=True)"
    )
    pipe = Link([sys.executable, "-B", "-c", code])
    with pytest.raises(ValueError, match="terminal"):
        pipe.request({"request_id": "expected"}, lambda line: None, timeout=10)
    assert not pipe.alive


def test_unavailable_worker_retired_without_retry():
    pipe = Link([sys.executable, "-B", "-c", "input()"])
    with pytest.raises(RuntimeError, match="exited"):
        pipe.request({"request_id": "expected"}, lambda line: None, timeout=10)
    assert not pipe.alive


def test_timeout_retires_child():
    pipe = Link([sys.executable, "-B", "-c", "input();input()"])
    with pytest.raises(TimeoutError):
        pipe.request({"request_id": "expected"}, lambda line: None, timeout=0.02)
    assert not pipe.alive


def test_receipt_binds_path_digest_and_request(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text('{"request_id":"old"}')
    reply = dict(
        receipt=str(path),
        request_id="current",
        receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with pytest.raises(ValueError, match="ID mismatch"):
        check_receipt(reply, path)
    path.write_text('{"request_id":"current"}')
    with pytest.raises(ValueError, match="digest"):
        check_receipt(reply, path)
    with pytest.raises(ValueError, match="path"):
        check_receipt(reply, tmp_path / "other.json")


def test_switch_release_cancel_and_no_fallback(tmp_path, monkeypatch):
    job = SimpleNamespace(
        argv=("py", "-B", "-u", "-m", BATCH, "--execute"),
        output=tmp_path,
        action="research-workflow",
        hardware_requested=True,
        assay_id="first",
    )
    path = tmp_path / "receipt.json"
    links = []

    class Child:
        alive = True
        cancel = False

        def close(self):
            self.alive = False

        def request(self, message, emit):
            if self.cancel:
                return dict(ok=False, cancelled=True)
            data = dict(
                model=job.assay_id,
                backend="kl720",
                status="complete",
                physical_execution=True,
                session_id=str(len(links)),
                request_id=message["request_id"],
            )
            path.write_text(json.dumps(data))
            return dict(
                ok=True,
                receipt=str(path),
                receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                request_id=message["request_id"],
            )

    def spawn(*args):
        assert not any(link.alive for link in links)
        links.append(Child())
        return links[-1]

    session = WorkspaceSession()
    monkeypatch.setattr(session, "_start", spawn)

    def run():
        return session.execute(job, tmp_path, {}, lambda line: None, None)

    assert run() == run() == 0
    assert len(links) == 1
    job.assay_id = "second"
    assert run() == 0 and len(links) == 2 and not links[0].alive
    links[1].cancel = True
    assert run() == 130 and not session.active and len(links) == 2
    assert run() == 0 and len(links) == 3
    session.close()
    assert not session.active
    job.hardware_requested = False
    with pytest.raises(ValueError, match="explicit physical"):
        run()
    assert len(links) == 3


def test_zero_upload_requires_consistent_unique_session_evidence():
    assert upload_verified({"model_uploads": 1})
    assert not upload_verified({"model_uploads": 0})
    d = {"example.py": "2" * 64}
    worker = dict(
        session_id="1" * 32,
        request_id="3" * 32,
        load_request_id="4" * 32,
        decoder_sha256=hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(),
        decoder_files_sha256=d,
        model_uploads=0,
        device_connections=0,
        session_connections=1,
        session_uploads=1,
        submitted=1,
        session_submitted=2,
        session_verified_replies=2,
        inference_start=1,
        resident_reused=True,
        replies_received=1,
        verified_replies=1,
        rows=[dict(inference_number=1, raw={"header": dict(inference_number=1, product_id=0x720)})],
    )
    assert upload_verified(worker, dict(worker))
    assert not upload_verified(worker, dict(worker, session_id="9" * 32))
    for key, value in (
        ("inference_start", 0),
        ("load_request_id", "3" * 32),
        ("session_uploads", 2),
        ("decoder_sha256", "0" * 64),
        ("session_submitted", 1),
        ("model_uploads", 1),
    ):
        assert not upload_verified(dict(worker, **{key: value}))
    worker["rows"][0]["raw"]["header"]["inference_number"] = 0
    assert not upload_verified(worker)
