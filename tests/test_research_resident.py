"""Successive workspace jobs must never silently retry or borrow a previous receipt."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from radiation_edge_ai.research_resident import BATCH, WorkspaceSession
from radiation_edge_ai.research_session_pipe import Link, check_receipt
from radiation_edge_ai.research_session_proof import upload_verified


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
