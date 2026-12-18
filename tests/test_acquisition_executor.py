"""Exercise the real job builder and saved proof with synthetic transports only."""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from radiation_edge_ai import acquisition_executor as queue
from radiation_edge_ai.research_usb_worker import INPUT_SHAPES
from test_research_session_audit import export, save
from test_research_session_close import seal


@pytest.fixture
def staged(tmp_path, monkeypatch):
    csv = tmp_path / "spotiflow.csv"
    csv.write_text("item_id,image,mask,target_label\ncell-0-0,img.npy,mask.npy,1\n")
    np.save(tmp_path / "img.npy", np.arange(128**2, dtype=np.uint16).reshape(128, 128))
    np.save(tmp_path / "mask.npy", np.ones((128, 128), dtype=np.uint8))

    def discover(root, *, scan):
        assert not scan
        return dict(data_root=str(root), runtimes=dict.fromkeys(queue.w.RUNTIMES, sys.executable),
                    port=None, timeout_ms=10000)

    monkeypatch.setattr(queue.w, "discover", discover)
    return csv, tmp_path / "stage"


def _launch(job, settings, repo, emit, *, session):
    # No child process or SDK. Simulate an exporter and keep all reader checks real.
    folder = Path(job.output)
    assert repo == Path(queue.__file__).resolve().parents[2]
    assert (session is not None) == job.hardware_requested == ("--execute" in job.argv)
    plan, transport, host = [folder / n for n in ("inputs/plan.json", "transport/receipt.json", "receipt.json")]
    if session is None:
        plan.parent.mkdir(parents=True)
        nef = queue.w.catalogue()[job.assay_id]["artifacts"]["nef"][1]
        inputs = dict(schema="research_usb_inputs_v1", model=job.assay_id, nef_sha256=nef,
                      rows=[dict(item_id="cell-0-0", tensor="input-00000.npy")])
    else:
        export(folder.parent).rename(folder)
        inputs, worker, record = [json.loads(p.read_bytes()) for p in (plan, transport, host)]
    data = np.zeros(INPUT_SHAPES[job.assay_id], dtype=np.float32)
    staged = folder / "inputs/input-00000.npy"
    np.save(staged, data)
    row = inputs["rows"][0]
    row.update(input=queue._plan(Path(job.source))[0], tensor_sha256=queue.sha256_file(staged),
               tensor_bytes_sha256=hashlib.sha256(data.tobytes()).hexdigest())
    if session is None:
        common = dict(model=job.assay_id, status="offline_preflight", inputs_verified=1,
                      model_uploads=0, physical_execution=False, nef_sha256=inputs["nef_sha256"])
        worker = dict(**common, schema="research_usb_batch_v1", rows=[], runtime="3.2.0", dll_sha256=queue.DLL_SHA)
        record = dict(**common, schema="research_usb_measurements_v1", total=1, completed=0, backend="kl720",
                      engineering_qualification=False, independent_biological_validation=False)
        record["command"] = [sys.executable, "-B", "-u", "-m", "radiation_edge_ai.research_usb_worker",
                             "--data-root", str(folder.parent), "--model", job.assay_id, "--plan", str(plan),
                             "--plan-sha256", save(plan, inputs), "--out", str(transport.parent)]
    else:
        record["items"][0].update(**row["input"], tensor_bytes_sha256=row["tensor_bytes_sha256"])
        worker["rows"][0]["tensor_sha256"] = row["tensor_sha256"]
    record["plan_sha256"] = worker["plan_sha256"] = save(plan, inputs)
    record["transport_receipt_sha256"] = save(transport, worker)
    digest = save(host, record)
    if session is not None:
        session.export_digest = digest
        session.close.side_effect = lambda: seal(folder)
    launch = folder.parent / "launcher.json"
    save(launch, dict(schema="radedge-desktop-job-v1", source_sha256=job.source_sha256,
                      hardware_requested=job.hardware_requested, action=job.action,
                      physical_inference_verified_by_launcher=False, biological_validation_performed_by_launcher=False,
                      status="COMMAND_RETURNED_REVIEW_CORE_RECORDS", exit_code=0, error=None))
    return launch


@pytest.mark.parametrize("physical", [False, True])
def test_reopen_checks_manifest_files_and_release_without_dispatch(monkeypatch, staged, physical):
    source, out = staged
    session = Mock(needs_close=False, shutdown_error=None, close_record_error=None)
    factory = Mock(return_value=session)
    launch = Mock(side_effect=_launch)
    monkeypatch.setattr(queue, "WorkspaceSession", factory)
    monkeypatch.setattr(queue.w, "run_workflow", launch)
    proof = queue.execute(out.parent, "spotiflow", source, out, physical=physical)
    assert proof["uploads"] == proof["submitted"] == proof["verified_replies"] == int(physical)
    assert factory.call_count == session.close.call_count == int(physical)
    out = out.rename(out.parent / "published")
    assert proof == queue.verify("spotiflow", source, out, physical=physical)
    with pytest.raises(ValueError):
        queue.verify("spotiflow", source, out, physical=not physical)
    if physical:
        (out / queue.NAME).unlink()
        with pytest.raises(ValueError, match="shutdown"):
            queue.verify("spotiflow", source, out, physical=True)
    else:
        original = source.read_bytes()
        source.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="launcher"):
            queue.verify("spotiflow", source, out)
        source.write_bytes(original)
        np.save(source.parent / "img.npy", np.zeros((128, 128)))
        with pytest.raises(ValueError, match="submitted acquisition"):
            queue.verify("spotiflow", source, out)
    launch.assert_called_once()


def test_physical_failure_releases_once_and_never_retries(monkeypatch, staged):
    source, out = staged
    session = Mock()
    monkeypatch.setattr(queue, "WorkspaceSession", lambda: session)
    launch = Mock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(queue.w, "run_workflow", launch)
    with pytest.raises(RuntimeError, match="interrupted"):
        queue.execute(out.parent, "spotiflow", source, out, physical=True)
    session.close.assert_called_once()
    launch.assert_called_once()
    assert not out.exists()


@pytest.mark.parametrize("key", ["model_uploads", "submitted", "send_attempts", "device_connections", "last_received"])
def test_preflight_rejects_resealed_counter(monkeypatch, staged, key):
    source, out = staged
    monkeypatch.setattr(queue.w, "run_workflow", _launch)
    queue.execute(out.parent, "spotiflow", source, out)
    transport, host = out / "transport/receipt.json", out / "receipt.json"
    worker, record = [json.loads(p.read_bytes()) for p in (transport, host)]
    worker[key] = {"submitted": False, "last_received": {"index": 0}}.get(key, 1)
    record["transport_receipt_sha256"] = save(transport, worker)
    save(host, record)
    with pytest.raises(ValueError, match=key):
        queue.verify("spotiflow", source, out)


@pytest.mark.parametrize("name", ["measurements.csv", "transport/00000.bin", "transport/output-00000.npy",
                                 "inputs/input-00001.npy", "session-close.json"])
def test_preflight_rejects_orphaned_files(monkeypatch, staged, name):
    source, out = staged
    monkeypatch.setattr(queue.w, "run_workflow", _launch)
    queue.execute(out.parent, "spotiflow", source, out)
    (out / name).write_bytes(b"orphan")
    with pytest.raises(ValueError, match="Unexpected preflight files"):
        queue.verify("spotiflow", source, out)


def test_reject_physical_command_before_dispatch_and_on_reopen(monkeypatch, staged):
    from dataclasses import replace

    source, out = staged
    make = queue.w.make_job

    def abbreviated(*args, **kwargs):
        settings, job = make(*args, **kwargs)
        return settings, replace(job, argv=(*job.argv, "--exe"))

    launch = Mock(side_effect=_launch)
    monkeypatch.setattr(queue.w, "run_workflow", launch)
    monkeypatch.setattr(queue.w, "make_job", abbreviated)
    with pytest.raises(ValueError, match="Unexpected queue dispatch"):
        queue.execute(out.parent, "spotiflow", source, out)
    launch.assert_not_called()
    monkeypatch.setattr(queue.w, "make_job", make)
    queue.execute(out.parent, "spotiflow", source, out)
    host = out / "receipt.json"
    record = json.loads(host.read_bytes())
    record["command"].append("--execute")
    save(host, record)
    with pytest.raises(ValueError, match="preflight command"):
        queue.verify("spotiflow", source, out)
