"""Persistent PLUS child tests using synthetic tensors and the existing SDK double."""

import hashlib
import io
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_research_usb_batch import Simulator

from radiation_edge_ai import research_usb_session as session
from radiation_edge_ai import research_usb_worker as w


def setup_device(monkeypatch, root, model=w.NASA):
    if model == w.DNAI:
        monkeypatch.setitem(w.INPUT_SHAPES, model, (1, 3, 4, 4))
    sdk = Simulator(model)
    sdk.connected, sdk.closed = [], []
    sdk.system = {"kn_number": 1234, "firmware_version": "test"}
    node = NS(
        product_id=0x720,
        usb_port_id=19,
        get_member_variable_dict=lambda: {"kn_number": 1234, "product_id": 0x720},
    )
    sdk.core.scan_devices = lambda: [node]
    sdk.core.connect_devices = lambda usb_port_ids: sdk.connected.append(usb_port_ids) or sdk
    sdk.core.disconnect_devices = sdk.closed.append
    sdk.core.set_timeout = lambda **kw: None
    sdk.core.get_system_info = lambda *a: NS(get_member_variable_dict=lambda: sdk.system.copy())

    def capture(response, path, index):
        path.write_bytes(index.to_bytes(4, "little"))
        return {"header": response.header, "allocation": w.usb.artifact_record(path)}

    monkeypatch.setattr(w.usb, "record_raw_receive", capture)
    monkeypatch.setitem(sys.modules, "kp", sdk)
    monkeypatch.setattr(w, "runtime_identity", lambda *a: ("3.2.0", 1, sdk.smoke, 1234, "test"))
    nef = root / "fixture.nef"
    nef.write_bytes(b"fixture")
    artifacts = {"nef": (nef.name, w.sha256_file(nef))}
    monkeypatch.setattr(w, "catalogue", lambda: {model: {"artifacts": artifacts}})
    return sdk


def batch(root, name, model=w.NASA, count=2, value=0.5):
    inputs = root / name / "inputs"
    inputs.mkdir(parents=True)
    rows = []
    plan = {
        "schema": "research_usb_inputs_v1",
        "model": model,
        "rows": rows,
        "nef_sha256": w.sha256_file(root / "fixture.nef"),
    }
    if model == w.DNAI:
        plan["fields"] = [{"input": {"item_id": name}}]
        count = 9
    for i in range(count):
        tensor = np.zeros(w.INPUT_SHAPES[model], dtype=np.float32)
        tensor[0, 0, 0, 0] = value
        path = inputs / f"input-{i:05d}.npy"
        np.save(path, tensor)
        item = {
            "item_id": str(i),
            "tensor": path.name,
            "tensor_sha256": w.sha256_file(path),
            "tensor_bytes_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
        }
        if model == w.DNAI:
            y, x = w.FIELD_OFFSETS[i]
            item.update(field_id=name, field_index=0, window_index=i, y=y, x=x)
        rows.append(item)
    path = inputs / "plan.json"
    path.write_text(json.dumps(plan))
    return {
        "request_id": uuid.uuid4().hex,
        "model": model,
        "plan": str(path),
        "plan_sha256": w.sha256_file(path),
        "out": str(root / name / "transport"),
        "cancel_path": str(root / name / "cancel"),
    }


def receipt(result):
    path = Path(result["receipt"])
    assert w.sha256_file(path) == result["receipt_sha256"]
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("model", [w.NASA, w.RESNET16, w.SPOT, w.DNAI])
def test_two_batches_one_upload_new_packets_and_clean_eof(monkeypatch, tmp_path, model):
    sdk = setup_device(monkeypatch, tmp_path, model)
    first = batch(tmp_path, "first", model)
    second = batch(tmp_path, "second", model, value=0.25)
    second["serial_inputs"] = True
    stream = io.StringIO(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    events = []
    assert session.serve(session.Session(tmp_path, model), stream, events.append) == 0
    results = [x for x in events if x["event"] == "result"]
    assert [x["request_id"] for x in results] == [first["request_id"], second["request_id"]]
    assert all(x["ok"] and not x["cancelled"] for x in results)
    assert all(x["request_id"] in (first["request_id"], second["request_id"]) for x in events)
    cold, warm = map(receipt, results)
    assert cold["session_id"] == warm["session_id"]
    assert cold["decoder_sha256"] == warm["decoder_sha256"]
    assert cold["load_request_id"] == warm["load_request_id"] == first["request_id"]
    assert cold["model_uploads"] == cold["device_connections"] == warm["session_uploads"] == 1
    assert warm["model_uploads"] == warm["device_connections"] == warm["load_ms"] == 0
    assert cold["input_lookahead"] == 1 and warm["input_lookahead"] == 0
    count = 9 if model == w.DNAI else 2
    assert warm["resident_reused"] and warm["inference_start"] == count
    assert sdk.sends == list(range(count * 2))
    assert warm["session_verified_replies"] == count * 2 == warm["session_submitted"]
    assert cold["rows"][0]["packed_sha256"] != warm["rows"][0]["packed_sha256"]
    for i, row in enumerate(warm["rows"]):
        assert row["raw"]["header"]["inference_number"] == row["inference_number"] == count + i
        assert row["output"] == f"output-{i:05d}.npy"
        assert row["tensor_read_ms"] >= 0 and row["pack_ms"] >= 0
    assert sdk.loads == [b"fixture"] and sdk.connected == [[19]] and sdk.closed == [sdk]


def test_cancel_between_exchanges_then_start_new_session(monkeypatch, tmp_path):
    sdk = setup_device(monkeypatch, tmp_path)
    request = batch(tmp_path, "cancelled", count=3)
    session1 = session.Session(tmp_path, w.NASA)

    def cancel(event):
        if event["event"] == "progress":
            Path(request["cancel_path"]).touch()

    result = session1.request(request, cancel)
    record = receipt(result)
    assert not result["ok"] and result["cancelled"] and record["status"] == "cancelled"
    assert record["submitted"] == record["verified_replies"] == 1
    assert sdk.sends == [0] and sdk.closed == [sdk]
    retry = batch(tmp_path, "fresh")
    assert not session1.request(retry, cancel)["ok"]
    session2 = session.Session(tmp_path, w.NASA)
    assert session2.request(retry, lambda e: None)["ok"]
    session2.close()
    assert sdk.sends == [0, 0, 1] and sdk.closed == [sdk, sdk] and len(sdk.loads) == 2


@pytest.mark.parametrize(
    "change", ["device", "header", "plan", "nef", "tensor", "decoder", "runtime", "output"]
)
def test_failed_warm_request_invalidates_owner_without_retry(monkeypatch, tmp_path, change):
    sdk = setup_device(monkeypatch, tmp_path)
    child = session.Session(tmp_path, w.NASA)
    assert child.request(batch(tmp_path, "cold", count=1), lambda e: None)["ok"]
    future = batch(tmp_path, "warm")
    if change == "device":
        sdk.system["kn_number"] = 4321
    elif change == "header":
        sdk.bad_number = True
    elif change == "plan":
        Path(future["plan"]).write_text("{}")
    elif change == "nef":
        (tmp_path / "fixture.nef").write_bytes(b"different")
    elif change == "tensor":
        Path(future["plan"]).with_name("input-00001.npy").write_bytes(b"changed")
    elif change == "runtime":
        monkeypatch.setattr(w, "runtime_identity", lambda *a: ("changed", 1, sdk.smoke, 1234, "test"))
    elif change == "decoder":
        monkeypatch.setattr(session, "decoder_files", dict)

    def tamper(event):
        if change == "output" and event["event"] == "progress":
            (Path(future["out"]) / "output-00000.npy").write_bytes(b"wrong")

    result = child.request(future, tamper)
    record = receipt(result)
    assert not result["ok"] and record["status"] == "failed"
    assert record["model_uploads"] == record["device_connections"] == 0
    assert len(sdk.loads) == 1 and sdk.closed == [sdk]
    if change == "header":
        assert record["submitted"] == record["replies_received"] == 1
        assert record["verified_replies"] == 0
    elif change != "output":
        assert record["submitted"] == 0 and not record["physical_execution"]


@pytest.mark.parametrize("change", ["id", "model", "path", "outside", "output"])
def test_reject_duplicate_or_conflicting_job_and_release_owner(monkeypatch, tmp_path, change):
    sdk = setup_device(monkeypatch, tmp_path)
    child = session.Session(tmp_path, w.NASA)
    request = batch(tmp_path, "one", count=1)
    assert child.request(request, lambda e: None)["ok"]
    rejected = batch(tmp_path, "two")
    if change == "id":
        rejected["request_id"] = request["request_id"]
    elif change == "model":
        rejected["model"] = w.SPOT
    elif change == "path":
        rejected["plan"] = request["plan"]
    elif change == "outside":
        rejected["out"] = str(tmp_path.parent / "not-a-result")
    elif change == "output":
        rejected["out"] = request["out"]
    assert not child.request(rejected, lambda e: None)["ok"]
    assert sdk.sends == [0] and sdk.closed == [sdk]


def test_lock_conflict_blocks_connect_and_is_released(monkeypatch, tmp_path):
    sdk = setup_device(monkeypatch, tmp_path)
    with w.device_lock(tmp_path, 1234):
        child = session.Session(tmp_path, w.NASA)
        result = child.request(batch(tmp_path, "contended"), lambda e: None)
        assert not result["ok"] and "already owned" in result["error"]
        assert not sdk.connected
    with w.device_lock(tmp_path, 1234):
        pass


def test_explicit_execute_required_before_start(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["job", "--data-root", str(tmp_path), "--model", w.NASA])
    with pytest.raises(SystemExit) as exc:
        session.main()
    assert exc.value.code == 2
