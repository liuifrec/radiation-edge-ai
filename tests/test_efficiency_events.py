"""Offline event identity, ready handoff, scientific witness and resume controls."""
import hashlib
import json
import pytest

from radiation_edge_ai import efficiency_events as events
from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.efficiency_reference import load_reference
from radiation_edge_ai.hardware.deployment_catalogue import NASA


def fixture(tmp_path, monkeypatch):
    a, b = tmp_path/"fitc", tmp_path/"dapi"
    a.write_bytes(b"fitc")
    b.write_bytes(b"dapi")
    source = tmp_path/"input.csv"
    source.write_text("frozen")
    def digest(value):
        return hashlib.sha256(value).hexdigest()
    row = {"item_id":"frozen", "source_id":"mouse", "fitc":str(a), "dapi":str(b),
           "fitc_sha256":sha256_file(a), "dapi_sha256":sha256_file(b)}
    ref = {"schema":"efficiency_event_reference_v1", "model":NASA, "backend":"cpu",
           "items":{"frozen":{"source_sha256":{"fitc":sha256_file(a),"dapi":sha256_file(b)},
                              "tensor_bytes_sha256":["normalized"], "files":{"burden.npy":digest(b"1"),
                              "overlay.png":digest(b"pic")}, "measurements":{"latent_burden":1.0}}}}
    journal = tmp_path/"ref.json"
    journal.write_text(json.dumps(ref))
    monkeypatch.setattr(events, "select_items", lambda *args:[row])
    forwards = []
    class Fake:
        child = None
        identity = {"provider":"test"}
        def __init__(self, *args):
            self.rows = []
        def close(self):
            pass
    monkeypatch.setattr(events, "Runtime", Fake)
    def infer(model, item, runtime, folder):
        forwards.append(item["item_id"])
        runtime.rows.append({"cpu_forward_ms":1.0})
        (folder/"burden.npy").write_bytes(b"1")
        (folder/"overlay.png").write_bytes(b"pic")
        return {"latent_burden":1., "input_bytes_sha256":"normalized"}
    monkeypatch.setattr(events, "scientific_event", infer)
    args = events.parser().parse_args(["--model",NASA,"--backend","cpu","--data-root",str(tmp_path),
        "--input",str(source),"--out",str(tmp_path/"run"),"--events","3","--reference",str(journal),
        "--reference-sha256",sha256_file(journal),"--full-every","10"])
    return args, forwards


def test_resident_repeated_source_runs_each_event_and_resumes_only_authenticated_output(tmp_path,monkeypatch):
    args, forwards = fixture(tmp_path,monkeypatch)
    args.stop_after = 1
    initial = events.run(args)
    assert initial["status"] == "interrupted" and len(forwards) == 1
    args.resume, args.stop_after = True, None
    final = events.run(args)
    assert final["status"] == "complete" and len(forwards) == 3 and len(final["attempts"]) == 2
    journal = [json.loads(line) for line in (args.out/"events.jsonl").read_text().splitlines()]
    assert len({r["event_id"] for r in journal}) == 3 and {r["source_id"] for r in journal} == {"frozen"}
    assert all(r["simulated_arrival_ns"] <= r["ready_ns"] <= r["start_ns"] < r["verified_ns"] for r in journal)
    assert (args.out/"events/event-000000/burden.npy").is_file()
    assert not (args.out/"events/event-000001/burden.npy").exists()
    assert (args.out/"events/event-000002/burden.npy").is_file()


def test_resume_fails_if_measurement_or_frozen_reference_changed(tmp_path,monkeypatch):
    args, forwards = fixture(tmp_path,monkeypatch)
    args.stop_after = 1
    events.run(args)
    args.resume, args.stop_after = True, None
    (args.out/"events/event-000000/burden.npy").write_bytes(b"changed")
    with pytest.raises(ValueError,match="retained evidence"):
        events.run(args)
    assert len(forwards) == 1
    with pytest.raises(ValueError,match="journal SHA256"):
        load_reference(args.reference,"bad",NASA,"cpu")


def test_wrong_scientific_output_preserves_failed_event_in_denominator(tmp_path,monkeypatch):
    args, _ = fixture(tmp_path,monkeypatch)
    data = json.loads(args.reference.read_bytes())
    data["items"]["frozen"]["measurements"]["latent_burden"] = 3.
    args.reference.write_text(json.dumps(data))
    args.reference_sha256 = sha256_file(args.reference)
    with pytest.raises(ValueError,match="measurements differ"):
        events.run(args)
    receipt = json.loads((args.out/"receipt.json").read_bytes())
    assert (receipt["status"],receipt["completed"],receipt["expected"]) == ("failed",0,3)
    assert not json.loads((args.out/"events.jsonl").read_text())["success"]


def test_offline_guard_does_not_attempt_io_and_reports_exact_events(monkeypatch):
    from radiation_edge_ai import efficiency_offline
    hooks = []
    monkeypatch.setattr(efficiency_offline.sys, "addaudithook", hooks.append)
    assert not efficiency_offline.install(False)["enabled"] and not hooks
    report = efficiency_offline.install(True)
    for name in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        with pytest.raises(RuntimeError,match="Network unavailable"):
            hooks[0](name,())
        assert report["blocked_calls"][name] == 1
    hooks[0]("open",())
