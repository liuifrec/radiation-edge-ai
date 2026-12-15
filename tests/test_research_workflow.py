import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from radiation_edge_ai import research_workflow as w
from radiation_edge_ai.reference_results import checked, measurements
from radiation_edge_ai.research_desktop import Workspace, physical_timings


def inventory(tmp_path):
    root = tmp_path / "external"
    root.mkdir()
    return {"data_root": str(root), "runtimes": dict.fromkeys(w.RUNTIMES, sys.executable),
            "port": None, "timeout_ms": 10000}


def test_offline_exports_cover_complete_physical_catalogue(tmp_path):
    available = inventory(tmp_path)
    physical = {k for k, v in w.catalogue().items() if v["track"] == "physical_reference"}
    assert physical == set(w.MODELS)
    for model in physical:
        _, job = w.make_job(tmp_path / "source", available, model, w.FROZEN, w.ARCHIVE)
        assert job.hardware_requested is False
        assert "radiation_edge_ai.reference_results" in job.argv
        assert job.assay_id == model and model in job.argv


def test_cpu_folder_never_enters_single_crop_usb_path(tmp_path):
    available = inventory(tmp_path)
    args = tmp_path / "source", available, w.SPOT, w.RESEARCH
    _, job = w.make_job(*args, w.ONNX, str(tmp_path), cancel=tmp_path / "signal")
    assert (job.hardware_requested, job.source) == (False, None)
    assert job.argv[job.argv.index("--backend") + 1] == "onnx"
    assert "--cancel-file" in job.argv
    for model in w.MODELS:
        if w.NPU not in w.choices(model, w.RESEARCH):
            continue
        _, physical = w.make_job(args[0], available, model, w.RESEARCH, w.NPU, str(tmp_path))
        assert physical.hardware_requested and "radiation_edge_ai.research_usb_batch" in physical.argv
        assert physical.argv[physical.argv.index("--model") + 1] == model
        assert "--execute" in physical.argv
    for model in (w.NASA, w.RESNET16, w.DNAI):
        _, job = w.make_job(tmp_path / "source", available, model, w.RESEARCH, w.ONNX, str(tmp_path))
        assert "radiation_edge_ai.research_assay_batch" in job.argv and not job.hardware_requested


def test_manifest_cannot_override_user_assay_or_backend(tmp_path):
    inv = inventory(tmp_path)
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"assay_id": w.DNAI, "backend": "cpu-onnx"}))
    with pytest.raises(ValueError, match="differs"):
        w.make_job(tmp_path / "checkout", inv, w.NASA, w.RESEARCH, w.ONNX, str(manifest))


def test_archive_hash_changed_or_escaping_is_rejected(tmp_path):
    example = tmp_path / "image.png"
    example.write_bytes(b"contents")
    with pytest.raises(ValueError, match="failed authentication"):
        checked(tmp_path, example.name, "0" * 64)
    sub = tmp_path / "data"
    sub.mkdir()
    with pytest.raises(ValueError, match="failed authentication"):
        checked(sub, "../image.png", w.sha256(example))


def test_measures_keep_missing_target_count(tmp_path):
    record = {"rows": [{"case_id": "engineering", "physical_counts": {"crop": 2, "target": None},
                        "reference_counts": {"crop": 2, "target": None},
                        "timings_ms": {"send_receive": 1.5, "end_to_end": 2.0}}]}
    row, = measurements(w.SPOT, record)
    assert row["target_count"] is None and row["crop_count"] == 2


def test_discovery_respects_explicit_missing_plus_and_never_infers(tmp_path, monkeypatch):
    monkeypatch.setenv("RADEDGE_KL720_PYTHON", str(tmp_path / "missing.exe"))
    for var, _ in w.RUNTIMES.values():
        if var != "RADEDGE_KL720_PYTHON":
            monkeypatch.setenv(var, sys.executable)
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: pytest.fail("unexpected process execution"))
    found = w.discover(tmp_path, scan=True)
    assert found["device"]["state"] == "PLUS runtime missing"
    assert found["runtimes"]["nasa"] == str(Path(sys.executable).resolve())
    assert all(a["state"] == "missing" for a in found["artifacts"][w.SPOT].values())


def test_research_usb_readiness_uses_selected_route_files(tmp_path, monkeypatch):
    for var, _ in w.RUNTIMES.values():
        monkeypatch.setenv(var, sys.executable)
    found = w.discover(tmp_path)
    spot_files = found["spot_usb_files"]
    for model, reference in ((w.DNAI, "physical_replay"), (w.SPOT, None)):
        entries = found["artifacts"][model]
        required = [tmp_path / entries["nef"]["path"]]
        if reference:
            required.append(tmp_path / entries[reference]["path"])
        else:
            required += [Path(p) for p in spot_files.values()]
        problems = w.research_usb_issues(found, model)
        assert len(problems) == len(required)
        assert all(any(str(p) in msg for msg in problems) for p in required)
        for p in required:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        assert w.research_usb_issues(found, model) == []
    found["device"]["state"] = "unavailable"
    found["runtimes"]["plus"] = None
    messages = " ".join(w.research_usb_issues(found, w.DNAI))
    assert "RADEDGE_KL720_PYTHON" in messages and "Refresh discovery" in messages


def test_physical_timing_boundaries_use_authenticated_worker(tmp_path):
    transport = tmp_path / "transport" / "receipt.json"
    transport.parent.mkdir()
    transport.write_text(json.dumps({"rows": [{"send_receive_ms": 3.1}, {"send_receive_ms": 4.2}],
                                     "model_uploads": 1, "submitted": 3, "load_ms": 100,
                                     "plus_import_ms": 10}))
    receipt = {"transport_receipt_sha256": w.sha256(transport), "elapsed_host_to_files_ms": 170}
    launcher = {"started_utc":"2026-12-02T08:00:00+09:00", "finished_utc":"2026-12-02T08:00:00.210+09:00"}
    assert "cold launch" not in physical_timings(tmp_path, receipt, launcher=launcher)
    receipt["host_entry_utc"] = "2026-12-01T23:00:00.015+00:00"
    text = physical_timings(tmp_path, receipt, launcher=launcher)
    assert "cold launch to host batch entry 15.0 ms" in text
    assert "submitted 3" in text and "verified replies 2" in text
    assert "USB send/receive for verified replies 7.3 ms" in text and "model upload 100.0 ms" in text
    assert "host elapsed before final receipt 170.0 ms" in text and "launch through process exit 210.0 ms" in text
    assert "device connection" not in text
    assert "DNAi" not in text
    receipt.update(dnai_export_ms=82.45, dnai_compilation_cache={"enabled": True, "hits": 5, "misses": 0})
    text = physical_timings(tmp_path, receipt)
    assert "DNAi reconstruction and export 82.5 ms" in text
    assert "DNAi compiled functions reused 5, compiled 0" in text
    transport.write_text("{}")
    with pytest.raises(ValueError, match="timing receipt"):
        physical_timings(tmp_path, receipt)


def test_upload_only_failure_has_no_exchange_measurement(tmp_path):
    transport = tmp_path / "transport" / "receipt.json"
    transport.parent.mkdir()
    transport.write_text(json.dumps({"model_uploads": 1, "load_ms": 132.5, "rows": [], "status": "failed"}))
    receipt = {"schema": "research_usb_measurements_v1", "status": "failed",
               "physical_execution": False, "submitted": 0,
               "transport_receipt_sha256": w.sha256(transport)}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    view = Mock()
    view.table.get_children.return_value = ()
    Workspace.review(view, tmp_path)
    view.error.assert_not_called()
    text = view.timing.configure.call_args.kwargs["text"]
    assert "model uploads 1" in text and "model upload 132.5 ms" in text
    assert "submitted 0" in text and "verified replies 0" in text and "USB send/receive" not in text


def test_resnet_physical_requires_authenticated_smoke(tmp_path, monkeypatch):
    inv = inventory(tmp_path)
    root = Path(inv["data_root"])
    relative, digest = w.catalogue()[w.RESNET16]["artifacts"]["physical_smoke"]
    smoke = root / relative
    smoke.parent.mkdir(parents=True)
    smoke.write_bytes(b"wrong")
    args = tmp_path / "src", inv, w.RESNET16, w.FROZEN, w.NPU
    with pytest.raises(ValueError, match="smoke receipt"):
        w.make_job(*args)
    monkeypatch.setattr(w, "sha256", lambda file: digest if Path(file) == smoke else "")
    _, job = w.make_job(*args)
    assert job.hardware_requested and "-Execute" in job.argv and "Training" in job.argv
    assert str(smoke) in job.argv and digest in job.argv


def test_spotiflow_panel_binds_all_three_original_sources(tmp_path, monkeypatch):
    names = {"scripts/windows/run_spotiflow_physical_panel.py": "script_sha256",
             "src/radiation_edge_ai/hardware/spotiflow.py": "host_adapter_sha256",
             "src/radiation_edge_ai/_kl720_worker.py": "usb_worker_sha256"}
    smoke = {}
    monkeypatch.setenv("RADEDGE_SPOTIFLOW_REFERENCE_REPO", str(tmp_path))
    for name, key in names.items():
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(key.encode())
        smoke[key] = w.sha256(p)
    assert w.spotiflow_reference_source(tmp_path, smoke) == tmp_path
    p.write_bytes(b"different worker")
    with pytest.raises(ValueError, match="November 20"):
        w.spotiflow_reference_source(tmp_path, smoke)


def test_nasa_manifest_rejects_substituted_onnx(tmp_path):
    inv = inventory(tmp_path)
    graph = tmp_path / "other.onnx"
    graph.write_bytes(b"different weights")
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"assay_id": w.NASA, "backend": "cpu-onnx", "model": graph.name}))
    with pytest.raises(ValueError, match="model identity"):
        w.make_job(tmp_path / "checkout", inv, w.NASA, w.RESEARCH, w.ONNX, str(manifest))


def test_nasa_research_inputs_enforce_frozen_tensor_contract(tmp_path, monkeypatch):
    import numpy as np
    source = tmp_path / "manifest.json"
    graph = tmp_path / "registered.onnx"
    graph.write_bytes(b"registered test graph")
    monkeypatch.setattr(w, "R1_ONNX_SHA", w.sha256(graph))
    source.write_text(json.dumps({"model": graph.name, "items": [{"input": "crop.npy"}]}))
    arr = np.zeros((1, 3, 256, 256), dtype=np.float32)
    np.save(tmp_path / "crop.npy", arr)
    w.validate_burden_inputs(source)
    for channel, invalid in [(2, 1), (0, -0.01), (1, float("nan"))]:
        broken = arr.copy()
        broken[0, channel, 0, 0] = invalid
        np.save(tmp_path / "crop.npy", broken)
        with pytest.raises(ValueError, match="normalized float32"):
            w.validate_burden_inputs(source)


def test_exchange_share_is_scoped_to_complete_resident_interval(tmp_path):
    worker = {"status": "complete", "model_uploads": 1, "submitted": 2, "input_lookahead": 1,
              "rows": [{"send_receive_ms": 3}, {"send_receive_ms": 4}], "resident_loop_ms": 20}
    folder = tmp_path / "transport"
    folder.mkdir()
    path = folder / "receipt.json"

    def report():
        path.write_text(json.dumps(worker))
        return physical_timings(tmp_path, {"transport_receipt_sha256": w.sha256(path)})

    assert "35.0% in USB exchange" in report() and "one input prepared ahead" in report()
    worker["status"] = "failed"
    assert "in USB exchange" not in report()
    worker.update(status="complete", resident_loop_ms=0)
    assert "in USB exchange" not in report()
