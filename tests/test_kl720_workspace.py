"""Offline and physical KL720 actions must have distinct evidence and execution paths."""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from radiation_edge_ai import research_kl720_review as review
from radiation_edge_ai import research_workflow as w
from radiation_edge_ai.research_desktop import Workspace


@pytest.mark.parametrize("model", list(w.MODELS))
def test_preflight_is_usb_preparation_without_device_or_execution(tmp_path, monkeypatch, model):
    for variable, _ in w.RUNTIMES.values():
        monkeypatch.setenv(variable, sys.executable)
    root = tmp_path / "data"
    root.mkdir()
    inv = w.discover(root)
    inv["device"]["state"] = "unavailable"
    for key in ("nef", "physical_replay") if model == w.DNAI else ("nef",):
        path = root / inv["artifacts"][model][key]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for value in inv["spot_usb_files"].values():
        path = Path(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert w.research_usb_issues(inv, model)
    assert not w.research_usb_issues(inv, model, require_device=False)
    args = tmp_path / "repo", inv, model, w.RESEARCH, w.NPU, str(tmp_path)
    _, check = w.make_job(*args, preflight=True)
    _, live = w.make_job(*args)
    assert check.action == w.PREFLIGHT and not check.hardware_requested
    assert "radiation_edge_ai.research_usb_batch" in check.argv and "--execute" not in check.argv
    assert check.output != live.output and live.hardware_requested and "--execute" in live.argv
    assert check.assay_id == live.assay_id == model
    inv["runtimes"]["plus"] = None
    assert w.research_usb_issues(inv, model, require_device=False)


@pytest.mark.parametrize(("mode", "backend", "resume"), [
    (w.FROZEN, w.NPU, False), (w.RESEARCH, w.ONNX, False), (w.RESEARCH, w.NPU, True),
])
def test_check_rejects_non_usb_or_resume(tmp_path, mode, backend, resume):
    with pytest.raises(ValueError, match="KL720 input checks"):
        w.make_job(tmp_path, {}, w.NASA, mode, backend, resume=resume, preflight=True)


def test_example_selects_kl720_without_starting_or_switching_model(tmp_path, monkeypatch):
    view = Mock(current=w.RESNET16, data=tmp_path, busy=False)
    path = tmp_path / "example.csv"
    prepare = Mock(return_value=path)
    monkeypatch.setattr("radiation_edge_ai.research_desktop.prepare_example", prepare)
    Workspace.use_kl720_example(view)
    prepare.assert_called_once_with(tmp_path, w.RESNET16)
    view.source.set.assert_called_once_with(str(path))
    view.mode.set.assert_called_once_with(w.RESEARCH)
    view.backend.set.assert_called_once_with(w.NPU)
    view.submit.assert_not_called()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return w.sha256(path)


def batch(folder, *, live):
    model = w.NASA
    shared = {"model": model, "nef_sha256": w.catalogue()[model]["artifacts"]["nef"][1]}
    key = review.RESEARCH_EXAMPLES[model]["item_id"]
    item = {"item_id": key, "fitc_sha256": "fitc", "dapi_sha256": "dapi"}
    row = {"item_id": key, "tensor_sha256": "tensor", "tensor_bytes_sha256": "bytes", "input": item}
    plan = {"schema": "research_usb_inputs_v1", **shared, "rows": [row]}
    shared.update(plan_sha256=save(folder / "inputs/plan.json", plan),
                  physical_execution=live, status="complete" if live else "offline_preflight",
                  submitted=int(live), model_uploads=int(live))
    reply = {"item_id": key, "tensor_sha256": "tensor", "packed_sha256": "packed",
             "raw": {"header": {"product_id": 0x720, "inference_number": 0}},
             "output_sha256": hashlib.sha256(b"burden").hexdigest()}
    worker = {"schema": "research_usb_batch_v1", **shared, "rows": [reply] if live else [], "inputs_verified": 1}
    receipt = {"schema": "research_usb_measurements_v1", **shared, "backend": "kl720", "total": 1,
               "transport_receipt_sha256": save(folder / "transport/receipt.json", worker),
               "completed": int(live), "inputs_verified": 1}
    if live:
        case = folder / "case-00000"
        case.mkdir()
        (case / "burden.npy").write_bytes(b"burden")
        (case / "overlay.png").write_bytes(b"overlay")
        files = {p.name: w.sha256(p) for p in case.iterdir()}
        receipt["items"] = [{"item_id": key, "input_bytes_sha256": "bytes", "files": files,
                             "latent_burden": 4.5}]
    return receipt


def test_check_requires_consistent_no_upload_evidence(tmp_path):
    receipt = batch(tmp_path, live=False)
    assert "No device connection" in review.preflight_summary(tmp_path, receipt)
    for field in ("submitted", "model_uploads", "physical_execution", "inputs_verified"):
        with pytest.raises(ValueError):
            review.preflight_summary(tmp_path, {**receipt, field: 2})
    (tmp_path / "transport/receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="record changed"):
        review.preflight_summary(tmp_path, receipt)


def test_registered_match_rechecks_exports_and_pinned_reference(tmp_path, monkeypatch):
    ref = tmp_path / "reference"
    live = tmp_path / "live"
    old = batch(ref, live=True)
    current = batch(live, live=True)
    catalogue = w.catalogue()
    profile = catalogue[w.NASA]["installed_research_smoke"]
    profile.update(receipt="reference/receipt.json", receipt_sha256=save(ref / "receipt.json", old))
    monkeypatch.setattr(review, "catalogue", lambda: catalogue)
    assert "matched" in review.compare_example(live, current, tmp_path)
    assert "Archived" in review.compare_example(ref, old, tmp_path)
    with pytest.raises(ValueError):
        review.compare_example(live, {**current, "physical_execution": False}, tmp_path)
    (live / "case-00000/burden.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="result differs"):
        review.compare_example(live, current, tmp_path)
    (ref / "receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="record changed"):
        review.compare_example(live, current, tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="checkout launcher uses Windows PowerShell")
def test_image_root_inference_preserves_explicit_workspace(tmp_path, monkeypatch):
    import subprocess

    root = tmp_path / "configured workstation"
    images = root / "data"
    images.mkdir(parents=True)
    (root / "models").mkdir()
    gui = root / "envs/research-workspace/Scripts/python.exe"
    gui.parent.mkdir(parents=True)
    gui.touch()
    monkeypatch.setenv("RADEDGE_DATA_ROOT", str(images))
    monkeypatch.setenv("RADEDGE_KL720_PYTHON", str(root / "missing-plus.exe"))
    script = Path(__file__).resolve().parents[1] / "scripts/windows/start_radedge_desktop.ps1"

    def discover(*args):
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                   "-Python", sys.executable, "-Discover", *args]
        return Path(json.loads(subprocess.check_output(command, timeout=30))["data_root"])

    assert discover() == root
    assert discover("-DataRoot", str(images)) == images
    (images / "models").mkdir()
    assert discover() == images
