import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from radiation_edge_ai import research_assay_batch as cpu
from radiation_edge_ai import research_compare as pair
from radiation_edge_ai import research_usb_batch as device


def test_threshold_free_point_distances_in_pixels():
    left = np.array([[0.0, 0.0], [3.0, 0.0]])
    assert pair.nearest_distances(left, left) == (0.0, 0.0)
    assert pair.nearest_distances(left[:1], np.array([[3.0, 4.0]])) == (5.0, 5.0)
    assert pair.nearest_distances(left[:0], left) == (None, None)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def paired_fixture(root, monkeypatch):
    """Temporary manufactured receipts exercise the physical schema without a device."""

    class CPUFixture:
        def __init__(self, model, _root):
            self.identity = {"graph_sha256": cpu.GRAPHS[model][1], "provider": ["CPUExecutionProvider"]}

        def infer(self, _):
            return np.full((1, 1), 0.5, np.float32)

    monkeypatch.setattr(cpu, "CPU", CPUFixture)
    folder = root / "microscopy"
    folder.mkdir()
    write(folder / "acquisition.json", {"sample_id": "A", "source_id": "source"})
    for channel in ("fitc", "dapi"):
        (folder / channel).mkdir()
        np.save(folder / channel / "cell.npy", np.arange(36, dtype=np.uint16).reshape(6, 6))
    A, B = root / "cpu", root / "device_double"
    model = cpu.RESNET16
    cpu.run(SimpleNamespace(input=folder, out=A, model=model, data_root=root, cancel_file=None, resume=False))
    B.mkdir()
    stage = B / "inputs"
    stage.mkdir()
    transports = B / "transport"
    transports.mkdir()
    inputs = cpu.load_acquisitions(folder, model)
    data = cpu.prepare_burden(cpu.plane(inputs[0], "fitc"), cpu.plane(inputs[0], "dapi"))
    np.save(stage / "input-00000.npy", data)
    row = dict(
        input=inputs[0],
        item_id="cell",
        tensor="input-00000.npy",
        tensor_sha256=pair.sha256_file(stage / "input-00000.npy"),
        tensor_bytes_sha256=cpu.hashlib.sha256(data.tobytes()).hexdigest(),
        preparation_and_stage_ms=1.0,
    )
    nef = pair.catalogue()[model]["artifacts"]["nef"][1]
    plan = {"model": model, "nef_sha256": nef, "schema": "research_usb_inputs_v1", "rows": [row]}
    write(stage / "plan.json", plan)
    np.save(transports / "output-00000.npy", np.full((1, 1, 1, 1), 0.625, np.float32))
    (transports / "00000.bin").write_bytes(b"offline-test-double")
    capture = dict(
        item_id="cell",
        tensor_sha256=row["tensor_sha256"],
        packed_sha256=cpu.hashlib.sha256(pair.neural16.input_buffer(data)).hexdigest(),
        output="output-00000.npy",
        output_sha256=pair.sha256_file(transports / "output-00000.npy"),
        pack_and_stage_ms=2.0,
        send_receive_ms=3.0,
        worker_host_ms=6.0,
        raw={
            "header": {"product_id": 0x720, "inference_number": 0, "crop_number": 0, "num_output_node": 1},
            "allocation": {"sha256": pair.sha256_file(transports / "00000.bin")},
        },
    )
    firmware = {"kn_number": "0x777", "firmware_version": "2.2.0-build.615"}
    unit = {"kn_number": "0x777", "product_id": 0x720}
    historical = root / "test_historical.json"
    write(historical, {"device": unit, "system_info": firmware})
    monkeypatch.setattr(pair, "verified_artifact", lambda *args: historical)
    proof = {
        "status": "complete",
        "model": model,
        "model_id": 32783,
        "physical_execution": True,
        "model_uploads": 1,
        "runtime": "3.2.0",
        "dll_sha256": pair.DLL_SHA,
        "rows": [capture],
        "plan_sha256": pair.sha256_file(stage / "plan.json"),
        "nef_sha256": nef,
        "device": unit,
        "system": firmware,
    }
    write(transports / "receipt.json", proof)
    items, outputs = device.export(model, root, B, plan, proof)
    receipt = {
        "schema": "research_usb_measurements_v1",
        "status": "complete",
        "model": model,
        "backend": "kl720",
        "total": 1,
        "completed": 1,
        "model_uploads": 1,
        "physical_execution": True,
        "items": items,
        "outputs": outputs,
        "plan_sha256": proof["plan_sha256"],
        "nef_sha256": nef,
        "transport_receipt_sha256": pair.sha256_file(transports / "receipt.json"),
    }
    write(B / "receipt.json", receipt)
    return A, B


def test_pair_authenticates_both_reports_and_exports_endpoint_in_units(tmp_path, monkeypatch):
    left, right = paired_fixture(tmp_path, monkeypatch)
    hashes = [pair.sha256_file(folder / "receipt.json") for folder in (left, right)]
    state = pair.compare(left, right, tmp_path / "comparison", tmp_path)
    assert state["status"] == "complete" and len(state["items"]) == 1
    assert [pair.sha256_file(folder / "receipt.json") for folder in (left, right)] == hashes
    with (tmp_path / "comparison/measurements.csv").open(newline="") as f:
        (row,) = csv.DictReader(f)
    assert float(row["foci_per_nucleus_delta"]) == 0.125 and "right_usb_round_trip_ms" in row
    assert (tmp_path / "comparison/sample_means.csv").exists() and (
        tmp_path / "comparison/paired-00000.png"
    ).exists()


def test_pair_rejects_different_normalized_input_or_packet(tmp_path, monkeypatch):
    left, right = paired_fixture(tmp_path, monkeypatch)
    (right / "transport/00000.bin").write_bytes(b"alteration")
    with pytest.raises(ValueError, match="Changed"):
        pair.compare(left, right, tmp_path / "refused", tmp_path)
    assert not (tmp_path / "refused").exists()


def test_pair_rejects_wrong_metadata_or_same_backend(tmp_path, monkeypatch):
    left, right = paired_fixture(tmp_path, monkeypatch)
    plan = pair.load(right / "inputs/plan.json")
    plan["rows"][0]["input"]["source_id"] = "different source"
    write(right / "inputs/plan.json", plan)
    proof = pair.load(right / "transport/receipt.json")
    proof["plan_sha256"] = pair.sha256_file(right / "inputs/plan.json")
    write(right / "transport/receipt.json", proof)
    receipt = pair.load(right / "receipt.json")
    receipt.update(
        plan_sha256=proof["plan_sha256"],
        transport_receipt_sha256=pair.sha256_file(right / "transport/receipt.json"),
    )
    write(right / "receipt.json", receipt)
    with pytest.raises(ValueError, match="metadata"):
        pair.compare(left, right, tmp_path / "refused", tmp_path)
    with pytest.raises(ValueError, match="two research"):
        pair.compare(left, left, tmp_path / "refused", tmp_path)
