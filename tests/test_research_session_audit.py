"""Read-only KL720 session audits on synthetic exports. All arrays are opaque bytes."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from test_research_session_transport import descriptors
from radiation_edge_ai import cli
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT, catalogue
from radiation_edge_ai.hardware.spotiflow_plus import DLL_SHA
from radiation_edge_ai.research_session_audit import verify_session
from radiation_edge_ai.research_usb_worker import FIELD_OFFSETS, MODEL_IDS


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (value if isinstance(value, str) else json.dumps(value, sort_keys=True)).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def export(root, start=0, images=1, *, session=1, model=SPOT, decoder="d", runtime="3.2.0"):
    """File indices restart per batch. Neural ordinals continue within the session."""
    folder = root / f"batch-{session}-{start}"
    inputs, usb = folder / "inputs", folder / "transport"
    rows, replies, items, fields = [], [], [], []
    table = ["item_id,valid_fibers,windows" if model == DNAI else "item_id,crop_count,target_count"]
    for i in range(images):
        item_id = f"cell-{start}-{i}"
        source = dict(item_id=item_id, sample_id="A", source_id="sample", image_sha256="1" * 64)
        case = folder / f"case-{i:05d}"
        files = {"overlay.png": save(case / "overlay.png", item_id)}
        item = dict(item_id=item_id, files=files, overlay=case.name + "/overlay.png")
        windows = []
        for w, (y, x) in enumerate(FIELD_OFFSETS if model == DNAI else [(0, 0)]):
            index = len(rows)
            number = start + index
            tensor, output = f"input-{index:05d}.npy", f"output-{index:05d}.npy"
            value = f"output-{number}"
            raw = usb / f"{index:05d}.bin"
            allocation = dict(path=str(raw), sha256=save(raw, f"raw-{number}"), size_bytes=raw.stat().st_size)
            header = dict(inference_number=number, product_id=0x720, crop_number=0,
                          num_output_node=1 if model == DNAI else 2)
            digest = save(inputs / tensor, f"input-{number}")
            staged = dict(tensor=tensor, tensor_sha256=digest, tensor_bytes_sha256=digest)
            if model == DNAI:
                staged.update(item_id=f"field-{i:05d}-window-{w:02d}", field_id=item_id,
                              field_index=i, window_index=w, y=y, x=x)
                logits = f"logits/00_{w:02d}_field.npy"
                windows.append(dict(index=w, y=y, x=x, inference_number=number, logits_file=logits,
                                    logits_sha256=save(case / logits, value), tensor_bytes_sha256=digest,
                                    raw_sha256=allocation["sha256"]))
            else:
                source.update(mask_sha256="2" * 64, target_label=1)
                staged.update(item_id=item_id, input=source)
                item.update(**source, tensor_bytes_sha256=digest, crop_count=3, target_count=2)
                files.update({"heads.npy": save(case / "heads.npy", value),
                              "points.csv": save(case / "points.csv", "item_id,point_index,in_target\n" + "".join(
                                  f"{item_id},{j},{j < 2}\n" for j in range(3)))})
            rows.append(staged)
            replies.append(dict(item_id=staged["item_id"], inference_number=number, tensor_sha256=digest,
                                packed_sha256="3" * 64, output=output, output_sha256=save(usb / output, value),
                                raw=dict(header=header, allocation=allocation)))
        if model == DNAI:
            fields.append(dict(input=source))
            files["windows.json"] = save(case / "windows.json", windows)
            for name in ("classes.png", "fibers.csv", "probabilities.npy"):
                files[name] = save(case / name, name)
            item.update(input=source, valid_fibers=3, windows=9)
            item["case_sha256"] = save(case / "case.json", item)
        items.append(item)
        table.append(f"{item_id},3,{9 if model == DNAI else 2}")

    outputs = {"measurements.csv": save(folder / "measurements.csv", "\n".join(table) + "\n")}
    if model == DNAI:
        samples = f"sample_id,source_id,images,mean_valid_fibers\nA,sample,{images},3\n"
        outputs["sample_measurements.csv"] = save(folder / "sample_measurements.csv", samples)
    common = dict(model=model, nef_sha256=catalogue()[model]["artifacts"]["nef"][1])
    plan = dict(schema="research_usb_inputs_v1", **common, rows=rows)
    if fields:
        plan["fields"] = fields
    count = len(rows)
    common.update(status="complete", physical_execution=True, model_uploads=int(start == 0),
                  submitted=count, plan_sha256=save(inputs / "plan.json", plan))
    worker = dict(schema="research_usb_batch_v1", rows=replies, runtime=runtime, dll_sha256=DLL_SHA,
                  version=0x8B28 if model == DNAI else 1, descriptors=descriptors(model),
                  last_received=dict(item_id=replies[-1]["item_id"], index=count-1, raw=replies[-1]["raw"]),
                  model_id=MODEL_IDS[model], verified_replies=count, replies_received=count,
                  device=dict(kn_number="0x777", product_id=0x720),
                  system=dict(kn_number="0x777", firmware_version="2.2.0-build.615"))
    if session:
        files = {"decoder.py": decoder * 64}
        worker.update(decoder_files_sha256=files, send_attempts=count,
                      connection_attempts=int(start == 0), model_upload_attempts=int(start == 0))
        common.update(session_id=f"{session:032x}", request_id=f"{session:016x}{start:016x}",
                      load_request_id=f"{session:016x}{0:016x}", inference_start=start,
                      session_uploads=1, session_connections=1, resident_reused=start > 0,
                      device_connections=int(start == 0), session_submitted=start + count,
                      session_verified_replies=start + count,
                      decoder_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
    pin = save(usb / "receipt.json", dict(**worker, **common))
    save(folder / "receipt.json", dict(schema="research_usb_measurements_v1", backend="kl720",
                                      **common, completed=images, total=images, items=items, outputs=outputs,
                                      transport_receipt_sha256=pin))
    return folder


@pytest.mark.parametrize("model", [NASA, RESNET16])
def test_burden_tables_cannot_disagree_with_neural_scalar(tmp_path, model):
    import numpy as np

    folder = export(tmp_path, session=0)
    case = folder / "case-00000"
    plan, transport, host = [folder / name for name in ("inputs/plan.json", "transport/receipt.json", "receipt.json")]
    inputs, worker, record = (json.loads(file.read_bytes()) for file in (plan, transport, host))
    for obj in (inputs, worker, record):
        obj.update(model=model, nef_sha256=catalogue()[model]["artifacts"]["nef"][1])
    output = folder / "transport/output-00000.npy"
    np.save(output, np.full((1, 1, 1, 1), 0.25, dtype=np.float32))
    shutil.copy(output, case / "burden.npy")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    row = worker["rows"][0]
    row["raw"]["header"]["num_output_node"] = 1
    row["output_sha256"] = digest
    worker["last_received"]["raw"] = row["raw"]
    worker.update(version=0x8B29 if model == NASA else 1, model_id=MODEL_IDS[model], descriptors=descriptors(model))
    record["plan_sha256"] = worker["plan_sha256"] = save(plan, inputs)
    record["transport_receipt_sha256"] = save(transport, worker)
    item = record["items"][0]
    item.update(input_bytes_sha256=item["tensor_bytes_sha256"],
                files={"overlay.png": item["files"]["overlay.png"], "burden.npy": digest})
    for value in (0.25, 9876.0, 10**400):
        item["latent_burden"] = value
        record["outputs"] = {
            "measurements.csv": save(folder / "measurements.csv", f"item_id,latent_burden\ncell-0-0,{value}\n"),
            "sample_measurements.csv": save(folder / "sample_measurements.csv",
                                            f"sample_id,source_id,images,mean_latent_burden\nA,sample,1,{value}\n"),
        }
        save(host, record)
        result = verify_session([folder])
        assert result["ok"] == (value == 0.25), result
        if value == 9876.0:
            assert result["errors"][0]["field"] == "case-00000/burden.npy"


def test_mixed_batches_and_automatic_retirement(tmp_path):
    batches = [export(tmp_path, images=2)] + [export(tmp_path, n) for n in range(2, 33)]
    fresh = export(tmp_path, session=2)
    report = verify_session([fresh, *reversed(batches)])
    assert report["ok"] and report["status"] == "verified" and not report["errors"]
    assert sorted((s["batches"], s["images"], s["tensors"], s["uploads"], s["cleanup"])
                  for s in report["sessions"]) == [(1, 1, 1, 1, "unknown"), (32, 33, 33, 1, "unknown")]
    # A 33rd batch cannot continue the same owner.
    assert verify_session([*batches, export(tmp_path, 33)])["status"] == "contradictory"


def test_dnai_counts_fields_and_verifies_separate_logit_copies(tmp_path):
    first = export(tmp_path, model=DNAI)
    second = export(tmp_path, 9, model=DNAI)
    result = verify_session([first, second])
    assert result["ok"], result["errors"]
    session, = result["sessions"]
    assert (session["model"], session["batches"], session["images"], session["tensors"]) == (DNAI, 2, 2, 18)
    (second / "case-00000/logits/00_08_field.npy").write_bytes(b"overwritten")
    assert verify_session([first, second])["status"] == "contradictory"


def test_legacy_cli_is_read_only_and_requires_no_plus(tmp_path, monkeypatch, capsys):
    folder = export(tmp_path, session=0)
    monkeypatch.setitem(sys.modules, "kp", None)

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    args = ["verify-session", str(folder), "--json"]
    assert cli.main(args) == 0
    session, = json.loads(capsys.readouterr().out)["sessions"]
    assert session["session_id"] is None and session["cleanup"] == "unknown"
    assert before == snapshot()
    (folder / "measurements.csv").unlink()
    assert cli.main(args) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "incomplete"


@pytest.mark.parametrize("damage", ["missing_load", "gap", "duplicate", "overlap", "decoder", "runtime",
                                    "reordered", "swapped", "raw", "escape", "load_id"])
def test_locates_bad_or_incomplete_evidence(tmp_path, damage):
    first = export(tmp_path, images=2 if damage == "overlap" else 1)
    second = export(tmp_path, 2 if damage == "gap" else 1, images=2,
                    decoder="e" if damage == "decoder" else "d",
                    runtime="3.2.1" if damage == "runtime" else "3.2.0")
    jobs = [first, second]
    if damage == "missing_load":
        jobs = [second]
    elif damage == "swapped":
        shutil.copyfile(second / "transport/output-00001.npy", second / "transport/output-00000.npy")
    elif damage == "raw":
        (second / "transport/00001.bin").write_bytes(b"changed")
    elif damage in ("escape", "reordered", "load_id", "duplicate"):
        # Reseal changed files so these tests cannot pass on a stale receipt digest.
        host_path, worker_path = second / "receipt.json", second / "transport/receipt.json"
        host, worker = json.loads(host_path.read_bytes()), json.loads(worker_path.read_bytes())
        if damage == "escape":
            host["outputs"]["../outside.csv"] = save(tmp_path / "outside.csv", "unrelated")
        elif damage == "reordered":
            worker["rows"].reverse()
        elif damage == "duplicate":
            third = export(tmp_path, 3)
            jobs.append(third)
            worker["request_id"] = host["request_id"] = json.loads((third / "receipt.json").read_bytes())["request_id"]
        else:
            worker["load_request_id"] = host["load_request_id"] = "c" * 32
        host["transport_receipt_sha256"] = save(worker_path, worker)
        save(host_path, host)

    result = verify_session(jobs)
    assert not result["ok"]
    assert result["status"] == ("incomplete" if damage in ("gap", "missing_load") else "contradictory")
    assert any(Path(e["path"]) == jobs[-1] and e["field"] and e["message"]
               for e in result["errors"]), result


def test_unmasked_spot_has_empty_assignment_and_no_target_count(tmp_path):
    folder = export(tmp_path)
    plan, transport, host = (folder / p for p in ("inputs/plan.json", "transport/receipt.json", "receipt.json"))
    inputs, worker, record = (json.loads(f.read_bytes()) for f in (plan, transport, host))
    item = record["items"][0]
    for row in (inputs["rows"][0]["input"], item):
        row.update(mask_sha256="", mask="", target_label=None)
    item["target_count"] = None
    item["files"]["points.csv"] = save(
        folder / "case-00000/points.csv",
        "item_id,point_index,in_target\n" + "".join(f"cell-0-0,{i},\n" for i in range(3)))
    record["outputs"]["measurements.csv"] = save(
        folder / "measurements.csv", "item_id,crop_count,target_count\ncell-0-0,3,\n")
    record["plan_sha256"] = worker["plan_sha256"] = save(plan, inputs)
    record["transport_receipt_sha256"] = save(transport, worker)
    save(host, record)
    assert verify_session([folder])["ok"]


@pytest.mark.parametrize("name", ["heads.npy", "points.csv"])
def test_resealed_case_must_match_physical_result(tmp_path, name):
    batch = export(tmp_path)
    file = batch / "receipt.json"
    host = json.loads(file.read_bytes())
    changed = "alternative" if name == "heads.npy" else "item_id,point_index,in_target\n"
    host["items"][0]["files"][name] = save(batch / "case-00000" / name, changed)
    save(file, host)
    report = verify_session([batch])
    assert report["status"] == "contradictory"
    assert report["errors"][0]["field"] == "case-00000/" + name


def test_missing_upload_cannot_borrow_another_sessions_request(tmp_path):
    other = export(tmp_path, session=2)
    warm = export(tmp_path, 1)
    host, transport = warm / "receipt.json", warm / "transport/receipt.json"
    record, worker = (json.loads(p.read_bytes()) for p in (host, transport))
    foreign = json.loads((other / "receipt.json").read_bytes())["request_id"]
    record["load_request_id"] = worker["load_request_id"] = foreign
    record["transport_receipt_sha256"] = save(transport, worker)
    save(host, record)
    for order in ([other, warm], [warm, other]):
        report = verify_session(order)
        assert report["status"] == "contradictory"
        assert any(e["field"] == "load_request_id" and Path(e["path"]) == warm for e in report["errors"])


@pytest.mark.parametrize("fault", ["missing_tensor_pins", "device", "heads", "duplicate_header", "sample_mean",
                                   "firmware", "empty_input", "empty_raw"])
def test_jointly_resealed_records_still_require_consistency(tmp_path, fault):
    folder = export(tmp_path, model=DNAI if fault == "sample_mean" else SPOT)
    plan, transport, host = (folder / p for p in ("inputs/plan.json", "transport/receipt.json", "receipt.json"))
    inputs, worker, record = (json.loads(f.read_bytes()) for f in (plan, transport, host))
    if fault == "missing_tensor_pins":
        del inputs["rows"][0]["tensor_sha256"], worker["rows"][0]["tensor_sha256"]
    elif fault == "empty_raw":
        allocation = worker["rows"][0]["raw"]["allocation"]
        allocation.update(sha256=save(folder / "transport/00000.bin", ""), size_bytes=0)
        worker["last_received"]["raw"]["allocation"] = allocation
    elif fault == "empty_input":
        digest = save(folder / "inputs/input-00000.npy", "")
        inputs["rows"][0]["tensor_sha256"] = worker["rows"][0]["tensor_sha256"] = digest
    elif fault == "firmware":
        worker["system"]["firmware_version"] = True
    elif fault == "device":
        worker["device"]["product_id"] = 0
    elif fault == "heads":
        worker["rows"][0]["raw"]["header"]["num_output_node"] = 1
    elif fault == "sample_mean":
        record["outputs"]["sample_measurements.csv"] = save(
            folder / "sample_measurements.csv", "sample_id,source_id,images,mean_valid_fibers\nA,sample,1,4\n")
    else:
        record["outputs"]["measurements.csv"] = save(
            folder / "measurements.csv", "item_id,crop_count,crop_count,target_count\ncell-0-0,4,3,2\n")
    record["plan_sha256"] = worker["plan_sha256"] = save(plan, inputs)
    record["transport_receipt_sha256"] = save(transport, worker)
    save(host, record)
    assert verify_session([folder])["status"] == "contradictory"


@pytest.mark.parametrize("edit", ["host", "transport", "integral_scale"])
def test_legacy_copy_does_not_become_an_independent_upload(tmp_path, capsys, edit):
    first = export(tmp_path, session=0)
    copy = shutil.copytree(first, tmp_path / "copy")
    assert verify_session([first, copy])["status"] == "contradictory"
    host = copy / "receipt.json"
    if edit == "host":
        host.write_bytes(host.read_bytes() + b"\n")
    else:
        transport = copy / "transport/receipt.json"
        record = json.loads(host.read_bytes())
        data = json.loads(transport.read_bytes())
        if edit == "integral_scale":
            quant = data["descriptors"]["input"]["quantization_parameters"]["data"]
            scale = quant["quantized_fixed_point_descriptor_list"]["0"]["scale"]
            assert type(scale["value"]) is float and scale["value"] == 1.0
            scale["value"] = 1
        record["transport_receipt_sha256"] = save(transport, json.dumps(data, indent=2))
        save(host, record)
    assert verify_session([copy])["ok"]
    code = cli.main(["verify-session", str(first), str(copy), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (code, report["status"], report["ok"]) == (3, "contradictory", False)
    group, = report["sessions"]
    assert group["uploads"] == group["batches"] == group["images"] == group["tensors"] == 1
    assert any(e["field"] == "transport/receipt.json" and e["path"] == str(copy) for e in report["errors"])


def test_independent_legacy_transports_can_repeat_the_same_input(tmp_path):
    first = export(tmp_path, session=0)
    repeat = export(tmp_path / "separate", session=0)
    assert (first / "inputs/input-00000.npy").read_bytes() == (repeat / "inputs/input-00000.npy").read_bytes()
    assert (first / "transport/receipt.json").read_bytes() != (repeat / "transport/receipt.json").read_bytes()
    report = verify_session([first, repeat])
    assert report["ok"] and len(report["sessions"]) == 2
