"""Check saved KL720 examples and comparisons after rebinding the receipt digests."""

import hashlib
import json

import pytest

from radiation_edge_ai import research_compare as pair
from radiation_edge_ai import research_kl720_review as review
from radiation_edge_ai.research_session_proof import SESSION_FIELDS, upload_verified
from test_kl720_workspace import batch, save
from test_research_compare import paired_fixture


def test_complete_measurement_timing_rejects_bad_offset(tmp_path):
    from radiation_edge_ai.research_desktop import physical_timings

    host = batch(tmp_path / "live", live=True)
    path = tmp_path / "live/transport/receipt.json"
    worker = pair.load(path)
    worker["rows"][0]["raw"]["header"]["inference_number"] = 7
    worker["inference_start"] = 7
    host["transport_receipt_sha256"] = save(path, worker)
    with pytest.raises(ValueError, match="reply sequence"):
        physical_timings(path.parents[1], host)


@pytest.fixture(params=["example", "comparison"])
def saved_job(tmp_path, monkeypatch, request):
    """Exercise each real reader on fresh synthetic files with consistent hashes."""
    if request.param == "example":
        ref = tmp_path / "reference"
        old = batch(ref, live=True)
        catalogue = review.catalogue()
        catalogue[old["model"]]["installed_research_smoke"].update(
            receipt="reference/receipt.json", receipt_sha256=save(ref / "receipt.json", old)
        )
        monkeypatch.setattr(review, "catalogue", lambda: catalogue)
        folder = tmp_path / "live"
        host = batch(folder, live=True)
    else:
        cpu, folder = paired_fixture(tmp_path, monkeypatch)
        host = pair.load(folder / "receipt.json")
    transport = folder / "transport/receipt.json"
    worker = pair.load(transport)

    def read():
        host["transport_receipt_sha256"] = save(transport, worker)
        digest = save(folder / "receipt.json", host)
        if request.param == "example":
            result = review.compare_example(folder, pair.load(folder / "receipt.json"), tmp_path)
            assert "matched" in result
        else:
            result = pair.compare(
                cpu, folder, tmp_path / "pair", tmp_path,
                left_sha256=pair.sha256_file(cpu / "receipt.json"), right_sha256=digest,
            )
            assert result["status"] == "complete"

    return host, worker, read


@pytest.mark.parametrize("start,host_count", [
    (None, None), (0, None), (7, 1), (7, 7), (7, True), (7, 1.0),
])
def test_readers_check_offsets_and_host_counts(saved_job, start, host_count):
    host, worker, read = saved_job
    if start is None:
        host["inference_start"] = worker["inference_start"] = 0
    else:
        decoder = {"synthetic.py": "d" * 64}
        worker.update(
            session_id="a" * 32, request_id=f"{start+1:032x}", load_request_id=f"{1:032x}",
            decoder_files_sha256=decoder,
            decoder_sha256=hashlib.sha256(json.dumps(decoder, sort_keys=True).encode()).hexdigest(),
            session_uploads=1, session_connections=1, inference_start=start,
            session_submitted=start + 1, session_verified_replies=start + 1,
            submitted=1, replies_received=1, verified_replies=1, resident_reused=start > 0,
            model_uploads=int(start == 0), device_connections=int(start == 0),
        )
        row = worker["rows"][0]
        row["inference_number"] = row["raw"]["header"]["inference_number"] = start
        host.update({k: worker[k] for k in SESSION_FIELDS})
    if host_count is not None:
        host["submitted"] = host_count
    if host_count is None or (type(host_count) is int and host_count == 1):
        read()
    else:
        with pytest.raises(ValueError):
            read()


@pytest.mark.parametrize(
    "target,key,value",
    [
        ("worker", "inference_start", -1),
        ("worker", "inference_start", "0"),
        ("worker", "inference_start", False),
        ("host", "inference_start", 7),
        ("host", "inference_start", 0.0),
        ("host", "inference_start", False),
        ("row", "inference_number", 7),
        ("row", "inference_number", False),
        ("header", "inference_number", 1),
        ("header", "inference_number", False),
        ("worker", "load_request_id", "1" * 32),
        ("host", "resident_reused", False),
        ("host", "session_id", "a" * 32),
        ("worker", "model_uploads", True),
        ("worker", "device_connections", 0),
    ],
)
def test_readers_reject_inconsistent_one_shot(saved_job, target, key, value):
    host, worker, read = saved_job
    row = worker["rows"][0]
    records = dict(host=host, worker=worker, row=row, header=row["raw"]["header"])
    records[target][key] = value
    with pytest.raises(ValueError, match="Incomplete physical|transport provenance"):
        read()


@pytest.mark.parametrize("uploads", [0, 1])
def test_matching_nonzero_header_and_offset_need_resident_proof(saved_job, uploads):
    host, worker, read = saved_job
    host["model_uploads"] = worker["model_uploads"] = uploads
    worker["inference_start"] = 7
    row = worker["rows"][0]
    row["inference_number"] = row["raw"]["header"]["inference_number"] = 7
    with pytest.raises(ValueError, match="Incomplete physical|transport provenance"):
        read()


@pytest.mark.parametrize("bad_second", [0, 2, True], ids=["duplicate", "skipped", "boolean"])
def test_every_header_required_even_without_legacy_row_ordinals(bad_second):
    rows = [{"raw": {"header": {"product_id": 0x720, "inference_number": i}}} for i in range(9)]
    worker = dict(model_uploads=1, submitted=9, rows=rows)
    assert upload_verified(worker)
    rows[1]["raw"]["header"]["inference_number"] = bad_second
    assert not upload_verified(worker)


@pytest.mark.parametrize("mutation", [
    "control", "missing_hash", "empty_hash", "missing_schema", "wrong_schema",
    "unknown_status", "malformed_item", "missing_table", "missing_table_hash", "start_7", "start_7_missing_hash",
    "failed_worker", "worker_offline", "host_offline", "worker_model", "model_id",
    "plan_digest", "plan_id", "plan_tensor", "plan_model", "unregistered_nef",
    "wrong_total", "bool_completed", "missing_submitted", "missing_plan_hash",
])
def test_desktop_only_remembers_completed_usb_evidence(tmp_path, mutation):
    from unittest.mock import Mock

    from radiation_edge_ai.research_desktop import Workspace

    host = batch(tmp_path, live=True)
    plan_path = tmp_path / "inputs/plan.json"
    transport = tmp_path / "transport/receipt.json"
    plan, worker = pair.load(plan_path), pair.load(transport)
    row = worker["rows"][0]
    row["send_receive_ms"] = 2.0
    table = tmp_path / "measurements.csv"
    table.write_text("item_id,latent_burden\n" + row["item_id"] + ",4.5\n")
    host["outputs"] = {"measurements.csv": pair.sha256_file(table)}
    if mutation == "missing_schema":
        del host["schema"]
    elif mutation == "wrong_schema":
        host["schema"] = "unexpected"
    elif mutation == "unknown_status":
        host["status"] = "done"
    elif mutation == "malformed_item":
        host["items"] = [None]
    elif mutation == "missing_table":
        table.unlink()
    elif mutation == "missing_table_hash":
        host["outputs"] = {}
    elif mutation.startswith("start_7"):
        worker["inference_start"] = row["raw"]["header"]["inference_number"] = 7
    elif mutation == "failed_worker":
        worker["status"] = "failed"
    elif mutation == "worker_offline":
        worker["physical_execution"] = False
    elif mutation == "host_offline":
        host["physical_execution"] = False
    elif mutation == "worker_model":
        worker["model"] = pair.SPOT
    elif mutation == "model_id":
        worker["model_id"] = pair.MODEL_IDS[pair.SPOT]
    elif mutation == "plan_model":
        plan["model"] = pair.SPOT
    elif mutation == "plan_id":
        plan["rows"][0]["item_id"] = "different"
    elif mutation == "plan_tensor":
        plan["rows"][0]["tensor_sha256"] = "different"
    elif mutation == "unregistered_nef":
        host["nef_sha256"] = worker["nef_sha256"] = plan["nef_sha256"] = "a" * 64
    elif mutation == "wrong_total":
        host["total"] = 7
    elif mutation == "bool_completed":
        host["completed"] = True
    elif mutation == "missing_submitted":
        del host["submitted"]

    # Reseal related files so only the inconsistency under test is left.
    host["plan_sha256"] = worker["plan_sha256"] = save(plan_path, plan)
    if mutation == "plan_digest":
        worker["plan_sha256"] = "a" * 64
    elif mutation == "missing_plan_hash":
        del host["plan_sha256"]
    host["transport_receipt_sha256"] = save(transport, worker)
    if mutation.endswith("missing_hash"):
        del host["transport_receipt_sha256"]
    elif mutation == "empty_hash":
        host["transport_receipt_sha256"] = ""
    save(tmp_path / "receipt.json", host)

    view = Mock(data=tmp_path)
    view.table.get_children.return_value = ()
    Workspace.review(view, tmp_path)
    if mutation == "control":
        view.error.assert_not_called()
        view.remember_review.assert_called_once_with(tmp_path)
        view.table.insert.assert_called_once()
        assert "verified replies 1" in view.timing.configure.call_args.kwargs["text"]
    else:
        view.error.assert_called_once()
        view.remember_review.assert_not_called()
        view.table.insert.assert_not_called()


@pytest.mark.parametrize("mutation", ["control", "counts", "field", "window", "origin", "ordinal"])
def test_saved_dnai_requires_nine_ordered_replies_per_field(tmp_path, mutation):
    # Historical one-shot replies had raw ordinals only.
    key = review.RESEARCH_EXAMPLES[review.DNAI]["item_id"]
    nef = review.catalogue()[review.DNAI]["artifacts"]["nef"][1]
    shared = dict(model=review.DNAI, nef_sha256=nef)
    staged, replies = [], []
    for i in range(9):
        row = dict(item_id=f"w{i}", tensor_sha256=f"tensor-{i}")
        staged.append(dict(**row, field_index=0, field_id=key, window_index=i,
                           y=i // 3 * 256, x=i % 3 * 256))
        replies.append(dict(**row, raw=dict(header=dict(product_id=0x720, inference_number=i))))
    if mutation == "field":
        staged[7]["field_id"] = "other"
    elif mutation == "window":
        staged[7]["window_index"] = 8
    elif mutation == "origin":
        staged[7]["x"] = 0
    elif mutation == "ordinal":
        replies[7]["raw"]["header"]["inference_number"] = 6
    plan = dict(schema="research_usb_inputs_v1", **shared, fields=[dict(input=dict(item_id=key))],
                rows=staged)
    shared.update(plan_sha256=save(tmp_path / "inputs/plan.json", plan), status="complete",
                  submitted=9, physical_execution=True, model_uploads=1)
    worker = dict(schema="research_usb_batch_v1", **shared, rows=replies)
    host = dict(schema="research_usb_measurements_v1", backend="kl720", **shared,
                transport_receipt_sha256=save(tmp_path / "transport/receipt.json", worker),
                completed=1, total=1, total_windows=9, items=[dict(item_id=key, windows=9)])
    if mutation == "counts":
        host["total_windows"] = 1
    if mutation == "control":
        assert len(review.completed_transport(tmp_path, host)["rows"]) == 9
        assert review._example(tmp_path, host, review.DNAI)[0]["item_id"] == key
    else:
        with pytest.raises(ValueError):
            review.completed_transport(tmp_path, host)
