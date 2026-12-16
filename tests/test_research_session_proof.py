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


@pytest.mark.parametrize("start", [None, 0, 7], ids=["explicit-zero", "new-session", "reused"])
def test_readers_preserve_zero_and_proven_resident_offsets(saved_job, start):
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
