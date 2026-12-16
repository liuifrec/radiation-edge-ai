"""One-shot and successive physical batch evidence checks, without PLUS imports."""

import hashlib
import json
import re


def read_json(blob):
    """Reject ambiguous evidence before comparing any reported values."""
    def unique(pairs):
        record = {}
        for key, value in pairs:
            if key in record:
                raise ValueError(f"Duplicate JSON key: {key}")
            record[key] = value
        return record

    def invalid(value):
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(blob, object_pairs_hook=unique, parse_constant=invalid)


def _counter(value, expected):
    # Python compares False and 0 (and True and 1) as equal.
    return type(value) is int and value == expected


def _one_shot(record):
    return (
        not RESIDENT_ONLY.intersection(record)
        and _counter(record.get("model_uploads"), 1)
        and _counter(record.get("device_connections", 1), 1)
        and _counter(record.get("inference_start", 0), 0)
    )


def _replies(worker, start, *, resident):
    rows = worker["rows"]
    if not isinstance(rows, list) or not rows:
        return False
    for index, row in enumerate(rows, start):
        header = row["raw"]["header"]
        # Historical one-shot runs recorded only the raw header. Resident
        # runs must also carry a matching ordinal on every transport row.
        number = row["inference_number"] if resident else row.get("inference_number", index)
        if not (
            _counter(header["product_id"], 0x720)
            and _counter(header["inference_number"], index)
            and _counter(number, index)
        ):
            return False
    return True


def upload_verified(worker, receipt=None):
    """Check one job's upload and reply evidence. This does not audit prior jobs."""
    counters = ("submitted", "replies_received", "verified_replies")
    try:
        if "session_id" not in worker:
            records = (worker,) if receipt is None else (worker, receipt)
            if not all(_one_shot(record) for record in records):
                return False
            if "rows" not in worker:
                # A standalone upload check can precede inference.
                return receipt is None and not any(k in worker for k in counters)
            count = len(worker["rows"])
            return _replies(worker, 0, resident=False) and all(
                _counter(record[key], count)
                for record in records
                for key in counters
                if key in record
            )
        start = worker["inference_start"]
        count = worker["submitted"]
        reused = worker["resident_reused"]
        return (
            all(
                re.fullmatch("[0-9a-f]{32}", worker[k])
                for k in ("request_id", "session_id", "load_request_id")
            )
            and re.fullmatch("[0-9a-f]{64}", worker["decoder_sha256"]) is not None
            and worker["decoder_sha256"]
            == hashlib.sha256(
                json.dumps(worker["decoder_files_sha256"], sort_keys=True).encode()
            ).hexdigest()
            and type(start) is int
            and start >= 0
            and type(count) is int
            and count > 0
            and _counter(worker["session_connections"], 1)
            and _counter(worker["session_uploads"], 1)
            and _counter(worker["session_submitted"], start + count)
            and _counter(worker["session_verified_replies"], start + count)
            and _counter(worker["verified_replies"], count)
            and _counter(worker["replies_received"], count)
            and len(worker["rows"]) == count
            and reused is (start > 0)
            and (worker["request_id"] != worker["load_request_id"]) == reused
            and _counter(worker["model_uploads"], int(not reused))
            and _counter(worker["device_connections"], int(not reused))
            and _replies(worker, start, resident=True)
            and (
                receipt is None
                or (
                    all(
                        type(receipt[k]) is type(worker[k]) and receipt[k] == worker[k]
                        for k in SESSION_FIELDS
                    )
                    and all(_counter(receipt[k], count) for k in counters if k in receipt)
                )
            )
        )
    except (AttributeError, KeyError, TypeError):
        return False


def verified_start(worker, receipt):
    """Return the proven starting ordinal of this saved job, or None if invalid."""
    if not upload_verified(worker, receipt):
        return None
    # Host completion counts acquisitions. The transport counts tensors,
    # including all nine windows within each DNAi field.
    items = receipt.get("items")
    if not isinstance(items, list) or not items:
        return None
    if not all(_counter(receipt.get(k), len(items)) for k in ("completed", "total")):
        return None
    if any(not _counter(record[k], len(worker["rows"]))
           for record in (receipt, worker)
           for k in ("inputs_verified", "total_windows") if k in record):
        return None
    return worker.get("inference_start", 0)


SESSION_FIELDS = (
    "request_id",
    "session_id",
    "load_request_id",
    "decoder_sha256",
    "inference_start",
    "session_uploads",
    "device_connections",
    "session_connections",
    "resident_reused",
    "session_submitted",
    "session_verified_replies",
    "model_uploads",
)

RESIDENT_ONLY = set(SESSION_FIELDS).difference(
    {"device_connections", "inference_start", "model_uploads"}
) | {"decoder_files_sha256"}
