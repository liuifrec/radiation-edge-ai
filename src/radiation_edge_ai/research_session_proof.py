"""One-shot and successive physical batch evidence checks, without PLUS imports."""

import hashlib
import json
import re


def upload_verified(worker, receipt=None):
    """Keep one-shot requirements intact. A zero upload requires a bound session."""
    if "session_id" not in worker:
        return (
            worker.get("model_uploads") == 1
            and "resident_reused" not in worker
            and (
                receipt is None
                or (receipt.get("model_uploads") == 1 and "session_id" not in receipt)
            )
        )
    try:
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
            and worker["session_connections"] == worker["session_uploads"] == 1
            and worker["session_submitted"] == worker["session_verified_replies"] == start + count
            and worker["verified_replies"]
            == worker["replies_received"]
            == len(worker["rows"])
            == count
            and reused is (start > 0)
            and (worker["request_id"] != worker["load_request_id"]) == reused
            and worker["model_uploads"] == worker["device_connections"] == int(not reused)
            and all(
                r["inference_number"] == r["raw"]["header"]["inference_number"] == start + i
                and r["raw"]["header"]["product_id"] == 0x720
                for i, r in enumerate(worker["rows"])
            )
            and (receipt is None or all(receipt[k] == worker[k] for k in SESSION_FIELDS))
        )
    except (KeyError, TypeError):
        return False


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
