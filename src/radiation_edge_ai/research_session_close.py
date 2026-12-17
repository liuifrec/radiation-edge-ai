"""Portable closure evidence for a bounded, resident KL720 session."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .research_session_proof import read_json

NAME = "session-close.json"
SCHEMA = "research_session_close_v1"
CHECKS = ("process_tree_exited", "reader_stopped", "close_authenticated", "lock_free")
REASONS = {
    "release", "stop", "rotation", "configuration_change", "model_change", "keep_disabled",
    "refresh", "workspace_exit", "host_exit", "failure",
}


def save_close(exports, session_id, link, reason, shutdown_error):
    """Publish once, alongside the first export. Never edit or replace a receipt."""
    folder = exports[0][0]
    if folder.resolve(strict=True) != folder:
        raise ValueError("The original export directory moved")
    if hashlib.sha256((folder / "receipt.json").read_bytes()).hexdigest() != exports[0][2]:
        raise ValueError("The original upload receipt changed")
    facts = getattr(link, "shutdown_observations", {})
    observed = {key: facts.get(key) is True for key in CHECKS}
    last = getattr(link, "last_request", None) or exports[-1][1]
    verified = not shutdown_error and all(observed.values())
    record = dict(
        schema=SCHEMA, session_id=session_id, reason=reason, last_request_id=last,
        exports=[dict(request_id=request, receipt_sha256=digest) for _, request, digest in exports],
        observations=observed, cleanup="verified" if verified else "unverified",
    )
    # Link a complete file into place without clobbering any existing record.
    # A filesystem without hard links yields a visible recording warning.
    temp = NamedTemporaryFile(dir=folder, prefix=".close-", delete=False)
    path = Path(temp.name)
    try:
        with temp:
            temp.write(json.dumps(record, indent=2, allow_nan=False).encode("utf-8"))
            temp.flush()
            os.fsync(temp.fileno())
        os.link(path, folder / NAME)
    finally:
        path.unlink(missing_ok=True)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def read_close(jobs, limit, owners):
    """Validate the first job's optional sidecar against every supplied export."""
    record = None
    for job in jobs:
        path = Path(job["path"]) / NAME
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        _require(job["session_id"] and job["start"] == 0 and record is None,
                 "Only a resident upload can own a close record")
        _require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 65536,
                 "Unexpected or escaping close record")
        record = read_json(path.read_bytes())
        _require(isinstance(record, dict) and record.get("schema") == SCHEMA, "Invalid close record")
    if record is None:
        return "unknown", None, []

    first = jobs[0]
    _require(record["session_id"] == first["session_id"], "Different session_id")
    _require(record["reason"] in REASONS, "Unknown close reason")
    facts = record["observations"]
    _require(isinstance(facts, dict) and set(facts) == set(CHECKS)
             and all(type(v) is bool for v in facts.values()), "Invalid shutdown observations")
    _require(record["cleanup"] in ("verified", "unverified"), "Invalid cleanup outcome")
    _require(record["cleanup"] != "verified" or all(facts.values()),
             "Verified cleanup requires every shutdown check")

    expected = record["exports"]
    _require(isinstance(expected, list) and 1 <= len(expected) <= limit, "Invalid export count")
    _require(record["reason"] != "rotation" or len(expected) == limit,
             "Rotation requires the full submission limit")
    pins = {}
    for entry in expected:
        request, digest = entry["request_id"], entry["receipt_sha256"]
        _require(re.fullmatch("[0-9a-f]{32}", request) and re.fullmatch("[0-9a-f]{64}", digest),
                 "Malformed export identity")
        _require(request not in pins, "Duplicate request in close record")
        pins[request] = digest
    _require(expected[0]["request_id"] == first["binding"]["load_request_id"],
             "Different upload request")
    last = record["last_request_id"]
    _require(re.fullmatch("[0-9a-f]{32}", last), "Invalid last_request_id")
    # Cancellation or a failed request can close a session after earlier exports.
    if last != expected[-1]["request_id"]:
        _require(len(expected) < limit, "No later request is possible after the submission limit")
        _require(record["reason"] in ("stop", "failure") and last not in pins,
                 "Close does not match the final request")
    supplied = [job["request_id"] for job in jobs]
    for job in jobs:
        _require(pins.get(job["request_id"]) == job["receipt_sha256"],
                 f"Unlisted or changed receipt for {job['request_id']}")
    present = set(supplied)
    _require(supplied == [k for k in pins if k in present], "Incorrect export order in close record")
    # A cancelled request can be absent from the exports, but cannot be
    # another session's upload, export, or recorded terminal request.
    claims = set(pins) | {last}
    for request in claims:
        _require(owners.get(request, first["session_id"]) == first["session_id"],
                 f"Request {request} belongs to another session")
    owners.update(dict.fromkeys(claims, first["session_id"]))
    return record["cleanup"], record["reason"], [k for k in pins if k not in present]
