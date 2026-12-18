"""Read-only timing summary for one uninterrupted physical microscopy replay."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from statistics import median

from .research_session_proof import read_json


def _require(condition):
    if not condition:
        raise ValueError("Expected a complete, uninterrupted physical queue with consistent timing evidence")


def _stats(values):
    return dict(n=len(values), median=median(values), minimum=min(values), maximum=max(values))


def _ms(value):
    _require(type(value) in (float, int) and math.isfinite(value) and value >= 0)
    return value


def _ns(stamp):
    value = stamp["monotonic_ns"]
    _require(type(value) is int and value >= 0)
    return value


def timings(state, out: Path, visits):
    """Called only after restore has re-verified both jobs for every delivered field."""
    arrivals = state["arrivals"]
    _require(state["settings"]["physical"] and not state["intent"] and not state["rejections"]
             and len(arrivals) == len(visits) and all(e["status"] in ("complete", "missed") for e in arrivals))
    records, pairs, devices = [], [], set()
    origin = previous = earliest = _ns(arrivals[0]["arrived"])
    run_id = arrivals[0].get("run_id")
    for entry in arrivals:
        # The clock starts at intake. A pause before the first dispatch
        # leaves a single job run ID even when the window spans two runs.
        if not isinstance(entry.get("run_id"), str) or not re.fullmatch("[0-9a-f]{32}", entry["run_id"]):
            raise ValueError("Cannot verify uninterrupted timing without an intake run ID. "
                             "Use --verify-only to check historical results.")
        _require(entry["run_id"] == run_id)
        arrived = _ns(entry["arrived"])
        _require(arrived >= earliest)
        if entry["status"] == "missed":
            # Preserve the previous job finish for the completion interval.
            earliest = arrived
            continue
        ready = _ns(entry["ready"])
        _require(ready >= arrived)
        limit = ready
        for job in entry["jobs"]:
            proof = job["proof"]
            _require(job.get("run_id") == run_id)
            devices.add(proof["instrument_sha256"])
            begin, end = _ns(job["start"]), _ns(job["finish"])
            _require(not job["reconciled"] and limit <= begin < end)
            path = out / f"arrival-{entry['index'] + 1:03d}" / proof["model"]
            worker_file = path / "transport/receipt.json"
            raw = worker_file.read_bytes()
            worker = read_json(raw)
            _require(hashlib.sha256(raw).hexdigest() == proof["transport_receipt_sha256"])
            transition = (records[-1]["model"] + "_to_" + proof["model"]) if records else None
            records.append(dict(item_id=entry["id"], model=proof["model"], transition=transition,
                                service_ms=(end - begin) / 1e6, load_ms=_ms(worker["load_ms"]),
                                send_receive_ms=_ms(worker["rows"][0]["send_receive_ms"]),
                                completion_interval_ms=(end - previous) / 1e6 if transition else None))
            limit = previous = earliest = end
        pairs.append(dict(item_id=entry["id"], intake_ms=(ready - arrived) / 1e6,
                          acquisition_ms=(previous - arrived) / 1e6))
    _require(len(devices) == 1 and previous > origin and len(pairs) >= 2)
    window_ms = (previous - origin) / 1e6
    return dict(window_ms=window_ms, acquisitions_per_second=1000 * len(pairs) / window_ms,
                acquisition_ms=_stats([p["acquisition_ms"] for p in pairs]),
                by_model={model: {key: _stats([r[key] for r in records if r["model"] == model])
                                  for key in ("service_ms", "load_ms", "send_receive_ms")}
                          for model in ("r1", "spotiflow")},
                completion_interval_ms={name: _stats([r["completion_interval_ms"] for r in records
                                                       if r["transition"] == name])
                                        for name in ("r1_to_spotiflow", "spotiflow_to_r1")},
                pairs=pairs, jobs=records)
