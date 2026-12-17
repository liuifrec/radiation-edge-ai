"""Read-only checks of the saved portion of one or more KL720 sessions."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from .audit_utils import sha256_file
from .efficiency_reference import endpoint
from .hardware.deployment_catalogue import DNAI, SPOT
from .hardware.spotiflow_plus import DLL_SHA
from .hardware.spotiflow_transport import check_device
from .research_kl720_review import completed_batch
from .research_resident import MAX_SUBMISSIONS
from .research_session_close import NAME as CLOSE_NAME, read_close
from .research_session_proof import read_json
from .research_session_transport import check_transport
from .research_usb_worker import FIELD_OFFSETS, MODEL_IDS


class EvidenceError(ValueError):
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def _require(ok, field, message):
    if not ok:
        raise EvidenceError(field, message)


_UNPINNED = object()


def _file(folder, name, digest=_UNPINNED):
    # All names come from the expected export layout. In particular the worker's
    # absolute allocation path might name a different machine.
    path = (folder / name).resolve(strict=True)
    _require(folder in path.parents and path.is_file(), name, "Expected a local result file")
    _require(path.stat().st_size > 0, name, "Empty saved file")
    if digest is not _UNPINNED:
        _require(sha256_file(path) == digest, name, "SHA-256 mismatch")
    return path


def _windows(folder, case, item, field, plan, worker):
    saved = read_json(_file(folder, case + "/case.json", item["case_sha256"]).read_bytes())
    _require(saved == {k: v for k, v in item.items() if k != "case_sha256"},
             case + "/case.json", "Field record differs from the host receipt")
    windows = read_json(_file(folder, case + "/windows.json", item["files"]["windows.json"]).read_bytes())
    _require(len(windows) == len(FIELD_OFFSETS), case + "/windows.json", "Expected nine windows")
    for i, (y, x) in enumerate(FIELD_OFFSETS):
        index = field * len(FIELD_OFFSETS) + i
        reply = worker["rows"][index]
        logits = f"logits/00_{i:02d}_field.npy"
        expected = dict(index=i, y=y, x=x, logits_file=logits, logits_sha256=reply["output_sha256"],
                        raw_sha256=reply["raw"]["allocation"]["sha256"],
                        tensor_bytes_sha256=plan["rows"][index]["tensor_bytes_sha256"],
                        inference_number=worker.get("inference_start", 0) + index)
        for key, value in expected.items():
            actual = windows[i][key]
            _require(type(actual) is type(value) and actual == value,
                     f"{case}/windows.json[{i}].{key}", "Window does not match the physical reply")
        _file(folder, case + "/" + logits, reply["output_sha256"])


def _table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames
        _require(names and len(set(names)) == len(names), path.name, "Missing or duplicate columns")
        rows = list(reader)
        _require(all(None not in row and None not in row.values() for row in rows),
                 path.name, "Ragged measurement table")
        return rows


def _points(folder, case, item):
    name = case + "/points.csv"
    points = _table(_file(folder, name))
    target = item["target_count"]
    _require(type(item["crop_count"]) is int and len(points) == item["crop_count"],
             name, "Spot count differs from the measurements")
    masked = bool(item["mask_sha256"])
    flags = {"True", "False"} if masked else {""}
    for j, point in enumerate(points):
        _require(point["item_id"] == item["item_id"] and point["point_index"] == str(j)
                 and point["in_target"] in flags, f"{name}[{j}]", "Unexpected point or assignment")
    count = sum(point["in_target"] == "True" for point in points) if masked else None
    _require(type(target) is type(count) and count == target, name, "Target count differs from assignments")


def _burden(folder, case, item):
    """Decode the saved scalar only, without allocating an untrusted shape."""
    import math
    import struct

    from numpy.lib import format

    name = case + "/burden.npy"
    path = _file(folder, name, item["files"]["burden.npy"])
    try:
        with path.open("rb") as stream:
            _require(format.read_magic(stream) == (1, 0), name, "Unexpected scalar format")
            shape, _, dtype = format.read_array_header_1_0(stream)
            _require(shape == (1, 1, 1, 1) and dtype.str == "<f4", name, "Expected one FP32 prediction")
            data = stream.read(5)
    except (ValueError, EOFError, SyntaxError) as exc:
        raise EvidenceError(name, str(exc)) from exc
    _require(len(data) == 4, name, "Expected four bytes of prediction data")
    value, = struct.unpack("<f", data)
    _require(math.isfinite(value) and type(item["latent_burden"]) is float and value == item["latent_burden"],
             name, "Latent burden differs from the saved prediction")


def _samples(folder, host, plan):
    model = host["model"]
    key = "valid_fibers" if model == DNAI else "latent_burden"
    samples = defaultdict(list)
    records = plan["fields"] if model == DNAI else plan["rows"]
    for row, item in zip(records, host["items"]):
        source = row["input"]
        samples[source["sample_id"], source["source_id"]].append(item[key])
    name = "sample_measurements.csv"
    rows = _table(_file(folder, name))
    _require(len(rows) == len(samples), name, "Sample count differs")
    for row in rows:
        values = samples.pop((row["sample_id"], row["source_id"]), None)
        _require(values and int(row["images"]) == len(values)
                 and float(row["mean_" + key]) == sum(values) / len(values),
                 name, "Sample membership or mean differs from acquisition results")


def verify_outputs(folder, host, plan, worker):
    """Verify exported tables, case files and neural array identities."""
    model = host["model"]
    tables = {"measurements.csv"}
    if model != SPOT:
        tables.add("sample_measurements.csv")
    _require(set(host["outputs"]) == tables, "outputs", "Unexpected or missing measurement table")
    for name in tables:
        _file(folder, name, host["outputs"][name])
    rows = _table(_file(folder, "measurements.csv"))
    if model != SPOT:
        _samples(folder, host, plan)
    items = host["items"]
    _require(len(rows) == len(items), "measurements.csv", "Unexpected acquisition count")
    files, metrics = endpoint(model)
    if model == DNAI:
        files = {f for f in files if "/" not in f} | {"windows.json", "probabilities.npy"}
    for i, item in enumerate(items):
        case = f"case-{i:05d}"
        _require(rows[i]["item_id"] == item["item_id"], f"measurements.csv[{i}].item_id",
                 "Table row and acquisition differ")
        source = (plan["fields"] if model == DNAI else plan["rows"])[i]["input"]
        for key in source.keys() & rows[i].keys():
            _require(rows[i][key] == ("" if source[key] is None else str(source[key])),
                     f"measurements.csv[{i}].{key}", "Acquisition differs from plan")
        for key in metrics:
            _require(rows[i][key] == ("" if item[key] is None else str(item[key])), f"measurements.csv[{i}].{key}",
                     "Measurement differs from the host receipt")
        _require(set(item["files"]) == files and item["overlay"] == case + "/overlay.png",
                 case, "Unexpected case file membership or overlay")
        for name in files:
            _file(folder, case + "/" + name, item["files"][name])
        if model == DNAI:
            _require(item["input"] == source, case, "DNAi field differs from plan")
            _windows(folder, case, item, i, plan, worker)
        else:
            array = "heads.npy" if model == SPOT else "burden.npy"
            _require(item["files"][array] == worker["rows"][i]["output_sha256"],
                     case + "/" + array, "Export differs from the received output")
            if model == SPOT:
                _require(all(item[k] == v for k, v in source.items()), case, "Spot input differs from plan")
                _points(folder, case, item)
            else:
                _burden(folder, case, item)
            key = "tensor_bytes_sha256" if model == SPOT else "input_bytes_sha256"
            _require(item[key] == plan["rows"][i]["tensor_bytes_sha256"],
                     f"items[{i}].{key}", "Prepared tensor identity differs")


def verify_transport_files(folder, plan, worker):
    """Check the staged inputs, decoded outputs and raw buffers for a completed batch."""
    for i, (row, reply) in enumerate(zip(plan["rows"], worker["rows"])):
        tensor, output = f"input-{i:05d}.npy", f"output-{i:05d}.npy"
        _require(row["tensor"] == tensor and reply["output"] == output,
                 f"rows[{i}]", "Tensor or output name does not match batch position")
        _file(folder, "inputs/" + tensor, row["tensor_sha256"])
        _file(folder, "transport/" + output, reply["output_sha256"])
        allocation = reply["raw"]["allocation"]
        buffer = _file(folder, f"transport/{i:05d}.bin", allocation["sha256"])
        _require(type(allocation["size_bytes"]) is int and allocation["size_bytes"] == buffer.stat().st_size,
                 f"rows[{i}].raw.allocation.size_bytes", "Raw allocation size differs")


def _legacy_identity(worker):
    # Typed checks have already run on the original. A JSON rewrite can
    # change whitespace, key order and the spelling of whole numbers.
    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    canonical = json.dumps(normalize(worker), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _job(folder):
    raw = _file(folder, "receipt.json").read_bytes()
    host = read_json(raw)
    model = host["model"]
    try:
        plan, worker = completed_batch(folder, host, model)
    except ValueError as exc:
        raise EvidenceError("inputs/plan.json or transport/receipt.json", str(exc)) from exc
    _require(worker["runtime"] == "3.2.0" and worker["dll_sha256"] == DLL_SHA,
             "runtime", "Unexpected PLUS runtime or library")
    _require(type(worker["version"]) is int, "version", "Missing or invalid model version")
    _require(type(worker["model_id"]) is int and worker["model_id"] == MODEL_IDS[model],
             "model_id", "Unexpected physical model ID")
    kn = int(str(worker["device"]["kn_number"]), 0)
    check_device(worker["device"], worker["system"], expected_kn=kn)
    firmware = worker["system"]["firmware_version"]
    _require(isinstance(firmware, str) and firmware.strip(), "firmware_version", "Invalid firmware identity")
    for records in (plan["rows"], host["items"]):
        _require(len({r["item_id"] for r in records}) == len(records), "item_id", "Duplicate batch member")
    if "session_id" in worker:
        sources = worker["decoder_files_sha256"]
        _require(isinstance(sources, dict) and sources and all(
            name and re.fullmatch("[a-f0-9]{64}", digest) for name, digest in sources.items()
        ), "decoder_files_sha256", "Missing or malformed decoder inventory")
    verify_transport_files(folder, plan, worker)
    for i, (row, reply) in enumerate(zip(plan["rows"], worker["rows"])):
        header = reply["raw"]["header"]
        for key, value in (("num_output_node", 2 if model == SPOT else 1), ("crop_number", 0)):
            _require(type(header[key]) is int and header[key] == value,
                     f"rows[{i}].raw.header.{key}", "Unexpected physical reply header")
        _require(re.fullmatch("[a-f0-9]{64}", row["tensor_bytes_sha256"]),
                 f"rows[{i}].tensor_bytes_sha256", "Malformed tensor identity")
    verify_outputs(folder, host, plan, worker)
    digest = hashlib.sha256(raw).hexdigest()
    _file(folder, "receipt.json", digest)
    binding = {key: worker[key] for key in ("model", "model_id", "nef_sha256", "version", "runtime", "dll_sha256")}
    binding.update(check_transport(worker, model))
    binding.update(decoder_sha256=worker.get("decoder_sha256"), load_request_id=worker.get("load_request_id"),
                   device=kn, firmware=worker["system"]["firmware_version"])
    if "session_id" not in worker:
        binding["legacy_transport"] = _legacy_identity(worker)
    return dict(path=str(folder), receipt_sha256=digest, session_id=worker.get("session_id"),
                request_id=worker.get("request_id"), binding=binding, images=len(host["items"]),
                tensors=len(worker["rows"]), uploads=worker["model_uploads"], start=worker.get("inference_start", 0))


def _status(errors):
    if any(e["status"] == "contradictory" for e in errors):
        return "contradictory"
    return "incomplete" if errors else "verified"


def _session(jobs, seen, requests, owners, errors):
    jobs.sort(key=lambda job: job["start"])
    first = jobs[0]
    binding = first["binding"]
    issues = []
    expected = 0
    for i, job in enumerate(jobs):
        def issue(field, message, status="contradictory"):
            issues.append(dict(path=job["path"], field=field, message=message, status=status))

        identity = job["request_id"] or job["binding"]["legacy_transport"]
        if identity in seen:
            field = "request_id" if job["request_id"] else "transport/receipt.json"
            issue(field, f"Duplicate of {seen[identity]}")
        seen[identity] = job["path"]
        load = requests.get(job["binding"]["load_request_id"])
        if load and (load["session_id"] != job["session_id"] or load["start"] != 0):
            issue("load_request_id", "Referenced request is not this session's original upload")
        if i >= MAX_SUBMISSIONS:
            issue("session_id", f"More than {MAX_SUBMISSIONS} successful batches in this session")
        for key, value in binding.items():
            actual = job["binding"][key]
            if type(actual) is not type(value) or value != actual:
                issue(key, f"Changed from {first['path']}")
        start = job["start"]
        if start > expected:
            field = "load_request_id" if expected == 0 else "inference_start"
            issue(field, f"Missing replies {expected} through {start - 1}", "incomplete")
        elif start < expected:
            issue("inference_start", f"Overlapping replies at {start}")
        expected = max(expected, start + job["tensors"])
    cleanup, reason = "unknown", None
    try:
        cleanup, reason, missing = read_close(jobs, MAX_SUBMISSIONS, owners)
        for request in missing:
            issues.append(dict(path=first["path"], field=CLOSE_NAME, status="incomplete",
                               message=f"Missing exported request {request}"))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        issues.append(dict(path=first["path"], field=CLOSE_NAME, status="contradictory", message=str(exc)))
        # A damaged reuse or duplicate selection cannot clear a shutdown warning
        # independently pinned to an upload. Never recover a positive verdict.
        if any(job["session_id"] and job["start"] == 0 and _failed_cleanup(job["path"]) == "unverified"
               for job in jobs):
            cleanup = "unverified"
    errors.extend(issues)
    # Report every conflicting folder above but count an identical one-shot
    # transport only once. Its copies provide no independent reply evidence.
    if not first["session_id"]:
        jobs = [first]
    return dict(session_id=first["session_id"], model=binding["model"], nef_sha256=binding["nef_sha256"],
                load_request_id=binding["load_request_id"], runtime=binding["runtime"],
                decoder_sha256=binding["decoder_sha256"], status=_status(issues), cleanup=cleanup,
                close_reason=reason,
                batches=len(jobs), images=sum(j["images"] for j in jobs),
                tensors=sum(j["tensors"] for j in jobs), uploads=sum(j["uploads"] for j in jobs),
                jobs=[{k: v for k, v in j.items() if k not in ("binding", "session_id")} for j in jobs])


def _failed_cleanup(path):
    """Retain a pinned shutdown warning even if a scientific output is corrupt."""
    try:
        folder = Path(path).resolve(strict=True)
        raw = _file(folder, "receipt.json").read_bytes()
        host = read_json(raw)
        if (host["schema"] == "research_usb_measurements_v1" and host["backend"] == "kl720"
                and host["inference_start"] == 0 and host["request_id"] == host["load_request_id"]
                and re.fullmatch("[0-9a-f]{32}", host["session_id"])):
            upload = dict(path=str(folder), start=0, binding=host, session_id=host["session_id"],
                          request_id=host["request_id"], receipt_sha256=hashlib.sha256(raw).hexdigest())
            cleanup, _, _ = read_close([upload], MAX_SUBMISSIONS, {})
            if cleanup == "unverified":
                return cleanup
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        pass
    return "unknown"


def verify_session(paths):
    """Check supplied exports from load through the last supplied reply, without opening a device."""
    groups = defaultdict(list)
    errors = []
    seen = {}
    for path in paths:
        try:
            job = _job(Path(path).resolve(strict=True))
        except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError, csv.Error, RuntimeError) as exc:
            field = getattr(exc, "field", None)
            if isinstance(exc, KeyError):
                field = str(exc.args[0])
            if isinstance(exc, OSError):
                field = exc.filename
            errors.append(dict(path=str(path), field=field or "receipt.json", message=str(exc),
                               cleanup=_failed_cleanup(path),
                               status="incomplete" if isinstance(exc, FileNotFoundError) else "contradictory"))
            continue
        groups[job["session_id"] or job["binding"]["legacy_transport"]].append(job)
    requests = {job["request_id"]: job for jobs in groups.values() for job in jobs if job["request_id"]}
    owners = {request: job["session_id"] for request, job in requests.items()}
    sessions = [_session(group, seen, requests, owners, errors) for group in groups.values()]
    if not sessions and not errors:
        errors.append(dict(path="", field="paths", message="No exports supplied", status="incomplete"))
    outcomes = {session["cleanup"] for session in sessions}
    outcomes.update(error["cleanup"] for error in errors if "cleanup" in error)
    cleanup = next(iter(outcomes), "unknown") if len(outcomes) <= 1 else "mixed"
    return dict(schema="research_session_audit_v1", ok=not errors and "unverified" not in outcomes,
                status=_status(errors), cleanup=cleanup, sessions=sessions, errors=errors)


def describe(report):
    yield f"Saved KL720 history {report['status']} (through the last supplied reply)"
    for group in report["sessions"]:
        label = group["session_id"] or "one-shot"
        yield (f"{label}  {group['model']}  {group['status']}  batches {group['batches']}  "
               f"images {group['images']}  tensors {group['tensors']}  uploads {group['uploads']}  "
               f"cleanup {group['cleanup']}")
        if group.get("close_reason"):
            yield f"  Closed for {group['close_reason'].replace('_', ' ')}"
        if group["cleanup"] == "unverified":
            yield "  Shutdown was not verified. Check the device before reuse."
        for job in group["jobs"]:
            action = "upload" if job["uploads"] else "reuse"
            last = job["start"] + job["tensors"] - 1
            yield (f"  {action}  {job['request_id'] or 'one-shot'}  "
                   f"replies {job['start']}..{last}  {job['path']}")
    for error in report["errors"]:
        if error.get("cleanup") == "unverified":
            yield f"  Shutdown was not verified for {error['path']}. Check the device before reuse."
        yield f"{error['status']}  {error['path']}  {error['field']}  {error['message']}"
