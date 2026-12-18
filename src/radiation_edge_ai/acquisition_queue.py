"""Replay NASA microscopy arrivals into a bounded, single-writer KL720 queue."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import acquisition_executor as executor
from . import acquisition_intake as intake
from .efficiency_event_clock import clock_ns
from .research_batch import _exclusive
from .research_session_proof import read_json

SCHEMA = "radedge.kl720-acquisition-queue/1"
MODELS = ("r1", "spotiflow")


def _stamp():
    return {"utc": datetime.now(timezone.utc).isoformat(), "monotonic_ns": clock_ns()}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _save(path, state):
    # The intent must be durable before an executor can send a request. Only a
    # verified result becomes committed. Never rename a live worker's folder.
    temporary = path.with_name("." + uuid4().hex)
    with temporary.open("x", encoding="utf8") as stream:
        json.dump({"sha256": _digest(state), "queue": state}, stream, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _folder(out, index):
    return out / f"arrival-{index + 1:03d}"


def _next(state):
    for index, entry in enumerate(state["arrivals"]):
        if entry["status"] == "ready":
            return index, MODELS[len(entry["jobs"])]
    return None


def _job(out, entry, model):
    folder = _folder(out, entry["index"])
    manifest = Path(entry["intake"]["manifests"][model])
    output = folder / model
    _check(folder.resolve() == folder and output.resolve() == output, "Redirected queue job")
    return manifest, output


def _proof(state, entry, model, proof):
    physical = state["settings"]["physical"]
    _check(proof["model"] == model and proof["item_id"] == entry["id"]
           and proof["physical"] is physical
           and proof["status"] == ("complete" if physical else "offline_preflight")
           and proof["cleanup"] == ("verified" if physical else "not_applicable")
           and all(type(proof[k]) is int and proof[k] == int(physical)
                   for k in ("uploads", "submitted", "verified_replies")),
           "Unexpected assay receipt, upload, reply or shutdown evidence")
    if physical:
        for k in ("request_id", "session_id"):
            _check(proof[k] and not any(job["proof"][k] == proof[k] for item in state["arrivals"]
                                        for job in item["jobs"] if job["proof"] is not proof),
                   f"Repeated {k} across isolated queue jobs")


def _verify_entry(state, visit, entry, out):
    """Bind both jobs to one immutable visit, including a shared FITC and instrument."""
    jobs = entry["jobs"]
    _check(len(jobs) <= len(MODELS) and entry["status"] == (
        "complete" if len(jobs) == len(MODELS) else "ready"), "Incomplete or inconsistent assay membership")
    intake.verify(visit, _folder(out, entry["index"]) / "inputs", entry["intake"])
    for model, job in zip(MODELS, jobs):
        proof = job["proof"]
        _proof(state, entry, model, proof)
        saved = executor.verify(model, *_job(out, entry, model), physical=state["settings"]["physical"])
        _check(_digest(saved) == _digest(proof), "Committed job evidence changed")
    if len(jobs) == len(MODELS) and state["settings"]["physical"]:
        r1, spot = (job["proof"] for job in jobs)
        _check(r1["instrument_sha256"] and r1["instrument_sha256"] == spot["instrument_sha256"],
               "Pair uses different devices or firmware")


def _pair(state, number):
    _check(type(number) is int and 1 <= number <= len(state["arrivals"]), "Unknown arrival number")
    entry = state["arrivals"][number - 1]
    _check(state["intent"] is None and entry["status"] == "complete"
           and tuple(job["proof"]["model"] for job in entry["jobs"]) == MODELS,
           "Pair requires both R1 and Spotiflow for this delivery and no unresolved dispatch")
    visit = entry["intake"]["visit"]
    return dict(arrival=number, item_id=entry["id"], source_id=visit["source"], well=visit["well"],
                target_label=visit["target_label"], fitc_sha256=visit["inputs"]["fitc"]["sha256"],
                status="physical_verified" if state["settings"]["physical"] else "inputs_verified",
                assays=[j["proof"] for j in entry["jobs"]])


def _restore(path, settings, schedule):
    _check(path.resolve() == path, "Redirected queue checkpoint")
    envelope = read_json(path.read_bytes())
    state = envelope["queue"]
    _check(_digest(state) == envelope["sha256"] and _digest(state["settings"]) == _digest(settings),
           "Queue checkpoint, source or execution mode changed")
    entries = state["arrivals"]
    _check(len(entries) <= len(schedule), "Unexpected extra arrivals")
    for i, entry in enumerate(entries):
        visit = schedule[i]
        _check((entry["index"], entry["id"], entry["simulated_arrival_min"]) ==
               (i, visit["id"], visit["simulated_arrival_min"]), "Arrival identity changed")
        jobs = entry["jobs"]
        if not visit["delivered"]:
            _check(entry["status"] == "missed" and not jobs and "intake" not in entry, "Invalid missed visit")
            continue
        _verify_entry(state, visit, entry, path.parent)
    if state["intent"] is not None:
        intent = state["intent"]
        _check(_next(state) == (intent["index"], intent["model"]), "Invalid pending job")
    # An old but internally consistent checkpoint cannot hide a later
    # dispatch. Allow partial intake before the next journal write, never
    # an extra assay folder without a matching intent or committed proof.
    for i in range(len(schedule)):
        folder = _folder(path.parent, i)
        if folder.exists():
            _check(folder.resolve() == folder and folder.is_dir(), "Redirected arrival folder")
            expected = {"inputs"}
            if i < len(entries):
                expected.update(job["proof"]["model"] for job in entries[i]["jobs"])
            if state["intent"] and state["intent"]["index"] == i:
                expected.add(state["intent"]["model"])
            _check(all(p.name in expected for p in folder.iterdir()), f"Unclaimed output in {folder}")
    return state


def _summary(state, outcome):
    entries = state["arrivals"]
    proofs = [job["proof"] for entry in entries for job in entry["jobs"]]
    intent = state["intent"]
    pending_dispatch = None if intent is None else dict(arrival=intent["index"] + 1, model=intent["model"])
    return dict(status=outcome, physical=state["settings"]["physical"], arrivals=len(entries),
                count_scope="committed_jobs_only", pending_dispatch=pending_dispatch,
                missed=sum(e["status"] == "missed" for e in entries),
                pending=sum(e["status"] == "ready" for e in entries),
                pairs=sum(e["status"] == "complete" for e in entries),
                rejected_attempts=len(state["rejections"]), committed_jobs=len(proofs),
                verified_replies=sum(p["verified_replies"] for p in proofs),
                uploads=sum(p["uploads"] for p in proofs), needs_reconciliation=bool(state["intent"]))


def _commit(state, entry, model, proof, visit, out, *, reconciled):
    _proof(state, entry, model, proof)
    entry["jobs"].append(dict(start=state["intent"]["start"], run_id=state["intent"].get("run_id"),
                              proof=proof, reconciled=reconciled))
    if len(entry["jobs"]) == len(MODELS):
        entry["status"] = "complete"
        # The first export may have changed while the second job was running.
        # Keep the on-disk intent unresolved if either result fails this check.
        _verify_entry(state, visit, entry, out)
    entry["jobs"][-1]["finish"] = _stamp()
    state["intent"] = None


def run(schedule, inputs, data_root, out, *, physical=False, capacity=2, resume=False,
        reconcile=False, intake_only=False, verify_only=False, verify_pair=None, timing_report=False,
        stop_after_arrival=None, stop_after_job=None):
    """Never retry an outstanding dispatch. Reconciliation only verifies its existing output."""
    visits = intake.load_schedule(Path(schedule))
    data_root = Path(data_root).resolve(strict=True)
    inputs, out = Path(inputs).absolute().resolve(), Path(out).absolute().resolve()
    _check(data_root in out.parents and inputs not in (out, *out.parents) and out not in inputs.parents,
           "Queue output must be under the external data root and separate from inputs")
    _check(type(physical) is bool and type(capacity) is int and 1 <= capacity <= len(visits),
           "Invalid queue mode or capacity")
    _check(sum(map(bool, (reconcile, intake_only, verify_only, timing_report, verify_pair is not None))) <= 1,
           "Choose one queue operation")
    if timing_report or verify_pair is not None:
        _check(not resume and stop_after_job is None and stop_after_arrival is None,
               "Read-only reporting cannot be combined with dispatch options")
    _check(all(n is None or type(n) is int and n > 0 for n in (stop_after_arrival, stop_after_job)),
           "Stop positions are one-based")
    settings = dict(schema=SCHEMA, schedule_sha256=intake.SCHEDULE_SHA256, source=str(inputs),
                    physical=physical, capacity=capacity, root=str(data_root), output=str(out))
    path = out / "queue.json"
    if timing_report or verify_only or verify_pair is not None:
        state = _restore(path, settings, visits)
        pair = _pair(state, verify_pair) if verify_pair is not None else None
        result = _summary(state, "verified" if not state["intent"] else "unresolved")
        if pair is not None:
            result["pair"] = pair
        if timing_report:
            from .acquisition_metrics import timings
            result["timings"] = timings(state, out, visits)
        _check(_digest(state) == read_json(path.read_bytes())["sha256"], "Queue changed during verification")
        return result
    run_id = uuid4().hex
    if not resume and not reconcile:
        out.mkdir(parents=True, exist_ok=False)
    with _exclusive(out):
        if resume or reconcile:
            state = _restore(path, settings, visits)
        else:
            state = dict(settings=settings, arrivals=[], rejections=[], intent=None)
            _save(path, state)
        if reconcile:
            _check(state["intent"], "No interrupted dispatch to reconcile")
            index, model = _next(state)
            entry = state["arrivals"][index]
            proof = executor.verify(model, *_job(out, entry, model), physical=physical)
            _commit(state, entry, model, proof, visits[index], out, reconciled=True)
            _save(path, state)
            return _summary(state, "reconciled")
        _check(state["intent"] is None, "Dispatch outcome unknown. Inspect and reconcile before resuming.")
        entries = state["arrivals"]
        while True:
            pending = _next(state)
            if stop_after_job and sum(len(e["jobs"]) for e in entries) >= stop_after_job:
                return _summary(state, "paused")
            if pending and not intake_only:
                index, model = pending
                if stop_after_arrival and index >= stop_after_arrival:
                    return _summary(state, "paused")
                entry = entries[index]
                intake.verify(visits[index], _folder(out, index) / "inputs", entry["intake"])
                manifest, output = _job(out, entry, model)
                _check(not output.exists(), "Unclaimed output already exists. Inspect before dispatch.")
                state["intent"] = dict(index=index, model=model, start=_stamp(), run_id=run_id)
                _save(path, state)
                proof = executor.execute(data_root, model, manifest, output, physical=physical)
                _commit(state, entry, model, proof, visits[index], out, reconciled=False)
                _save(path, state)
                continue
            index = len(entries)
            if index == len(visits):
                return _summary(state, "ready" if pending else "complete")
            if stop_after_arrival and index >= stop_after_arrival:
                return _summary(state, "paused")
            if sum(e["status"] == "ready" for e in entries) >= capacity:
                return _summary(state, "at_capacity")
            visit = visits[index]
            entry = dict(index=index, id=visit["id"], simulated_arrival_min=visit["simulated_arrival_min"],
                         arrived=_stamp(), run_id=run_id, jobs=[], status="missed")
            if visit["delivered"]:
                try:
                    entry["intake"] = intake.stage(visit, inputs, _folder(out, index) / "inputs", scratch=out)
                except (ValueError, OSError) as exc:
                    state["rejections"].append(dict(index=index, id=visit["id"], reason=str(exc), when=_stamp()))
                    _save(path, state)
                    raise
                entry.update(status="ready", ready=_stamp())
            entries.append(entry)
            _save(path, state)
