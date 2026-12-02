"""Replay authenticated microscopy arrivals into one resident CPU or physical KL720 session."""
import argparse
import json
import math
import os
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

from .audit_utils import sha256_file
from .efficiency_event_clock import clock_ns as perf_counter_ns, resources
from .efficiency_event_runtime import Runtime, scientific_event
from .efficiency_reference import channels, checked, load_reference, verify_case
from .efficiency_offline import install as install_guard
from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT
from .research_batch import _exclusive, _json, _plan
from .research_manifest import load_acquisitions


def utc():
    return datetime.now(timezone.utc).isoformat()


def select_items(model, path):
    return _plan(path) if model == SPOT else load_acquisitions(path, model)


def append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False)+"\n")


def synchronize(name):
    location = os.environ.get("REAI_EFFICIENCY_SYNC")
    if not location:
        return
    directory = Path(location).resolve(strict=True)
    signal = directory/(name+".ready")
    ack = directory/(name+".ack")
    checked(not signal.exists() and not ack.exists(), "Measurement barrier files already exist")
    _json(signal, {"host_pid":os.getpid(), "monotonic_ns":perf_counter_ns()})
    deadline = perf_counter_ns()+30_000_000_000
    while not ack.exists():
        if perf_counter_ns() >= deadline:
            raise TimeoutError("Measurement harness did not acknowledge "+name)
        sleep(.01)


def produce(events, model, destination, origin, interval, offset, mailbox, stop):
    try:
        for ordinal, (eid, item) in enumerate(events, start=offset):
            scheduled = origin + round(interval * ordinal * 1e9)
            if stop.wait(max(0, (scheduled-perf_counter_ns())/1e9)):
                break
            arrival, arrival_utc = perf_counter_ns(), utc()
            hashes = {k:sha256_file(Path(item[k])) for k in channels(model)}
            checked(all(item[k+"_sha256"] == v for k,v in hashes.items()), "Incomplete or changed incoming files")
            marker = destination / (eid+".json")
            _json(marker, {"event_id":eid, "item_id":item["item_id"], "source_sha256":hashes,
                           "capture_utc":None, "scheduled_ns":scheduled,
                           "simulated_arrival_ns":arrival, "simulated_arrival_utc":arrival_utc})
            mailbox.put((eid, item, marker, sha256_file(marker), perf_counter_ns(), mailbox.qsize()))
    except Exception as exc:
        mailbox.put(exc)
    finally:
        mailbox.put(None)


def prior_events(out, state, events, plan_hash):
    done = state["completed"]
    expected = events[:done]
    lines = (out/"events.jsonl").read_text(encoding="utf-8").splitlines() if done else []
    checked(len(lines) == len(expected), "Event journal length differs from interrupted run")
    for line, (eid, item) in zip(lines, expected):
        entry = json.loads(line)
        folder = out/"events"/eid
        checked(entry["event_id"] == eid and entry["source_id"] == item["item_id"]
                and sha256_file(folder/"event.json") == entry["receipt_sha256"], "Event receipt changed")
        record = json.loads((folder/"event.json").read_bytes())
        checked(record["plan_sha256"] == plan_hash and record["success"], "Invalid prior scientific event")
        for f, digest in record["retained"].items():
            target = (out/f).resolve(strict=True)
            checked(out in target.parents and sha256_file(target) == digest, "Prior retained evidence changed")
    return done


def finalize_files(out, folder, runtime, full):
    paths = {f:sha256_file(f) for f in folder.rglob("*") if f.is_file()}
    for row in runtime.rows:
        if "transport_index" in row:
            ix = row["transport_index"]
            for name in (f"input-{ix:05d}.npy", f"{ix:05d}.bin", f"output-{ix:05d}.npy"):
                target = runtime.out/"transport"/name
                paths[target] = sha256_file(target)
    all_digests = {p.relative_to(out).as_posix():d for p,d in paths.items()}
    retained = dict(all_digests)
    if not full:
        for path in paths:
            if path.suffix in (".npy", ".bin"):
                path.unlink()
                retained.pop(path.relative_to(out).as_posix())
    return all_digests, retained


def run(args):
    out = args.out.resolve()
    root = args.data_root.resolve(strict=True)
    source = args.input.resolve(strict=True)
    checked(root in out.parents and source not in out.parents and out != source, "Use a fresh external run directory")
    checked(args.events > 0 and args.full_every > 0 and math.isfinite(args.interval_s) and args.interval_s >= 0
            and math.isfinite(args.observation_s) and args.observation_s >= 0
            and (not args.observation_s or args.observation_s >= (args.events-1)*args.interval_s)
            and (args.deadline_s is None or math.isfinite(args.deadline_s) and args.deadline_s > 0)
            and (args.stop_after is None or args.stop_after > 0), "Invalid count, pacing, retention or interruption")
    checked(not args.execute or args.backend == "kl720", "Physical execution flag requires KL720")
    checked(not args.dnai_limited_threads or (args.model == DNAI and args.backend == "cpu"),
            "The limited-thread comparator is specific to DNAi FP32 CPU")
    checked(bool(args.companion_input) == bool(args.companion_sha256)
            and (not args.companion_only or args.companion_input)
            and (not args.companion_input or (args.model == SPOT and not args.resume and not args.stop_after)),
            "Companion trials require a frozen Spot manifest and an uninterrupted schedule")
    checked(not args.offline_guard or (args.model == SPOT and args.interval_s > 0),
            "The offline-operation check applies only to paced Spot replay")
    guard = install_guard(args.offline_guard)
    if args.companion_only:
        checked(not args.execute, "Companion-only processing has no physical inference")
        from .efficiency_companion import alone
        return alone(args, guard)
    source_sha = sha256_file(source)
    checked(not args.input_sha256 or source_sha == args.input_sha256, "Acquisition membership changed")
    refs = load_reference(args.reference, args.reference_sha256, args.model, args.backend)
    items = select_items(args.model, source)
    for item in items:
        expected = refs[item["item_id"]]
        checked({k:item[k+"_sha256"] for k in channels(args.model)} == expected["source_sha256"],
                "Selected acquisition differs from frozen reference")
    events = [(f"event-{i:06d}", items[i%len(items)]) for i in range(args.events)]
    plan = {"schema":"efficiency_event_schedule_v1", "model":args.model, "backend":args.backend,
            "manifest_sha256":source_sha, "reference_sha256":args.reference_sha256,
            "source_ids":[r["item_id"] for r in items], "event_count":len(events),
            "interval_s":args.interval_s, "deadline_s":args.deadline_s, "observation_s":args.observation_s,
            "full_every":args.full_every, "clock":"system QPC on Windows; CLOCK_MONOTONIC elsewhere",
            "event_order":"round-robin in manifest order", "runtime":str(args.plus_python) if args.plus_python else None,
            "port":args.port, "dnai_limited_threads":args.dnai_limited_threads,
            "companion_sha256":args.companion_sha256, "offline_guard":args.offline_guard,
            "software_sha256":{name:sha256_file(Path(__file__).with_name(name)) for name in
              ("efficiency_events.py","efficiency_event_runtime.py","efficiency_reference.py","efficiency_plus.py",
               "efficiency_event_clock.py","efficiency_companion.py","efficiency_offline.py",
               "research_usb_worker.py","research_assay_batch.py","research_batch.py")}}
    out.mkdir(parents=True,exist_ok=args.resume)
    with _exclusive(out):
        plan_path, receipt = out/"plan.json", out/"receipt.json"
        if args.resume:
            checked(json.loads(plan_path.read_bytes()) == plan, "Resume schedule, source or runtime changed")
            state = json.loads(receipt.read_bytes())
            checked(state["status"] == "interrupted" and state["plan_sha256"] == sha256_file(plan_path),
                    "Only a matching planned interruption can resume")
            offset = prior_events(out, state, events, state["plan_sha256"])
        else:
            for name in ("events", "attempts", "ready"):
                (out/name).mkdir()
            _json(plan_path, plan)
            state = {"schema":"efficiency_events_v1", "model":args.model,"backend":args.backend,
                     "plan_sha256":sha256_file(plan_path), "expected":len(events), "completed":0,
                     "attempts":[], "status":"started", "failures":[], "unique_source_count":len(set(x[1]["item_id"] for x in events)),
                     "unit":"field" if args.model == DNAI else "crop"}
            offset = 0
        attempt_no = len(state["attempts"])
        attempt_dir = out/"attempts"/f"{attempt_no:03d}"
        attempt_dir.mkdir()
        subset = events[offset:offset+args.stop_after] if args.stop_after else events[offset:]
        attempt = {"attempt":attempt_no, "host_pid":os.getpid(), "started_utc":utc(), "session_start_ns":perf_counter_ns(),
                   "python_network_guard":guard}
        state["attempts"].append(attempt)
        state["status"] = "running"
        _json(receipt, state)
        runtime = None
        companion = None
        producer = None
        stop = threading.Event()
        active = None
        try:
            start = perf_counter_ns()
            runtime = Runtime(args, subset, refs, attempt_dir)
            attempt.update(initialization_ms=(perf_counter_ns()-start)/1e6, identity=runtime.identity,
                           model_loads=1, model_uploads=runtime.identity.get("model_uploads",0))
            if runtime.child:
                attempt["plus_pid"] = runtime.child.pid
            if args.companion_input:
                from .efficiency_companion import Companion
                companion = Companion(args,out/"companion")
            synchronize("start")
            attempt["resident_start_resources"] = resources(attempt.get("plus_pid"))
            if not attempt_no:
                state["arrival_epoch_ns"] = perf_counter_ns()
                state["arrival_epoch_utc"] = utc()
            origin = state["arrival_epoch_ns"]
            mailbox = queue.Queue()
            attempt["resident_start_ns"] = perf_counter_ns()
            producer = threading.Thread(target=produce,
                args=(subset,args.model,out/"ready",origin,args.interval_s,offset,mailbox,stop), daemon=True)
            producer.start()
            if companion:
                companion.start(origin)
            for ordinal, (expected_id, expected_item) in enumerate(subset, start=offset):
                active = expected_id
                request = mailbox.get()
                if isinstance(request, Exception):
                    raise request
                checked(request is not None, "Missing scheduled arrival")
                eid,item,marker,marker_sha,ready,backlog = request
                start = perf_counter_ns()
                checked(eid == expected_id and item == expected_item and sha256_file(marker) == marker_sha,
                        "Different or incomplete ready handoff")
                arrival = json.loads(marker.read_bytes())
                folder = out/"events"/eid
                folder.mkdir()
                runtime.rows = []
                case = scientific_event(args.model, item, runtime, folder)
                calls = len(runtime.rows)
                checked(calls == (9 if args.model == DNAI else 1), "Incomplete neural requests")
                packed = [r["packed_sha256"] for r in runtime.rows] if args.backend == "kl720" else None
                witness = verify_case(args.model,args.backend,item,case,folder,refs[item["item_id"]],packed_sha256=packed)
                _json(folder/"measurements.json",witness["measurements"])
                full = ordinal < len(items) or ordinal%args.full_every == 0 or ordinal == len(events)-1
                all_files, kept = finalize_files(out,folder,runtime,full)
                record = {**arrival,"ready_sha256":marker_sha, "source_id":item["item_id"],
                          "specimen_source_id":item.get("source_id"), "unit":state["unit"], "attempt":attempt_no,
                          "ready_ns":ready, "start_ns":start,"backlog_at_enqueue":backlog,
                          "neural_calls":calls,"witness":witness,"transport":runtime.rows,
                          "stages_ms":{k:v for k,v in case.items() if k.endswith("_ms")},
                          "full_witness":full,"files":all_files,"retained":kept,
                          "plan_sha256":state["plan_sha256"],"success":True}
                _json(folder/"event.json",record)
                receipt_sha = sha256_file(folder/"event.json")
                verified = perf_counter_ns()
                latency = (verified - arrival["simulated_arrival_ns"])/1e9
                entry = {"event_id":eid,"source_id":item["item_id"],"unit":state["unit"],"success":True,
                         "scheduled_ns":arrival["scheduled_ns"], "simulated_arrival_ns":arrival["simulated_arrival_ns"],
                         "ready_ns":ready,"start_ns":start,"verified_ns":verified,"verified_utc":utc(),
                         "latency_s":latency,"scheduled_to_verified_s":(verified-arrival["scheduled_ns"])/1e9,
                         "deadline_missed":None if args.deadline_s is None else
                             (verified-arrival["scheduled_ns"])/1e9 > args.deadline_s,
                         "arrival_deadline_missed":None if args.deadline_s is None else latency > args.deadline_s,
                         "resources":resources(attempt.get("plus_pid")),
                         "neural_calls":calls,"stages_ms":record["stages_ms"],"retained":kept,
                         "receipt":(folder/"event.json").relative_to(out).as_posix(),
                         "receipt_sha256":receipt_sha}
                append(out/"events.jsonl",entry)
                state["completed"] += 1
                active = None
            attempt["last_verified_ns"] = verified
            if companion:
                companion.finish()
                attempt["companion_receipt_sha256"] = sha256_file(out/"companion"/"receipt.json")
            if state["completed"] == len(events) and args.observation_s:
                stop.wait(max(0,(origin+round(args.observation_s*1e9)-perf_counter_ns())/1e9))
            attempt["resident_end_ns"] = perf_counter_ns()
            attempt["resident_end_resources"] = resources(attempt.get("plus_pid"))
            synchronize("end")
            state["status"] = "complete" if state["completed"] == len(events) else "interrupted"
        except BaseException as exc:
            state["status"] = "failed"
            failure = {"event_id":active,"error":repr(exc),"success":False,"observed_utc":utc()}
            state["failures"].append(failure)
            if active:
                append(out/"events.jsonl", failure)
            raise
        finally:
            stop.set()
            if producer:
                producer.join()
            try:
                if companion and companion.thread and companion.thread.is_alive():
                    companion.finish(abort=True)
                if runtime:
                    runtime.close()
            except BaseException as exc:
                state["status"] = "failed"
                state["failures"].append({"phase":"runtime_close","error":repr(exc)})
                raise
            finally:
                physical = attempt_dir/"transport"/"receipt.json"
                if physical.is_file():
                    attempt["physical_receipt_sha256"] = sha256_file(physical)
                    attempt["physical_totals"] = {k:json.loads(physical.read_bytes()).get(k) for k in
                                                  ("status","submitted","received","model_uploads")}
                attempt["session_end_ns"] = perf_counter_ns()
                attempt["ended_utc"] = utc()
                _json(receipt,state)
    return state


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=(NASA,RESNET16,SPOT,DNAI))
    p.add_argument("--backend", required=True, choices=("cpu","kl720"))
    for key in ("data-root","input","reference","out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--input-sha256")
    p.add_argument("--events", type=int, required=True)
    p.add_argument("--interval-s", type=float, default=0)
    p.add_argument("--observation-s", type=float, default=0)
    p.add_argument("--deadline-s", type=float)
    p.add_argument("--plus-python", type=Path)
    p.add_argument("--port", type=int)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--dnai-limited-threads", action="store_true")
    p.add_argument("--companion-input", type=Path)
    p.add_argument("--companion-sha256")
    p.add_argument("--companion-only", action="store_true")
    p.add_argument("--offline-guard", action="store_true")
    p.add_argument("--full-every", type=int, default=1)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    report = run(parser().parse_args())
    print(json.dumps({"status":report["status"], "completed":report["completed"]}), flush=True)
    raise SystemExit(0 if report["status"] == "complete" else 75)
