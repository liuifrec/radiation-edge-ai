"""Launch one fresh research application or resident event runner in an accountable Windows job."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from radiation_edge_ai.efficiency_accounting import measure
from radiation_edge_ai.research_workflow import (
    MODEL_RUNTIME,
    MODELS,
    NPU,
    ONNX,
    RESEARCH,
    discover,
    make_job,
)

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for part in iter(lambda: stream.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_bytes())


def failed_evidence(args, record):
    """Retain device counters, errors and independently bound completed resident events."""
    product = Path(record["product"])
    evidence = {"transport": [], "verified_prefix": [], "errors": []}
    for field in ("verification", "event_journal_sha256", "companion"):
        record.pop(field, None)
    record.update(failure_evidence=evidence, qualification="failed", completed=0)
    receipt = product / "receipt.json"
    if receipt.is_file():
        record["product_receipt_sha256"] = digest(receipt)
        app = load(receipt)
        evidence["application"] = {
            k: app[k]
            for k in ("status", "completed", "total", "expected", "error", "failures")
            if k in app
        }
    transport = [
        product / "transport/receipt.json",
        *sorted(product.glob("attempts/*/transport/receipt.json")),
    ]
    for file in transport:
        if file.is_file():
            data = load(file)
            evidence["transport"].append(
                {
                    "path": file.relative_to(product).as_posix(),
                    "sha256": digest(file),
                    "reply_rows": len(data.get("rows", [])),
                    **{
                        k: data[k]
                        for k in ("status", "model_uploads", "submitted", "received", "error")
                        if k in data
                    },
                }
            )
    events = product / "events.jsonl"
    if not events.is_file():
        return
    evidence["journal_sha256"] = digest(events)
    if not args.references or not receipt.is_file():
        return
    from radiation_edge_ai.efficiency_reference import load_reference

    refs = load_reference(args.references, args.reference_sha256, args.model, args.backend)
    plan_file = product / "plan.json"
    plan = load(plan_file)
    if (
        digest(plan_file) != app["plan_sha256"]
        or plan["manifest_sha256"] != record["input_sha256"]
        or plan["reference_sha256"] != args.reference_sha256
    ):
        raise ValueError("Failed session's acquisition provenance differs")
    for idx, line in enumerate(events.read_bytes().splitlines()):
        event = json.loads(line)
        if not event.get("success"):
            evidence["errors"].append(
                {"event_id": event.get("event_id"), "error": event.get("error")}
            )
            break
        event_id = event["event_id"]
        source = plan["source_ids"][idx % len(plan["source_ids"])]
        path = product / "events" / f"event-{idx:06d}" / "event.json"
        if (
            event_id != path.parent.name
            or event["source_id"] != source
            or digest(path) != event["receipt_sha256"]
        ):
            raise ValueError("Failed session's completed prefix receipt differs")
        detail = load(path)
        witness = detail["witness"]
        if (
            detail["plan_sha256"] != app["plan_sha256"]
            or not detail["success"]
            or detail["source_id"] != source
            or detail["event_id"] != event_id
            or any(
                witness.get(k) != v
                for k, v in refs[source].items()
                if k
                in (
                    "files",
                    "source_sha256",
                    "tensor_bytes_sha256",
                    "packed_sha256",
                    "measurements",
                )
            )
        ):
            raise ValueError("Failed session's scientific contract differs")
        evidence["verified_prefix"].append(
            {
                "event_id": event_id,
                "source_id": source,
                "receipt_sha256": event["receipt_sha256"],
                "neural_calls": event["neural_calls"],
                "latency_s": event["latency_s"],
            }
        )
        record["completed"] = idx + 1


def product_receipt(path, model, backend, assigned):
    r = load(path / "receipt.json")
    if (
        r.get("model") != model
        or r.get("status") != "complete"
        or r.get("completed") != assigned
        or len(r.get("items", [])) != assigned
    ):
        raise ValueError("Application did not complete all assigned acquisitions")
    if backend == "kl720" and not (r.get("physical_execution") and r.get("model_uploads") == 1):
        raise ValueError("Incomplete physical application evidence")
    for name, expected in (r.get("outputs") or r.get("exports") or {}).items():
        file = (path / name).resolve()
        if path.resolve() not in file.parents or digest(file) != expected:
            raise ValueError("Changed application export: " + name)
    stage_ms = []
    for i, item in enumerate(r["items"]):
        stage_ms.append(
            {
                "index": i,
                "item_id": item.get("item_id"),
                "stage_ms": {
                    k: v
                    for k, v in item.items()
                    if k.endswith("_ms") and isinstance(v, (float, int))
                },
            }
        )
    return {
        "product_receipt_sha256": digest(path / "receipt.json"),
        "completed": r["completed"],
        "model_uploads": r.get("model_uploads"),
        "submitted": r.get("submitted"),
        "stage_measurements": stage_ms,
        "runtime": r.get("runtime"),
        "attempts": r.get("attempts"),
        "host_entry_utc": r.get("host_entry_utc"),
    }


def resident_receipt(out, record):
    product = out / "product"
    result = load(product / "receipt.json")
    marks = record["resources"]["phase_marks"]
    if set(marks) != {"start", "end"}:
        raise ValueError("Missing whole-tree resident phase counters")
    record["tree_cpu_core_s"] = marks["end"]["tree_cpu_core_s"] - marks["start"]["tree_cpu_core_s"]
    companion_file = product / "companion/receipt.json"
    if companion_file.is_file():
        companion = load(companion_file)
        if companion["status"] != "complete" or companion["completed"] != record["assigned"]:
            raise ValueError("Companion acquisition or preview verification incomplete")
        companion_path = product / "companion/events.jsonl"
        rows = [
            json.loads(line) for line in companion_path.read_bytes().splitlines() if line.strip()
        ]
        if len(rows) != record["assigned"] or len({e["event_id"] for e in rows}) != len(rows):
            raise ValueError("Duplicate or missing companion events")
        for e in rows:
            path = (product / "companion" / e["preview"]).resolve(strict=True)
            if (
                product / "companion" not in path.parents
                or not e["success"]
                or digest(path) != e["preview_sha256"]
            ):
                raise ValueError("Companion verification failed")
        record["companion"] = {
            "receipt_sha256": digest(companion_file),
            "journal_sha256": digest(companion_path),
            "completed": len(rows),
            "thread_cpu_s": companion["companion_thread_cpu_s"],
        }
    if result["schema"] == "efficiency_companion_v1":
        record.update(
            product_receipt_sha256=digest(product / "receipt.json"),
            completed=0,
            workload="companion_only",
            qualification="companion_valid",
            submitted=0,
            wall_s=(result["resident_end_resources"]["monotonic_ns"] - result["origin_ns"]) / 1e9,
        )
        return
    events_path = product / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_bytes().splitlines() if line.strip()]
    if len(events) != record["assigned"] or len({e["event_id"] for e in events}) != len(events):
        raise ValueError("Duplicate or missing acquisition events")
    for e in events:
        if e["success"]:
            file = (product / e["receipt"]).resolve(strict=True)
            if product not in file.parents or digest(file) != e["receipt_sha256"]:
                raise ValueError("Resident event journal authentication failed")
    valid = [e for e in events if e["success"]]
    record.update(
        completed=len(valid),
        product_receipt_sha256=digest(product / "receipt.json"),
        event_journal_sha256=digest(events_path),
        unique_sources=len({e["source_id"] for e in valid}),
        submitted=sum(e.get("neural_calls", 0) for e in events),
    )
    attempt = result["attempts"][-1]
    record.update(
        wall_s=(attempt["resident_end_ns"] - attempt["resident_start_ns"]) / 1e9,
        last_verified_s=(attempt["last_verified_ns"] - attempt["resident_start_ns"]) / 1e9,
    )
    if (
        record.get("companion")
        and attempt["companion_receipt_sha256"] != record["companion"]["receipt_sha256"]
    ):
        raise ValueError("Changed companion receipt")
    if record["wall_s"] <= 0 or record["tree_cpu_core_s"] < 0:
        raise ValueError("Nonmonotonic resident boundary")
    if result.get("status") != "complete" or len(valid) != len(events):
        raise ValueError("Incomplete resident acquisition session")
    record["qualification"] = "contract_valid"


def trial(args):
    out = args.out.resolve()
    root = args.data_root.resolve(strict=True)
    if (
        root not in out.parents
        or not 0 < args.timeout_s
        or (bool(args.references) != bool(args.reference_sha256))
    ):
        raise ValueError(
            "Use a fresh output below data-root, a positive timeout, and both reference arguments together"
        )
    if args.references and digest(args.references) != args.reference_sha256:
        raise ValueError("Frozen reference journal changed")
    source = args.input.resolve(strict=True)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        assigned = sum(1 for _ in csv.DictReader(stream))
    if not assigned or (
        args.events is not None
        and (args.events <= 0 or (args.boundary == "fresh" and args.events != assigned))
    ):
        raise ValueError("Empty acquisition manifest")
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8:backslashreplace",
        RADEDGE_DATA_ROOT=str(root),
        RADEDGE_MODEL_ROOT=str(root / "models"),
        RADEDGE_CACHE_ROOT=str(root / "cache"),
    )
    record = {
        "schema": "efficiency_trial_v1",
        "boundary": args.boundary,
        "model": args.model,
        "backend": args.backend,
        "input": str(source),
        "input_sha256": digest(source),
        "assigned": assigned,
        "product": str(out / "product"),
        "reference_sha256": args.reference_sha256,
        "qualification": "instrumentation_only",
        "status": "started",
        "energy_status": "unmeasured",
    }
    try:
        inventory = discover(root, scan=False)
        if args.python:
            inventory["runtimes"][MODEL_RUNTIME[args.model]] = str(args.python.resolve(strict=True))
        if args.plus_python:
            inventory["runtimes"]["plus"] = str(args.plus_python.resolve(strict=True))
        if args.port is not None:
            inventory["port"] = args.port
        if inventory["runtimes"]["plus"]:
            env["RADEDGE_KL720_PYTHON"] = inventory["runtimes"]["plus"]
        settings, job = make_job(
            ROOT,
            inventory,
            args.model,
            RESEARCH,
            NPU if args.backend == "kl720" else ONNX,
            str(source),
            str(out / "product"),
        )
        argv = list(job.argv)
        if args.boundary == "resident":
            env["REAI_EFFICIENCY_SYNC"] = str(out / "sync")
            argv = [
                argv[0],
                "-B",
                "-u",
                "-m",
                "radiation_edge_ai.efficiency_events",
                "--model",
                args.model,
                "--backend",
                args.backend,
                "--input",
                str(source),
                "--out",
                str(out / "product"),
                "--data-root",
                str(root),
                "--events",
                str(args.events or assigned),
            ]
            record["assigned"] = args.events or assigned
            if args.backend == "kl720":
                argv.extend(["--plus-python", settings.kl720_python, "--execute"])
                if inventory.get("port") is not None:
                    argv.extend(["--port", str(inventory["port"])])
            if args.references:
                argv.extend(
                    [
                        "--reference",
                        str(args.references),
                        "--reference-sha256",
                        args.reference_sha256,
                    ]
                )
            argv.extend(["--input-sha256", record["input_sha256"]])
            argv.extend(args.runner_arg)
        save(
            out / "command.json",
            {
                "argv": argv,
                "cwd": str(ROOT),
                "source_sha256": record["input_sha256"],
                "timeout_s": args.timeout_s,
                "model": args.model,
                "backend": args.backend,
            },
        )
        resource = measure(
            argv,
            ROOT,
            env,
            out,
            args.timeout_s,
            growth_guard_bytes=getattr(args, "growth_guard_bytes", None),
        )
        record["resources"] = resource
        save(out / "resources.json", resource)
        if resource["exit_code"] != 0 or resource["timed_out"] or resource["storage_stopped"]:
            raise ValueError(
                f"Application exit {resource['exit_code']}, timed_out={resource['timed_out']}"
            )
        if args.boundary == "fresh":
            audit_start = time.perf_counter_ns()
            audit_cpu = time.process_time_ns()
            record.update(product_receipt(out / "product", args.model, args.backend, assigned))
            if args.references:
                from radiation_edge_ai.efficiency_fresh_verify import verify

                record["verification"] = verify(args, record)
                record["qualification"] = "contract_valid"
                record["unique_sources"] = len({e["source_id"] for e in record["verification"]})
            record["verifier_cpu_core_s"] = (time.process_time_ns() - audit_cpu) / 1e9
            record["verifier_wall_s"] = (time.perf_counter_ns() - audit_start) / 1e9
            record["wall_s"] = resource["wall_s"] + record["verifier_wall_s"]
            record["tree_cpu_core_s"] = resource["tree_cpu_core_s"] + record["verifier_cpu_core_s"]
        else:
            resident_receipt(out, record)
        record["status"] = "complete"
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        try:
            failed_evidence(args, record)
        except (ValueError, OSError, KeyError, TypeError) as audit_error:
            record["failure_audit_error"] = f"{type(audit_error).__name__}: {audit_error}"
    finally:
        record["retained_output_bytes"] = sum(
            p.stat().st_size for p in out.rglob("*") if p.is_file()
        )
        save(out / "trial.json", record)
    print(
        json.dumps({k: record.get(k) for k in ("status", "qualification", "completed", "error")}),
        flush=True,
    )
    return 0 if record["status"] == "complete" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boundary", choices=["fresh", "resident"])
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--backend", choices=["cpu", "kl720"], required=True)
    for name in ("input", "data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--plus-python", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--reference-sha256")
    parser.add_argument("--events", type=int)
    parser.add_argument("--runner-arg", action="append", default=[])
    sys.exit(trial(parser.parse_args()))
