"""One staged queue submission. Verification never touches the device."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import research_workflow as w
from .audit_utils import sha256_file
from .hardware.spotiflow_plus import DLL_SHA
from .research_batch import _plan
from .research_kl720_review import _batch
from .research_manifest import load_acquisitions
from .research_resident import BATCH, WorkspaceSession
from .research_session_audit import verify_session
from .research_session_close import NAME
from .research_session_proof import read_json
from .research_usb_worker import checked, tensor

_ROUTES = {"r1": w.NASA, "spotiflow": w.SPOT}
_LAUNCH = "queue-launcher.json"


def _input(model, manifest, physical):
    checked(type(physical) is bool and model in _ROUTES, "Invalid queue mode or route")
    checked(manifest.suffix.lower() == ".csv" and manifest.is_file(), "Expected one acquisition CSV")
    route = _ROUTES[model]
    rows = _plan(manifest) if route == w.SPOT else load_acquisitions(manifest, route)
    checked(len(rows) == 1, "Expected exactly one acquisition per queue job")
    return route, rows[0]


def _launcher(blob, digest, physical):
    result = read_json(blob)
    checked(result["schema"] == "radedge-desktop-job-v1" and result["source_sha256"] == digest
            and result["hardware_requested"] is physical
            and result["physical_inference_verified_by_launcher"] is False
            and result["biological_validation_performed_by_launcher"] is False
            and result["action"] == ("research-workflow" if physical else w.PREFLIGHT)
            and result["status"] == "COMMAND_RETURNED_REVIEW_CORE_RECORDS"
            and type(result["exit_code"]) is int and result["exit_code"] == 0 and result["error"] is None,
            "Queue launcher failed or belongs to a different submission")


def _preflight(host, worker, output):
    # A preflight can only produce this closed set of files. In particular,
    # orphaned replies must not be mistaken for an unused job after interruption.
    for folder, expected in (
        (output, {_LAUNCH, "receipt.json", "inputs", "transport"}),
        (output / "inputs", {"plan.json", "input-00000.npy"}),
        (output / "transport", {"receipt.json"}),
    ):
        checked({p.name for p in folder.iterdir()} == expected, "Unexpected preflight files")

    common = {"schema", "model", "scope", "status", "plan_sha256", "nef_sha256",
              "model_uploads", "physical_execution", "inputs_verified"}
    host_fields = {"backend", "engineering_qualification", "independent_biological_validation",
                   "total", "command", "transport_receipt_sha256", "completed", "host_entry_utc",
                   "host_prepare_ms", "elapsed_host_to_files_ms"}
    worker_fields = {"rows", "runtime", "dll_sha256", "plus_import_ms", "plus_identity_ms"}
    for record, fields in ((host, host_fields), (worker, worker_fields)):
        extra = set(record) - common - fields
        checked(not extra, f"Unexpected preflight fields: {sorted(extra)}")
        checked(record["physical_execution"] is False and type(record["inputs_verified"]) is int
                and record["inputs_verified"] == 1, "Invalid offline input check")
        checked(type(record["model_uploads"]) is int and record["model_uploads"] == 0,
                "Unexpected preflight model_uploads")
    checked(type(host["completed"]) is int and host["completed"] == 0 and worker["rows"] == []
            and host["engineering_qualification"] is host["independent_biological_validation"] is False
            and worker["runtime"] == "3.2.0" and worker["dll_sha256"] == DLL_SHA,
            "Contradictory preflight evidence")
    cmd = host["command"]
    checked(isinstance(cmd, list) and len(cmd) in (15, 17) and all(isinstance(v, str) and v for v in cmd)
            and cmd[1:6] == ["-B", "-u", "-m", "radiation_edge_ai.research_usb_worker", "--data-root"]
            and cmd[7:10] == ["--model", host["model"], "--plan"]
            and cmd[11:14] == ["--plan-sha256", host["plan_sha256"], "--out"]
            and (len(cmd) == 15 or (cmd[15] == "--port" and cmd[16].isdigit()))
            and all(Path(cmd[i]).is_absolute() for i in (0, 6, 10, 14))
            and Path(cmd[10]) == Path(cmd[14]).parent / "inputs/plan.json"
            and Path(cmd[14]).name == "transport", "Contradictory preflight command")


def verify(model: str, manifest: Path, output: Path, *, physical: bool = False) -> dict:
    """Reopen a committed result or check a staging directory before publication."""
    manifest = Path(manifest).resolve(strict=True)
    output = Path(output).resolve(strict=True)
    route, source = _input(model, manifest, physical)
    digest = sha256_file(manifest)
    for name in (_LAUNCH, "receipt.json", "inputs/input-00000.npy", "inputs/plan.json", "transport/receipt.json"):
        checked((output / name).resolve(strict=True) == output / name, "Unexpected redirected queue file")
    launch = (output / _LAUNCH).read_bytes()
    _launcher(launch, digest, physical)
    raw = (output / "receipt.json").read_bytes()
    host = read_json(raw)
    plan, worker = _batch(output, host, route, "complete" if physical else "offline_preflight")
    checked(type(host["total"]) is int and host["total"] == 1 and len(plan["rows"]) == 1,
            "Expected a single staged acquisition")
    row = plan["rows"][0]
    checked(row["item_id"] == source["item_id"] and row["tensor"] == "input-00000.npy"
            and json.dumps(row["input"], sort_keys=True) == json.dumps(source, sort_keys=True),
            "Queue result does not belong to the submitted acquisition")
    x = tensor(output / "inputs/input-00000.npy", row["tensor_sha256"], route)
    checked(hashlib.sha256(x.tobytes()).hexdigest() == row["tensor_bytes_sha256"], "Tensor bytes differ")
    if physical:
        report = verify_session([output])
        checked(report["ok"] and report["status"] == report["cleanup"] == "verified",
                "Queue physical evidence or shutdown unverified")
        group, = report["sessions"]
        checked(group["close_reason"] == "release" and group["uploads"] == group["tensors"] == 1
                and group["jobs"][0]["receipt_sha256"] == hashlib.sha256(raw).hexdigest(),
                "Expected one upload, one reply and explicit release")
    else:
        _preflight(host, worker, output)
    proof = dict(model=model, item_id=source["item_id"], physical=physical, status=host["status"],
                manifest_sha256=digest, receipt_sha256=hashlib.sha256(raw).hexdigest(),
                launcher_sha256=hashlib.sha256(launch).hexdigest(), plan_sha256=host["plan_sha256"],
                transport_receipt_sha256=host["transport_receipt_sha256"], uploads=host["model_uploads"],
                submitted=worker.get("submitted", 0), verified_replies=worker.get("verified_replies", 0),
                cleanup="verified" if physical else "not_applicable", session_id=host.get("session_id"),
                request_id=host.get("request_id"), close_sha256=sha256_file(output / NAME) if physical else None)
    if physical:
        instrument = [int(str(worker["device"]["kn_number"]), 0), worker["system"]["firmware_version"]]
        proof["instrument_sha256"] = hashlib.sha256(json.dumps(instrument).encode()).hexdigest()
    return proof


def execute(data_root: Path, model: str, manifest: Path, output: Path, *, physical: bool = False) -> dict:
    """Launch once. The caller owns the durable intent and any interruption handling."""
    repo = Path(__file__).resolve().parents[2]
    checked((repo / "src/radiation_edge_ai/acquisition_executor.py").resolve() == Path(__file__).resolve(),
            "Run queue dispatch from the source checkout")
    manifest, output = Path(manifest).resolve(strict=True), Path(output).resolve()
    route, _ = _input(model, manifest, physical)
    settings, job = w.make_job(repo, w.discover(data_root, scan=False), route, w.RESEARCH, w.NPU,
                               str(manifest), str(output), preflight=not physical)
    # Never let an abbreviated --execute flag or alternate source root
    # turn an offline input check into device work.
    checked(job.argv[1:5] == ("-B", "-u", "-m", BATCH) and job.hardware_requested is physical
            and job.runtime_source_root is None and job.assay_id == route and job.backend == w.NPU
            and job.action == ("research-workflow" if physical else w.PREFLIGHT)
            and job.output == str(output) and job.source == str(manifest)
            and [a for a in job.argv if a.startswith("--e")] == (["--execute"] if physical else [])
            and job.source_sha256 == sha256_file(manifest),
            "Unexpected queue dispatch")
    session = WorkspaceSession() if physical else None
    try:
        launcher = w.run_workflow(job, settings, repo, lambda line: None, session=session)
        blob = launcher.read_bytes()
        _launcher(blob, job.source_sha256, physical)
        # Preserve the launch evidence before a verified release. Reconciliation
        # still requires both this file and the independently checked close record.
        with (output / _LAUNCH).open("xb") as stream:
            stream.write(blob)
    finally:
        if session is not None:
            session.close()
    if session is not None:
        checked(not session.needs_close and not session.shutdown_error and not session.close_record_error
                and session.export_digest == sha256_file(output / "receipt.json"),
                "Session release or exported receipt unverified")
    return verify(model, manifest, output, physical=physical)
