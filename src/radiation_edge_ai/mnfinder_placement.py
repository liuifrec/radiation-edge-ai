"""Bounded, instrumented placement probe for the authenticated MNFinder export.

The host and the pinned Python 3.7 container both use this stdlib-only module.
This command never calibrates, generates a BIE/NEF, or accesses a USB device.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
GRAPH = "620f3992612aa4cb3d90ad95ce146e62a8107d9ad682d68698b52b5f54b939ec"
PARITY = "7a08a4a9212324693274f7cb65b2ad8cf7fd633d68741e2b85b0c7da813055cf"
DEFAULT_TIMEOUT = 240
STARTUP_ALLOWANCE = 300
VENDOR_ROOTS = (
    "/evidence/work",
    "/data1/kneron_flow",
    "/data1/compiler",
    "/workspace/.tmp",
    "/tmp",
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_export(source):
    source = Path(source).resolve(strict=True)
    receipt = source / "parity.json"
    parity = json.loads(receipt.read_text(encoding="utf-8"))
    witnesses = parity.get("witnesses", [])
    if not (
        sha(receipt) == PARITY
        and sha(source / "mnfinder.onnx") == GRAPH
        and parity.get("passed") is True
        and parity.get("onnx_sha256") == GRAPH
        and len(witnesses) == 16
        and all(
            w.get("finite") is True and w.get("allclose") is True and w.get("argmax_changes") == 0
            for w in witnesses
        )
    ):
        raise ValueError("Exact parity-qualified MNFinder graph and receipt required")
    return source


def stage(root, name, state):
    value = {
        "stage": name,
        "state": state,
        "utc": datetime.now(timezone.utc).isoformat(),
        "monotonic_seconds": time.monotonic(),
    }
    with (root / "stages.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    write_json(root / "progress.json", value)
    print(f"[MNFinder placement] {name}: {state}", flush=True)


def worker(source, root):
    from .nasa_bps import kneron_candidate_screen as sdk

    report = {
        "support_status": "unknown",
        "onnx_sha256": GRAPH,
        "parity_sha256": PARITY,
        "physical_execution": False,
        "ptq_attempted": False,
        "nef_attempted": False,
    }
    code = 3
    try:
        stage(root, "verify_export", "started")
        verify_export(source)
        stage(root, "verify_export", "complete")
        stage(root, "load_vendor_runtime", "started")
        onnx, ktc, optimizer = sdk._load_runtime()
        report["versions"] = {"onnx": onnx.__version__, "ktc": getattr(ktc, "__version__", None)}
        stage(root, "load_vendor_runtime", "complete")
        stage(root, "onnx_checker", "started")
        graph = onnx.load(str(source / "mnfinder.onnx"))
        onnx.checker.check_model(graph)
        report["original_graph"] = sdk.graph_summary(graph)
        stage(root, "onnx_checker", "complete")
        stage(root, "onnx_optimizer", "started")
        optimize = optimizer.optimize if optimizer else ktc.onnx_optimizer.onnx2onnx_flow
        graph = optimize(graph)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(root / "optimized.onnx"))
        report["optimized_sha256"] = sha(root / "optimized.onnx")
        report["optimized_graph"] = sdk.graph_summary(graph)
        stage(root, "onnx_optimizer", "complete")
        stage(root, "placement_context", "started")
        context = sdk.graph_cpu_context(graph, onnx)
        write_json(root / "graph_context.json", context)
        before = sdk.snapshot_artifacts(VENDOR_ROOTS)
        started_ns = time.time_ns()
        write_json(root / "artifact_snapshot.json", {"before": before, "started_ns": started_ns})
        stage(root, "placement_context", "complete")
        stage(root, "kl720_ip_evaluation", "started")
        with sdk._vendor_log(root / "evaluation.log"):
            result = ktc.ModelConfig(32795, "0001", "720", onnx_model=graph).evaluate()
            print(result, flush=True)
        stage(root, "kl720_ip_evaluation", "complete")
        copied, rejected = sdk.harvest_artifacts(
            VENDOR_ROOTS, before, started_ns, root / "artifacts"
        )
        report["rejected_artifacts"] = rejected
        report.update(
            sdk.classify_evidence(
                (root / "evaluation.log").read_text(errors="replace"), copied, context
            )
        )
        code = sdk.EXIT_CODES[report["support_status"]]
    except Exception as exc:  # noqa: BLE001 - unknown SDK exceptions must leave a failure receipt.
        report["error"] = f"{type(exc).__name__}: {exc}"
        stage(root, "worker", "failed")
    finally:
        write_json(root / "vendor.json", report)
    return code


def process_observation(pid, proc_root=Path("/proc")):
    """Read a process and its descendants; summed RSS double-counts shared pages."""
    processes = {}
    for path in proc_root.iterdir():
        if not path.name.isdigit():
            continue
        try:
            stat = (path / "stat").read_text()
            end = stat.rindex(")")
            ppid = int(stat[end + 2 :].split()[1])
            status = (path / "status").read_text().splitlines()
            rss = next(
                (int(line.split()[1]) * 1024 for line in status if line.startswith("VmRSS:")), None
            )
            processes[int(path.name)] = {
                "pid": int(path.name),
                "ppid": ppid,
                "name": stat[stat.index("(") + 1 : end],
                "rss_bytes": rss,
            }
        except (OSError, ValueError, IndexError):
            continue
    members = {pid}
    while True:
        found = {number for number, row in processes.items() if row["ppid"] in members}
        if found.issubset(members):
            break
        members.update(found)
    rows = [processes[number] for number in sorted(members) if number in processes]
    memory = None
    for path in (
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            memory = int(path.read_text().strip())
            break
        except (OSError, ValueError):
            pass
    return {
        "processes": rows,
        "sum_rss_bytes": sum(row["rss_bytes"] or 0 for row in rows),
        "container_memory_bytes": memory,
    }


def stop_group(process):
    """Terminate only this isolated worker process group, including compiler children."""
    for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
        # The leader may exit while a compiler child ignores TERM.
        if sig == signal.SIGTERM:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        break


def monitor(command, root, timeout_seconds, interval=1.0):
    """Run a Linux worker in its own group and retain observations before timeout."""
    started = time.monotonic()
    timed_out = False
    # ExitStack keeps this valid on the pinned Python 3.7 interpreter as well.
    with ExitStack() as files:
        log = files.enter_context((root / "worker.log").open("xb"))
        observations = files.enter_context((root / "resources.jsonl").open("x", encoding="utf-8"))
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while True:
                elapsed = time.monotonic() - started
                row = process_observation(process.pid)
                row["elapsed_seconds"] = elapsed
                observations.write(json.dumps(row) + "\n")
                observations.flush()
                if process.poll() is not None:
                    break
                if elapsed >= timeout_seconds:
                    timed_out = True
                    break
                time.sleep(min(interval, max(0, timeout_seconds - elapsed)))
        finally:
            if process.poll() is None:
                stop_group(process)
    return {
        "timed_out": timed_out,
        "worker_returncode": process.returncode,
        "worker_elapsed_seconds": time.monotonic() - started,
        "timeout_seconds": timeout_seconds,
        "memory_note": "sum_rss_bytes sums worker and live descendants; shared pages may be counted more than once",
    }


def collect_partial(root):
    """Preserve fresh diagnostic files after a stopped worker without qualifying them."""
    from .nasa_bps import kneron_candidate_screen as sdk

    snapshot = root / "artifact_snapshot.json"
    if not snapshot.is_file():
        return {
            "partial_artifacts": [],
            "partial_note": "Evaluation artifact snapshot was not reached",
        }
    try:
        source = json.loads(snapshot.read_text())
        copied, rejected = sdk.harvest_artifacts(
            VENDOR_ROOTS, source["before"], source["started_ns"], root / "partial_artifacts"
        )
        return {"partial_artifacts": copied, "rejected_partial_artifacts": rejected}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"partial_harvest_error": f"{type(exc).__name__}: {exc}"}


def supervise(source, root, timeout_seconds):
    command = [
        sys.executable,
        "-u",
        "-B",
        "-m",
        "radiation_edge_ai.mnfinder_placement",
        "worker",
        str(source),
        str(root),
    ]
    measured = monitor(command, root, timeout_seconds)
    code = measured["worker_returncode"]
    report = dict(
        measured,
        support_status="unknown",
        physical_execution=False,
        ptq_attempted=False,
        nef_attempted=False,
    )
    if measured["timed_out"] or code != 0:
        report.update(collect_partial(root))
    vendor = root / "vendor.json"
    if vendor.is_file():
        result = json.loads(vendor.read_text())
        report["vendor_report_sha256"] = sha(vendor)
        if not measured["timed_out"] and code == 0 and result.get("support_status") == "supported":
            report["support_status"] = "supported"
        elif (
            not measured["timed_out"]
            and code == 2
            and result.get("support_status") == "unsupported"
        ):
            report["support_status"] = "unsupported"
    report["termination"] = "timeout" if measured["timed_out"] else "worker_exited"
    write_json(root / "probe.json", report)
    if measured["timed_out"]:
        return 124
    return code if code in (2, 3) or (code == 0 and report["support_status"] == "supported") else 3


def docker_command(source, output, source_package, name, timeout_seconds):
    return [
        "docker",
        "run",
        "--name",
        name,
        "--pull",
        "never",
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "3g",
        "--env",
        "PYTHONPATH=/code",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{source_package}:/code/radiation_edge_ai:ro",
        "-v",
        f"{source}:/source:ro",
        "-v",
        f"{output}:/evidence",
        "-w",
        "/evidence/work",
        "--entrypoint",
        "/workspace/miniconda/bin/python",
        IMAGE,
        "-u",
        "-B",
        "-m",
        "radiation_edge_ai.mnfinder_placement",
        "supervise",
        "/source",
        "/evidence",
        "--timeout-seconds",
        str(timeout_seconds),
    ]


def host(source, output, execute=False, timeout_seconds=DEFAULT_TIMEOUT, reason=None):
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
    ):
        raise ValueError("timeout_seconds must be a positive integer")
    if timeout_seconds > DEFAULT_TIMEOUT and not (reason and reason.strip()):
        raise ValueError("A longer probe needs --reason describing the preceding evidence")
    source = verify_export(source)
    output = Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("Keep probe output outside the authenticated export directory")
    output.mkdir(parents=True, exist_ok=False)
    (output / "work").mkdir()
    name = "radedge-mnfinder-" + uuid.uuid4().hex
    # Mount only our package, never a host site-packages directory whose modern
    # NumPy/ONNX libraries would shadow the pinned Python 3.7 SDK dependencies.
    package = Path(__file__).resolve().parent
    command = docker_command(source, output, package, name, timeout_seconds)
    report = {
        "schema": "mnfinder_placement_probe_v1",
        "image": IMAGE,
        "command": command,
        "onnx_sha256": GRAPH,
        "export_receipt_sha256": PARITY,
        "probe_source_sha256": sha(Path(__file__)),
        "classifier_source_sha256": sha(package / "nasa_bps/kneron_candidate_screen.py"),
        "timeout_seconds": timeout_seconds,
        "startup_allowance_seconds": STARTUP_ALLOWANCE,
        "extension_reason": reason,
        "status": "preflight_only",
        "support_status": "unknown",
        "physical_execution": False,
        "ptq_attempted": False,
        "nef_attempted": False,
        "returncode": None,
    }
    write_json(output / "screen.json", report)
    if not execute:
        print(
            "Authenticated MNFinder input. Preflight only; add --execute with a fresh output directory."
        )
        return 0
    started = time.monotonic()
    code = 3
    try:
        report["status"] = "running"
        write_json(output / "screen.json", report)
        with (output / "container.log").open("xb") as log:
            process = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=timeout_seconds + STARTUP_ALLOWANCE + 20,
            )
        code = process.returncode
        report["returncode"] = code
        report["status"] = "container_exited"
        probe = output / "probe.json"
        if probe.is_file():
            measured = json.loads(probe.read_text())
            if code == 0 and measured.get("support_status") == "supported":
                report["support_status"] = "supported"
            elif code == 2 and measured.get("support_status") == "unsupported":
                report["support_status"] = "unsupported"
            report["termination"] = measured.get("termination")
        if report["support_status"] == "unknown" and code == 0:
            code = 3
    except subprocess.TimeoutExpired:
        report["status"] = "host_timeout"
        code = 124
    except OSError as exc:
        report.update(status="launch_failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        # The container is deliberately not --rm so its final OOM/exit state can be recorded.
        for label, arguments in (
            ("container_state", ["inspect", "--format", "{{json .State}}", name]),
            ("cleanup", ["rm", "--force", name]),
        ):
            try:
                result = subprocess.run(
                    ["docker"] + arguments, capture_output=True, text=True, check=False, timeout=15
                )
                report[label] = {
                    "returncode": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            except (OSError, subprocess.TimeoutExpired) as exc:
                report[label] = {"error": f"{type(exc).__name__}: {exc}"}
        report["exit_code"] = code
        report["artifacts"] = {
            str(path.relative_to(output).as_posix()): sha(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "screen.json"
        }
        write_json(output / "screen.json", report)
    print(
        "MNFinder placement: {}; execution status: {}; receipt: {}".format(
            report["support_status"], report["status"], output / "screen.json"
        )
    )
    return code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    internal = argv and argv[0] in ("worker", "supervise")
    mode = argv.pop(0) if internal else "host"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--reason")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if mode == "worker":
        return worker(args.export_dir, args.output)
    if mode == "supervise":
        return supervise(args.export_dir, args.output, args.timeout_seconds)
    return host(args.export_dir, args.output, args.execute, args.timeout_seconds, args.reason)


if __name__ == "__main__":
    sys.exit(main())
