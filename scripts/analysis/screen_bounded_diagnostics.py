"""Run one bounded, read-only KL720 evaluation of an intake-qualified diagnostic graph."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
CASES = {
    "deepfoci": ("deepfoci_rank5.onnx", "deepfoci_rank_five_screen_v1", 32843),
    "perilipin2": ("perilipin2_sum.onnx", "perilipin2_add_only_v1", 32785),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check(case, source):
    filename, schema, model_id = CASES[case]
    report = json.loads((source / "receipt.json").read_bytes())
    graph = source / filename
    if (
        report.get("schema") != schema
        or report.get("status") != "passed"
        or sha(graph) != report.get("onnx_sha256")
    ):
        raise ValueError("The named graph must have a matching successful intake")
    if case == "deepfoci" and (
        report.get("checkpoint_sha256")
        != "3f4f8e82ab5fbe30f2946f78efcb70a05b2e3fc36875a0a74c29b3bc2ff80e33"
        or report.get("outside_tolerance") != 0
        or report.get("scalar_count") != 3 * 96 * 96 * 48
    ):
        raise ValueError("The released volumetric boundary has not passed its center witness")
    if case == "perilipin2" and (
        report.get("parent_receipt_sha256")
        != "4d0af9766e35daafa9489828965abea6f68bdc4872ae93374db21ee51a248b46"
        or [(r["seed"], r["elements_bit_exact"]) for r in report["cpu"]]
        != [(720, 12 * 512 * 512), (721, 12 * 512 * 512)]
    ):
        raise ValueError("The Add control requires both original activation-pair witnesses")
    return graph, model_id


def worker(case, source, out):
    from radiation_edge_ai.nasa_bps import kneron_candidate_screen as sdk

    graph, model_id = check(case, source)
    result = {"status": "started", "support_status": "unknown", "graph_sha256": sha(graph)}
    code = 3
    try:
        result["stage"] = "load runtime and validate ONNX schema"
        onnx, ktc, _ = sdk._load_runtime()
        model = onnx.load(str(graph))
        onnx.checker.check_model(model)
        result["versions"] = {"onnx": onnx.__version__, "ktc": getattr(ktc, "__version__", None)}
        result["graph"] = sdk.graph_summary(model)
        context = sdk.graph_cpu_context(model, onnx)
        roots = [
            str(out / "work"),
            "/data1/kneron_flow",
            "/data1/compiler",
            "/workspace/.tmp",
            "/tmp",
        ]
        before = sdk.snapshot_artifacts(roots)
        start = time.time_ns()
        result["stage"] = "KL720 IP evaluate"
        failure = None
        try:
            with sdk._vendor_log(out / "evaluation.log"):
                print(
                    ktc.ModelConfig(model_id, "0001", "720", onnx_model=model).evaluate(),
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 -- the compiled SDK raises vendor-specific types.
            failure = repr(exc)
        artifacts, rejected = sdk.harvest_artifacts(roots, before, start, out / "artifacts")
        result.update(
            sdk.classify_evidence(
                (out / "evaluation.log").read_text(errors="replace"),
                artifacts,
                context,
                failure is None,
                failure,
            )
        )
        result.update(status="evaluated", rejected_artifacts=rejected, artifacts=artifacts)
        if failure:
            result["error"] = failure
        if any(f["name"] == "backtrace.log" for f in artifacts):
            result.update(
                support_status="unknown", reason="The compiler produced a fresh backtrace"
            )
        code = sdk.EXIT_CODES[result["support_status"]]
    except Exception as exc:  # noqa: BLE001 -- retain failed vendor setup and its stage.
        result.update(status="error", error=repr(exc))
    finally:
        save(out / "vendor.json", result)
    return code


def host(case, source, out):
    graph, _ = check(case, source)
    source, out = source.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "work").mkdir()
    script = Path(__file__).resolve()
    package = script.parents[2] / "src" / "radiation_edge_ai"
    command = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "3g",
        "--memory-swap",
        "3g",
        "-e",
        "PYTHONPATH=/code",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        str(package) + ":/code/radiation_edge_ai:ro",
        "-v",
        str(script) + ":/probe.py:ro",
        "-v",
        str(source) + ":/source:ro",
        "-v",
        str(out) + ":/evidence",
        "-w",
        "/evidence/work",
        "--entrypoint",
        "/usr/bin/timeout",
        IMAGE,
        "-k",
        "10",
        "180",
        "/workspace/miniconda/bin/python",
        "-u",
        "-B",
        "/probe.py",
        case,
        "/source",
        "/evidence",
        "--worker",
    ]
    result = {
        "case": case,
        "image": IMAGE,
        "input_sha256": sha(graph),
        "intake_sha256": sha(source / "receipt.json"),
        "worker_sha256": sha(script),
        "command": command,
        "timeout_seconds": 180,
        "support_status": "unknown",
        "physical_execution": False,
        "ptq_attempted": False,
    }
    started = time.monotonic()
    try:
        with (out / "container.log").open("xb") as f:
            code = subprocess.run(
                command, stdout=f, stderr=subprocess.STDOUT, check=False
            ).returncode
        result["exit_code"] = code
        if (out / "vendor.json").is_file():
            status = json.loads((out / "vendor.json").read_bytes())["support_status"]
            if (status == "supported" and code == 0) or (status == "unsupported" and code == 2):
                result["support_status"] = status
        return 3 if code == 0 and result["support_status"] == "unknown" else code
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        result["files"] = {
            p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()
        }
        save(out / "screen.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(CASES))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", action="store_true")
    a = parser.parse_args()
    sys.exit((worker if a.worker else host)(a.case, a.source, a.output))
