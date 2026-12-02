"""Bounded offline KL720 IP evaluation of the exact three-witness deepBlink graph."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
GRAPH = "54b9996f17887564d485dec777b7b47af2b62a5332460f068c1208e26a13e0de"
PARITY = "bcc23fc3960f7c417cab17a3daefd7d19d8483fa99acd877140b5937d53d37b3"
POOL_GRAPH = "897879fb3902353fde772a168c405b9747e8070c6d73304a4deafd7e4a69217e"
POOL_PARITY = "b592d4484b02a0163ffbf90b1a932c6be17a1f455b5b5786ef9fcfcedf053a80"
NATIVE = "7242d2ddb8429645144c6a2cb4ea57a22a29681e568c15ca908f9694aa45a0ac"
WEIGHT = "5098573c46d8948b55dfb9fae96c300de7089326362fd56028928bdcb6aa2713"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(native, export):
    def receipt(directory, expected):
        path = directory / "receipt.json"
        if sha(path) != expected:
            raise ValueError(f"Unexpected receipt identity: {path}")
        return json.loads(path.read_bytes())

    reference, gate = receipt(native, NATIVE), receipt(export, PARITY)
    if reference["status"] != "native_measured" or reference["weights_sha256"] != WEIGHT:
        raise ValueError("The native release identity is unqualified")
    if gate["status"] != "passed" or gate["native_sha256"] != NATIVE:
        raise ValueError("Native-to-ONNX parity is required")
    if gate["onnx_sha256"] != GRAPH or sha(export / "deepblink.onnx") != GRAPH:
        raise ValueError("Unexpected graph SHA256")
    sections = [12, 25, 37]
    rows = gate["rows"]
    if [r["section"] for r in reference["sections"]] != sections or [
        r["section"] for r in rows
    ] != sections:
        raise ValueError("Three exact prespecified sections are required")
    if not all(
        r["passed"] is True
        and r["scalars"] == 12288
        and r["outside"] == r["cells_changed"] == 0
        and 0 <= r["point_max_px"] <= 0.01
        for r in rows
    ):
        raise ValueError("Individual numerical and point gates must pass")
    manifest = export / "native_inputs.json"
    if sha(manifest) != gate["witness_manifest_sha256"]:
        raise ValueError("Numerical witness manifest changed")
    files = {f"z{i:03d}.npz": sha(native / f"z{i:03d}.npz") for i in sections}
    if json.loads(manifest.read_bytes()) != files:
        raise ValueError("Native input or prediction archive changed")
    return files


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def qualified_graph(native, export, pooling):
    witnesses = verify(native, export)
    if pooling is None:
        return export, GRAPH, PARITY, witnesses
    if sha(pooling / "receipt.json") != POOL_PARITY or sha(pooling / "deepblink.onnx") != POOL_GRAPH:
        raise ValueError("The fixed-pooling graph or its registered numerical parity receipt differs")
    gate = json.loads((pooling / "receipt.json").read_bytes())
    if (gate["status"] != "passed" or gate["source_sha256"] != GRAPH or gate["candidate_sha256"] != POOL_GRAPH
            or gate["original_parity_sha256"] != PARITY or gate["native_receipt_sha256"] != NATIVE
            or gate["witnesses"] != witnesses):
        raise ValueError("The fixed-pooling candidate does not bind the three native witnesses")
    return pooling, POOL_GRAPH, POOL_PARITY, witnesses


def worker(expected_graph):
    from radiation_edge_ai.nasa_bps import kneron_candidate_screen as sdk

    root, graphfile = Path("/evidence"), Path("/source/deepblink.onnx")
    report = {"stage": "input", "support_status": "unknown", "input_sha256": expected_graph}
    try:
        if sha(graphfile) != expected_graph:
            raise ValueError("Mounted graph differs from parity-qualified input")
        report["stage"] = "vendor_checker"
        onnx, ktc, optimizer = sdk._load_runtime()
        report["versions"] = {"onnx": onnx.__version__, "ktc": getattr(ktc, "__version__", None)}
        graph = onnx.load(str(graphfile))
        onnx.checker.check_model(graph)
        dims = [sdk._shape(value) for value in graph.graph.input]
        outputs = [sdk._shape(value) for value in graph.graph.output]
        opsets = {x.domain: x.version for x in graph.opset_import}
        if dims != [[1, 256, 256, 1]] or outputs != [[1, 64, 64, 3]] or opsets.get("") != 11:
            raise ValueError(
                f"Expected fixed NHWC input and grid output at opset 11: {dims}, {outputs}, {opsets}"
            )
        report.update(input_shape=dims[0], output_shape=outputs[0], opsets=opsets)
        report["stage"] = "vendor_optimizer"
        optimize = optimizer.optimize if optimizer else ktc.onnx_optimizer.onnx2onnx_flow
        graph = optimize(graph)
        onnx.checker.check_model(graph)
        path = root / "optimized.onnx"
        onnx.save(graph, str(path))
        report["optimized_sha256"] = sha(path)
        context = sdk.graph_cpu_context(graph, onnx)
        roots = [
            root / "work",
            Path("/data1/kneron_flow"),
            Path("/data1/compiler"),
            Path("/workspace/.tmp"),
            Path("/tmp"),
        ]
        before, started = sdk.snapshot_artifacts(roots), time.time_ns()
        report["stage"] = "KL720 IP evaluation"
        logfile = root / "evaluation.log"
        error = None
        try:
            with sdk._vendor_log(logfile):
                print(
                    ktc.ModelConfig(32796, "0001", "720", onnx_model=graph).evaluate(), flush=True
                )
        except Exception as exc:  # noqa: BLE001 -- retain vendor extension failures for classification
            error = repr(exc)
        copied, _ = sdk.harvest_artifacts(roots, before, started, root)
        report.update(
            sdk.classify_evidence(
                logfile.read_text(errors="replace"), copied, context, error is None, error
            )
        )
        if error:
            report["error"] = error
        if any(f["name"] == "backtrace.log" for f in copied):
            report.update(support_status="unknown", reason="fresh compiler backtrace")
    except Exception as exc:  # noqa: BLE001 -- an unrecognized vendor failure produces an unknown receipt
        report["error"] = repr(exc)
    finally:
        write_json(root / "vendor.json", report)
    return sdk.EXIT_CODES[report["support_status"]]


def screen(native, export, output, pooling=None):
    graph_dir, graph_sha, parity, witnesses = qualified_graph(native, export, pooling)
    script = Path(__file__).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "work").mkdir()
    cmd = [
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
        f"{script.parents[1] / 'src'}:/code:ro",
        "-v",
        f"{script}:/screen.py:ro",
        "-v",
        f"{graph_dir.resolve()}:/source:ro",
        "-v",
        f"{output.resolve()}:/evidence",
        "-w",
        "/evidence/work",
        "--entrypoint",
        "/usr/bin/timeout",
        IMAGE,
        "-k",
        "10",
        "240",
        "/workspace/miniconda/bin/python",
        "-u",
        "-B",
        "/screen.py",
        "--worker",
    ]
    if pooling is not None:
        cmd.append("--fixed-pooling")
    result = {
        "image": IMAGE,
        "onnx_sha256": graph_sha,
        "native_sha256": NATIVE,
        "parity_sha256": parity,
        "witnesses": witnesses,
        "command": cmd,
        "physical_execution": False,
        "support_status": "unknown",
    }
    start = time.monotonic()
    try:
        with (output / "vendor.log").open("xb") as log:
            result["returncode"] = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        if (output / "vendor.json").is_file():
            record = json.loads((output / "vendor.json").read_bytes())
            if record["support_status"] != "supported" or result["returncode"] == 0:
                result["support_status"] = record["support_status"]
    except OSError as exc:
        result["error"] = repr(exc)
    finally:
        result["elapsed_seconds"] = time.monotonic() - start
        result["artifacts"] = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}
        write_json(output / "screen.json", result)
    return 0 if result["support_status"] == "supported" else 2


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        sys.exit(worker(GRAPH))
    if sys.argv[1:] == ["--worker", "--fixed-pooling"]:
        sys.exit(worker(POOL_GRAPH))
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "export", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixed-pooling", type=Path, help="Directory containing the registered fixed-pooling graph and parity receipt")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Authenticate input evidence without starting Docker",
    )
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps(qualified_graph(args.native, args.export, args.fixed_pooling)[3], indent=2))
    else:
        sys.exit(screen(args.native, args.export, args.output, args.fixed_pooling))
