"""Bounded, offline KL720 IP screen for the mnDINO fixed-position ONNX export."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
GRAPH = "1a654828c886552d1ae3e0869b92ec491c7112589a715398721ad65f1898e27b"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def worker(graph_name="mndino.onnx", model_id=32793):
    from radiation_edge_ai.nasa_bps import kneron_candidate_screen as sdk

    root = Path("/evidence")
    report = {"stage": "load vendor modules", "status": "unknown"}
    try:
        onnx, ktc, optimizer = sdk._load_runtime()
        report["versions"] = {"onnx": onnx.__version__, "ktc": getattr(ktc, "__version__", None)}
        report["stage"] = "vendor ONNX checker"
        graph = onnx.load(str(Path("/source") / graph_name))
        onnx.checker.check_model(graph)
        report["stage"] = "vendor ONNX optimizer"
        optimize = optimizer.optimize if optimizer else ktc.onnx_optimizer.onnx2onnx_flow
        graph = optimize(graph)
        onnx.checker.check_model(graph)
        report["stage"] = "KL720 IP evaluation"
        context = sdk.graph_cpu_context(graph, onnx)
        roots = [
            root / "work",
            Path("/data1/kneron_flow"),
            Path("/data1/compiler"),
            Path("/workspace/.tmp"),
            Path("/tmp"),
        ]
        before = sdk.snapshot_artifacts(roots)
        started = time.time_ns()
        with sdk._vendor_log(root / "evaluation.log"):
            result = ktc.ModelConfig(model_id, "0001", "720", onnx_model=graph).evaluate()
            print(result)
        copied, _ = sdk.harvest_artifacts(roots, before, started, root)
        status = sdk.classify_evidence(
            (root / "evaluation.log").read_text(errors="replace"), copied, context
        )
        report.update(status)
        report["status"] = status["support_status"]
    finally:
        if sys.exc_info()[1] is not None:
            report["error"] = repr(sys.exc_info()[1])
        (root / "vendor.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def schema_worker():
    import numpy as np
    import onnx
    from onnx import checker, helper, numpy_helper

    graph = onnx.load("/source/mndino.onnx")
    context = checker.C.CheckerContext()
    context.ir_version = graph.ir_version
    context.opset_imports = {domain.domain: domain.version for domain in graph.opset_import}
    failures = []
    roi_probe = {}
    for node in graph.graph.node:
        try:
            checker.check_node(node, ctx=context)
        except checker.ValidationError as exc:
            failures.append({"name": node.name, "operator": node.op_type, "error": str(exc)})
            if node.op_type == "Resize" and node.input[1:3] == ["", ""]:
                copy = onnx.NodeProto()
                copy.CopyFrom(node)
                copy.input[1:3] = ["empty_roi", "empty_scales"]
                checker.check_node(copy, ctx=context)
                vectors = [
                    numpy_helper.from_array(np.empty(0, dtype="float32"), name)
                    for name in copy.input[1:3]
                ]
                probe = helper.make_graph(
                    [copy],
                    "resize_header",
                    [
                        helper.make_tensor_value_info(
                            copy.input[0], onnx.TensorProto.FLOAT, [1, 3, 256, 256]
                        )
                    ],
                    [
                        helper.make_tensor_value_info(
                            copy.output[0], onnx.TensorProto.FLOAT, [1, 3, 448, 448]
                        )
                    ],
                    initializer=vectors
                    + [
                        numpy_helper.from_array(
                            np.array([1, 3, 448, 448], dtype="int64"), copy.input[3]
                        )
                    ],
                )
                checker.check_model(
                    helper.make_model(probe, opset_imports=list(graph.opset_import))
                )
                roi_probe[node.name] = (
                    "named zero-length float32 ROI and scales pass pinned checker"
                )
    report = {
        "onnx": onnx.__version__,
        "nodes": len(graph.graph.node),
        "errored_nodes": len(failures),
        "counts": dict(Counter(entry["operator"] for entry in failures)),
        "empty_resize_probe": roi_probe,
        "failures": failures,
    }
    Path("/evidence/schema.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def resize_parity(source, output):
    """Exercise both actual Resize attribute sets and geometries in the modern runtime."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    if sha(source / "mndino.onnx") != GRAPH:
        raise ValueError("Unexpected fixed-position graph")
    graph = onnx.load(str(source / "mndino.onnx"))
    shapes = {
        "/Resize": ([1, 3, 256, 256], [1, 3, 448, 448]),
        "/Resize_1": ([1, 96, 128, 128], [1, 96, 128, 128]),
    }
    output.mkdir(parents=True, exist_ok=False)
    measures = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    for node in graph.graph.node:
        if node.op_type != "Resize":
            continue
        before, after = shapes[node.name]
        image = np.arange(np.prod(before), dtype=np.float32).reshape(before)
        results = []
        for named in (False, True):
            copy = onnx.NodeProto()
            copy.CopyFrom(node)
            sizes = numpy_helper.from_array(np.array(after, dtype="int64"), copy.input[3])
            parameters = [sizes]
            if named:
                copy.input[1:3] = ["empty_roi", "empty_scales"]
                parameters.extend(
                    numpy_helper.from_array(np.empty(0, dtype="float32"), name)
                    for name in copy.input[1:3]
                )
            probe = helper.make_graph(
                [copy],
                "nearest_resize",
                [helper.make_tensor_value_info(copy.input[0], onnx.TensorProto.FLOAT, before)],
                [helper.make_tensor_value_info(copy.output[0], onnx.TensorProto.FLOAT, after)],
                initializer=parameters,
            )
            model = helper.make_model(
                probe, opset_imports=list(graph.opset_import), ir_version=graph.ir_version
            )
            session = ort.InferenceSession(
                model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
            results.append(session.run(None, {copy.input[0]: image})[0])
        measures[node.name] = {
            "values": int(results[0].size),
            "unequal": int(np.count_nonzero(results[0] != results[1])),
        }
    if set(measures) != set(shapes):
        raise ValueError("Unexpected Resize identities")
    receipt = {"onnx_sha256": GRAPH, "onnxruntime": ort.__version__, "measurements": measures}
    (output / "resize.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return int(any(row["unequal"] for row in measures.values()))


def screen(source, output, schema_only=False):
    source, output = source.resolve(), output.resolve()
    parity = json.loads((source / "export.json").read_text(encoding="utf-8"))
    if not (
        parity.get("status") == "passed"
        and parity.get("onnx_sha256") == GRAPH
        and sha(source / "mndino.onnx") == GRAPH
        and len(parity.get("witnesses", [])) == 3
        and all(row["allclose"] and row["sign_changes"] == 0 for row in parity["witnesses"])
    ):
        raise ValueError("Exact parity-qualified mnDINO graph required")
    return run_screen(
        source, output, "schema-worker" if schema_only else "worker", GRAPH, "export.json"
    )


def screen_mnfinder(source, output):
    source, output = source.resolve(), output.resolve()
    graph = "620f3992612aa4cb3d90ad95ce146e62a8107d9ad682d68698b52b5f54b939ec"
    receipt = source / "parity.json"
    parity = json.loads(receipt.read_text(encoding="utf-8"))
    if (
        sha(receipt) != "7a08a4a9212324693274f7cb65b2ad8cf7fd633d68741e2b85b0c7da813055cf"
        or parity.get("passed") is not True
        or sha(source / "mnfinder.onnx") != graph
        or parity.get("onnx_sha256") != graph
        or len(parity.get("witnesses", [])) != 16
        or not all(
            w["finite"] and w["allclose"] and w["argmax_changes"] == 0 for w in parity["witnesses"]
        )
    ):
        raise ValueError("Exact parity-qualified MNFinder graph required")
    return run_screen(source, output, "mnfinder-worker", graph, receipt.name)


def run_screen(source, output, mode, digest, parity_filename, *, script=None, stage=None):
    output.mkdir(parents=True, exist_ok=False)
    (output / "work").mkdir()
    script = Path(script or __file__).resolve()
    repo = script.parents[2]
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
        "--env",
        "PYTHONPATH=/code",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{repo / 'src'}:/code:ro",
        "-v",
        f"{script}:/screen.py:ro",
        "-v",
        f"{source}:/source:ro",
        "-v",
        f"{output}:/evidence",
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
        mode,
    ]
    start = time.monotonic()
    with (output / "vendor.log").open("xb") as log:
        process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    artifacts = {path.name: sha(path) for path in output.iterdir() if path.is_file()}
    receipt = {
        "image": IMAGE,
        "command": cmd,
        "onnx_sha256": digest,
        "export_receipt_sha256": sha(source / parity_filename),
        "artifacts": artifacts,
        "stage": stage or ("pinned ONNX schema inventory" if mode == "schema-worker" else "KL720 IP screen"),
        "returncode": process.returncode,
        "elapsed_seconds": time.monotonic() - start,
        "physical_execution": False,
    }
    (output / "screen.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return process.returncode


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    elif sys.argv[1:] == ["mnfinder-worker"]:
        worker("mnfinder.onnx", 32795)
    elif sys.argv[1:] == ["schema-worker"]:
        schema_worker()
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("export_dir", type=Path)
        cli.add_argument("output", type=Path)
        modes = cli.add_mutually_exclusive_group()
        modes.add_argument("--schema-only", action="store_true")
        modes.add_argument("--resize-parity", action="store_true")
        modes.add_argument("--mnfinder", action="store_true")
        args = cli.parse_args()
        if args.resize_parity:
            sys.exit(resize_parity(args.export_dir, args.output))
        if args.mnfinder:
            sys.exit(screen_mnfinder(args.export_dir, args.output))
        sys.exit(screen(args.export_dir, args.output, args.schema_only))
