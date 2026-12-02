"""Replace two 256×256 global means by an exact real-arithmetic mean of four-pixel means."""
import argparse
import json
from pathlib import Path

import numpy as np

from screen_deepblink_vendor import GRAPH, POOL_GRAPH, sha, verify


TARGETS = {
    "model/global_average_pooling2d/Mean",
    "model/global_average_pooling2d_4/Mean",
}


def rewrite(original, candidate):
    import onnx
    from onnx import helper, shape_inference

    if sha(original) != GRAPH:
        raise ValueError("Expected the original qualified deepBlink ONNX")
    graph = onnx.load(str(original))
    geometry = shape_inference.infer_shapes(graph)
    shapes = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
              for value in geometry.graph.value_info}
    nodes = []
    changed = []
    for node in graph.graph.node:
        if node.name in TARGETS:
            if node.op_type != "GlobalAveragePool" or shapes.get(node.input[0]) != [1, 32, 256, 256]:
                raise ValueError(f"Unrecognized reduction at {node.name}")
            # Disjoint windows cover all pixels with equal weights. The original graph
            # already places its other 128×128 global reductions on the NPU.
            local = node.name + "/mean_2x2"
            nodes.append(helper.make_node("AveragePool", [node.input[0]], [local],
                                          name=local, kernel_shape=[2, 2], strides=[2, 2]))
            node.input[0] = local
            changed.append(node.name)
        nodes.append(node)
    if set(changed) != TARGETS or len(changed) != 2:
        raise ValueError("Exactly two registered reductions must change")
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(candidate))
    return changed


def compare(native, export, output, placement=None):
    import onnxruntime as ort

    witnesses = verify(native, export)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "deepblink_fixed_pooling_v1", "source_sha256": GRAPH,
              "native_receipt_sha256": sha(native / "receipt.json"),
              "original_parity_sha256": sha(export / "receipt.json"),
              "witnesses": witnesses, "status": "started", "rows": []}
    try:
        if placement is None:
            candidate = output / "deepblink.onnx"
            report["changed_nodes"] = rewrite(export / "deepblink.onnx", candidate)
        else:
            placement_receipt = placement / "vendor.json"
            candidate = placement / "optimized.onnx"
            if sha(placement_receipt) != "b8181fd5b1788b24bf98c7ac644c714bfd341270db2d78b0be493769011ef9c8":
                raise ValueError("Unrecognized fixed-pooling placement receipt")
            vendor = json.loads(placement_receipt.read_bytes())
            if vendor["input_sha256"] != POOL_GRAPH or sha(candidate) != vendor["optimized_sha256"]:
                raise ValueError("Optimized graph differs from fixed-pooling placement")
            report.update(schema="deepblink_optimized_fixed_pooling_v1", placement_sha256=sha(placement_receipt),
                          preoptimization_sha256=POOL_GRAPH)
        report["candidate_sha256"] = sha(candidate)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(candidate), opts, providers=["CPUExecutionProvider"])
        report["onnxruntime_version"] = ort.__version__
        for name, digest in sorted(witnesses.items()):
            if sha(native / name) != digest:
                raise ValueError("Changed native witness")
            with np.load(native / name, allow_pickle=False) as saved:
                actual = session.run(None, {session.get_inputs()[0].name: saved["input"]})[0]
                reference = saved["native"]
            if (actual.shape != (1, 64, 64, 3) or actual.dtype != np.float32 or
                    reference.shape != (64, 64, 3) or reference.dtype != np.float32 or
                    not np.isfinite(actual).all() or not np.isfinite(reference).all()):
                raise ValueError("Unrecognized or nonfinite output")
            diff = np.abs(actual[0] - reference)
            selected = reference[..., 0] > 0.5
            changed = int(np.count_nonzero(selected != (actual[0, ..., 0] > 0.5)))
            outside = int(np.count_nonzero(diff > 1e-5 + 1e-4 * np.abs(reference)))
            shift = float((4 * diff[..., 1:][selected]).max()) if selected.any() else 0.0
            report["rows"].append({"witness": name, "scalars": int(diff.size),
                                   "max_abs": float(diff.max()), "outside": outside,
                                   "selected_cells": int(selected.sum()), "changed_cells": changed,
                                   "max_coordinate_shift_px": shift,
                                   "passed": outside == 0 and changed == 0 and shift <= .01})
        report["status"] = "passed" if all(r["passed"] for r in report["rows"]) else "failed"
    except Exception as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        (output / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "export", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--placement", type=Path, help="Score the registered vendor-optimized graph after placement")
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.native, args.export, args.output, args.placement)["status"] == "passed" else 2)
