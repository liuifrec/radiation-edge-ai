"""Isolate the failed full-resolution Perilipin2 branch sum on its archived activations."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from radiation_edge_ai.audit_utils import sha256_file

REPORT = "4d0af9766e35daafa9489828965abea6f68bdc4872ae93374db21ee51a248b46"
CUTS = ["skip_projection_0_output", "skip_projection_1_output", "skip_projection_sum"]
SHAPE = [1, 12, 512, 512]


def run(archive, output):
    path = archive / "receipt.json"
    if sha256_file(path) != REPORT:
        raise ValueError("Expected the registered single-branch and joined-prefix decisions")
    cases = json.loads(path.read_bytes())["cases"]
    if [case["cut"] for case in cases] != CUTS or [c["status"] for c in cases] != [
        "IP_ESTIMATE_RETURNED",
        "IP_ESTIMATE_RETURNED",
        "VENDOR_REJECTED",
    ]:
        raise ValueError("The original placement diagnosis changed")
    checks = []
    for case in cases:
        path = archive / case["cut"] / "intake.json"
        if (
            sha256_file(path) != case["intake_sha256"]
            or sha256_file(path.parent / "vendor.json") != case["vendor_sha256"]
        ):
            raise ValueError("Historical CPU controls or vendor decisions changed")
        info = json.loads(path.read_bytes())
        if sha256_file(path.parent / "decoder.onnx") != info["subgraph_sha256"]:
            raise ValueError("Historical compiled graph changed")
        checks.append(info)
    parent = onnx.load(str(archive / CUTS[-1] / "decoder.onnx"))
    (addition,) = [node for node in parent.graph.node if list(node.output) == [CUTS[-1]]]
    if list(addition.input) != CUTS[:2] or addition.op_type != "Add":
        raise ValueError("The frozen merge tensor is not the identified two-branch Add")
    desc = [helper.make_tensor_value_info(name, TensorProto.FLOAT, SHAPE) for name in CUTS]
    graph = helper.make_graph(
        [addition], "Perilipin2_original_sum_on_two_archived_inputs", desc[:2], desc[2:]
    )
    model = helper.make_model(graph, opset_imports=parent.opset_import)
    model.ir_version = parent.ir_version
    onnx.checker.check_model(model)
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "perilipin2_sum.onnx"
    onnx.save(model, str(dest))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
    sess = ort.InferenceSession(str(dest), opts, providers=["CPUExecutionProvider"])
    entries = []
    for i, seed in enumerate([720, 721]):
        arrays = []
        hashes = []
        for name, c in zip(CUTS, checks):
            path = archive / name / f"seed_{seed}.npy"
            row = c["cpu_comparison"][i]
            if (
                row["seed"] != seed
                or not row["equal_to_parent"]
                or sha256_file(path) != row["output_sha256"]
            ):
                raise ValueError("Archived seed/parent evidence changed")
            hashes.append(row["output_sha256"])
            arrays.append(np.load(path, allow_pickle=False))
        (predicted,) = sess.run([CUTS[-1]], dict(zip(CUTS[:2], arrays[:2])))
        if (
            list(predicted.shape) != SHAPE
            or predicted.dtype != np.float32
            or not np.isfinite(predicted).all()
            or predicted.tobytes() != arrays[-1].tobytes()
        ):
            raise ValueError("Isolated Add differs from the failed prefix's CPU output")
        entries.append(
            {"seed": seed, "source_sha256": hashes, "elements_bit_exact": int(predicted.size)}
        )
    evidence = {
        "schema": "perilipin2_add_only_v1",
        "status": "passed",
        "parent_receipt_sha256": REPORT,
        "onnx_sha256": sha256_file(dest),
        "operator": addition.name,
        "shape": SHAPE,
        "cpu": entries,
        "scope": "Synthetic diagnostic of the isolated Add with two authentic parent activations as external inputs.",
        "hypothesis": "If isolated addition passes placement, the two-branch producer or scheduling context is required to reproduce the historical DMA rejection. Failure at input loading or format conversion cannot isolate a DMA cause.",
    }
    (output / "receipt.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)
