"""Replay the exact original ONNX decoder on native and revised-graph raw tensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from radiation_edge_ai.comet_demo import file_hash, write_json
from radiation_edge_ai.comet_heads import POLICY_SHA
from radiation_edge_ai.comet_onnx import compare_outputs

ORIGINAL = "99cc0014b2a1eb15c2181a8ec6cc24bb44d1b6cd8fb6ce34d1bed6800f79c8bb"
BASE = "/model/model.23/Concat"
CUTS = [BASE + suffix + "_output_0" for suffix in ("_1", "_2", "_3", "")]
NAMES = ["p3_logits", "p4_logits", "p5_logits", "mask_coefficients"]


def decoder_subgraph(path, shapes):
    import onnx
    from onnx import TensorProto, helper

    if file_hash(path) != ORIGINAL:
        raise ValueError("Only the authenticated original COMPASS graph is supported")
    source = onnx.load(str(path))
    needed = {"detections"}
    selected = []
    for node in reversed(source.graph.node):
        outputs = set(node.output)
        if needed & outputs and not (outputs & set(CUTS)):
            selected.append(node)
            needed.difference_update(outputs)
            needed.update(name for name in node.input if name)
    initializers = [v for v in source.graph.initializer if v.name in needed]
    if needed - {x.name for x in initializers} != set(CUTS):
        raise ValueError("The original decoder has an unexpected graph boundary")
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
        for name, shape in zip(CUTS, shapes)
    ]
    output = next(x for x in source.graph.output if x.name == "detections")
    graph = helper.make_graph(
        list(reversed(selected)), "COMPASS_original_host_decoder", inputs, [output], initializers
    )
    result = helper.make_model(graph, opset_imports=source.opset_import)
    result.ir_version = source.ir_version
    onnx.checker.check_model(result)
    return result


def probe(original, raw_run, output):
    import onnx
    import onnxruntime as ort

    receipt_file = raw_run / "head_receipt.json"
    receipt = json.loads(receipt_file.read_text("utf-8"))
    if receipt["policy_sha256_lf"] != POLICY_SHA or receipt["original_onnx_sha256"] != ORIGINAL:
        raise ValueError("Unrecognized original graph or readout protocol")
    first = receipt["fields"][0]
    with np.load(raw_run / (first["field"] + ".native.npz"), allow_pickle=False) as z:
        decoder = decoder_subgraph(original, [z[k].shape for k in NAMES])
    output.mkdir(parents=True, exist_ok=False)
    path = output / "original_decoder.onnx"
    onnx.save(decoder, str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    decoder_session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    old_session = ort.InferenceSession(str(original), options, providers=["CPUExecutionProvider"])
    summaries = []
    for row in receipt["fields"]:
        stem = row["field"]
        native_file, ort_file = [
            raw_run / (stem + suffix) for suffix in (".native.npz", ".ort.npz")
        ]
        if (
            file_hash(native_file) != row["native_sha256"]
            or file_hash(ort_file) != row["ort_evidence_sha256"]
        ):
            raise ValueError("Archived raw tensors differ from the measured inputs")
        with (
            np.load(native_file, allow_pickle=False) as native,
            np.load(ort_file, allow_pickle=False) as revised,
        ):

            def decode(z):
                return decoder_session.run(["detections"], dict(zip(CUTS, [z[k] for k in NAMES])))[
                    0
                ]

            reference = native["decoded"]
            ort_on_native, ort_on_revised = decode(native), decode(revised)
            common_host = revised["decoded"]
            original_dense = old_session.run(["detections"], {"image": native["image"]})[0]
            nominal = {"rtol": 1e-4, "atol": 1e-4, "outputs": ["decoded_dense_head"]}
            contrasts = {}
            for name, a, b in [
                ("decoder_only_on_native_inputs", reference, ort_on_native),
                ("upstream_change_fixed_onnx_decoder", ort_on_native, ort_on_revised),
                ("split_graph_vs_original_end_to_end", original_dense, ort_on_revised),
            ]:
                contrasts[name] = compare_outputs([a], [b], nominal)[0]
            recorded = {
                tuple(x["index"])
                for k in ("original_graph", "common_host_decode")
                for x in row[k][0]["first_16_exceptions"]
            }
            width_error = np.abs(original_dense[0, 2] - reference[0, 2])
            recorded.add((0, 2, int(np.argmax(width_error))))
            points = []
            for index in sorted(recorded):
                n, a, b, y, h = (
                    float(x[index])
                    for x in (reference, ort_on_native, ort_on_revised, original_dense, common_host)
                )
                points.append(
                    {
                        "index": list(index),
                        "native": n,
                        "original_ort": y,
                        "full_error": y - n,
                        "decoder_only_on_native": a - n,
                        "upstream_with_fixed_decoder": b - a,
                        "unsplit_minus_split": y - b,
                        "common_host_minus_native": h - n,
                    }
                )
            summaries.append({"field": stem, "contrasts": contrasts, "coordinates": points})
    write_json(
        output / "decoder_probe_receipt.json",
        {
            "schema": "compass-original-decoder-factorial-v1",
            "numerical_qualification": "diagnostic_only",
            "input_receipt_sha256": file_hash(receipt_file),
            "original_onnx_sha256": ORIGINAL,
            "decoder_sha256": file_hash(path),
            "cuts": CUTS,
            "ort_version": ort.__version__,
            "fields": summaries,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "raw_run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.original, args.raw_run, args.output)


if __name__ == "__main__":
    main()
