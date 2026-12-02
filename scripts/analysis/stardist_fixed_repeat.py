"""Prove and test the single frozen replacement of StarDist nearest replication blocks."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from check_stardist_kl720 import (
    HEADS,
    POLICY,
    head_metrics,
    instances,
    load,
    runtime,
)
from screen_stardist_kl720 import NATIVE, ORIGINAL, ORIGINAL_PARITY, PANEL, WEIGHTS

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.mndino_demo import score, write_json
from radiation_edge_ai.mnfinder_screen import STAR_FILES, dense_ids, read_panel, require_sha

BLOCKS = ((25, 128, 20), (38, 64, 40), (51, 32, 80))
OPS = ("Unsqueeze", "Tile", "Transpose", "Reshape", "Unsqueeze", "Tile", "Reshape", "Transpose")
VARIANT = "stardist-versatile-fluo-320-fixed-repeat-v1"


def fixed_block(graph, start, channels, side):
    from onnx import helper, numpy_helper

    chain = list(graph.node[start : start + len(OPS)])
    if tuple(n.op_type for n in chain) != OPS:
        raise ValueError("Unexpected repeat structure")
    consumers = Counter(inp for node in graph.node for inp in node.input)
    for previous, following in zip(chain[:-1], chain[1:]):
        if (
            len(previous.output) != 1
            or following.input[0] != previous.output[0]
            or consumers[previous.output[0]] != 1
        ):
            raise ValueError("Repeat intermediate has another consumer")
    constants = {t.name: t for t in graph.initializer}
    if [list(n.attribute[0].ints) for n in (chain[0], chain[2], chain[4], chain[7])] != [
        [3],
        [0, 2, 3, 4, 1],
        [3],
        [0, 3, 1, 2],
    ]:
        raise ValueError("Unexpected repeat axes")
    wanted = (
        [1, 1, 1, 2, 1],
        [1, 2 * side, side, channels],
        [1, 1, 1, 2, 1],
        [1, 2 * side, 2 * side, channels],
    )
    for node, expected in zip((chain[1], chain[3], chain[5], chain[6]), wanted):
        if numpy_helper.to_array(constants[node.input[1]]).tolist() != expected:
            raise ValueError("Unexpected fixed repetition extent")
    name = f"fixed_repeat_c{channels}"
    kernel = numpy_helper.from_array(np.ones((channels, 1, 2, 2), np.float32), name + "_ones")
    source, dest = chain[0].input[0], chain[-1].output[0]
    node = helper.make_node(
        "ConvTranspose",
        [source, kernel.name],
        [dest],
        name=name,
        group=channels,
        kernel_shape=[2, 2],
        strides=[2, 2],
        pads=[0, 0, 0, 0],
    )
    return chain, node, kernel


def block_result(nodes, initializers, x, out_shape, original):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    first, last = nodes[0].input[0], nodes[-1].output[0]
    graph = helper.make_graph(
        nodes,
        "repeat_proof",
        [helper.make_tensor_value_info(first, TensorProto.FLOAT, list(x.shape))],
        [helper.make_tensor_value_info(last, TensorProto.FLOAT, list(out_shape))],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=list(original.opset_import))
    model.ir_version = original.ir_version
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run([last], {first: x})[0]


def rewrite(source, output):
    import onnx

    require_sha(source, ORIGINAL)
    graph = onnx.load(str(source))
    weights = {t.name: t for t in graph.graph.initializer}
    plan, remove, intermediates, proofs = {}, set(), set(), []
    for start, channels, side in BLOCKS:
        chain, node, kernel = fixed_block(graph.graph, start, channels, side)
        constants = sorted({i for n in chain for i in n.input if i in weights})
        n = channels * side * side
        x = (
            (np.arange(n, dtype=np.float32) - n // 2)
            .astype(np.float32)
            .reshape(1, channels, side, side)
        )
        expected = x.repeat(2, axis=2).repeat(2, axis=3)
        native = block_result(chain, [weights[k] for k in constants], x, expected.shape, graph)
        replacement = block_result([node], [kernel], x, expected.shape, graph)
        if not all(
            np.array_equal(v.view(np.uint32), expected.view(np.uint32))
            for v in (native, replacement)
        ):
            raise ValueError("Nonidentical bits in the fixed replication proof")
        proofs.append(
            {
                "source": node.input[0],
                "output": node.output[0],
                "channels": channels,
                "side": side,
                "tested_elements": expected.size,
                "max_abs": 0.0,
            }
        )
        plan[start] = node
        remove.update(range(start, start + len(chain)))
        intermediates.update(n.output[0] for n in chain[:-1])
        graph.graph.initializer.append(kernel)
    keep = [plan.get(i, n) for i, n in enumerate(graph.graph.node) if i in plan or i not in remove]
    del graph.graph.node[:]
    graph.graph.node.extend(keep)
    used = {i for node in keep for i in node.input}
    keep_weights = [w for w in graph.graph.initializer if w.name in used]
    if any(w.data_type == onnx.TensorProto.FLOAT and w.name not in used for w in weights.values()):
        raise ValueError("Rewrite would remove trained weights")
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(keep_weights)
    info = [v for v in graph.graph.value_info if v.name not in intermediates]
    del graph.graph.value_info[:]
    graph.graph.value_info.extend(info)
    onnx.checker.check_model(graph)
    out = output / "stardist.onnx"
    onnx.save(graph, str(out))
    write_json(
        output / "rewrite.json",
        {
            "variant": VARIANT,
            "parent": ORIGINAL,
            "graph_sha256": sha256_file(out),
            "passed": True,
            "blocks": proofs,
        },
    )
    return out


def reconstruct(heads, thresholds):
    from stardist.geometry import polygons_to_label
    from stardist.nms import _ind_prob_thresh, non_maximum_suppression_sparse

    prob, raw = heads
    p = prob[0, 0]
    dist = np.maximum(0.001, raw[0].transpose(1, 2, 0))
    mask = _ind_prob_thresh(p, thresholds["prob"], b=2)
    points = 2 * np.column_stack(np.where(mask))
    kept, conf, rays, _ = non_maximum_suppression_sparse(
        dist[mask], p[mask], points, nms_thresh=thresholds["nms"]
    )
    return dense_ids(polygons_to_label(rays, kept, prob=conf, shape=(320, 320), scale_dist=(1, 1)))


def evaluate(root, parent, output, optimized=None, digest=None):
    output.mkdir(parents=True, exist_ok=False)
    require_sha(parent / "stardist.onnx", ORIGINAL)
    require_sha(parent / "parity.json", ORIGINAL_PARITY)
    previous = load(parent / "parity.json")
    policy_digest = hashlib.sha256(POLICY.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if policy_digest != previous["policy_sha256"]:
        raise ValueError("The FP32 acceptance policy differs from the frozen parent run")
    panel_file, native_file = root / "panel-01/panel.json", root / "stardist-native-02/native.json"
    require_sha(native_file, NATIVE)
    require_sha(panel_file, PANEL)
    registered = read_panel(panel_file)
    native = load(native_file)
    thresh = root / "stardist-fluo/thresholds.json"
    require_sha(thresh, STAR_FILES["thresholds.json"])
    thresholds = load(thresh)
    if optimized:
        require_sha(optimized, digest)
        graph = optimized
    else:
        graph = rewrite(parent / "stardist.onnx", output)
    session, names = runtime(graph)
    gates = load(POLICY)["fp32"]
    result = {
        "phase": "optimized_fp32" if optimized else "onnx_fp32",
        "variant": VARIANT,
        "policy_sha256": policy_digest,
        "weight_sha256": WEIGHTS,
        "graph_sha256": sha256_file(graph),
        "native_sha256": NATIVE,
        "panel_sha256": PANEL,
        "ancestor_graph_sha256": ORIGINAL,
        "ancestor_parity_sha256": ORIGINAL_PARITY,
        "fields": [],
        "passed": False,
    }
    try:
        for row, prior in zip(registered["fields"], previous["fields"]):
            if (
                row["field"] != prior["field"]
                or row["file"] != prior["witness"]
                or row["image_sha256"] != prior["source_sha256"]
            ):
                raise ValueError("Field order or source identity changed")
            case = row["file"]
            witness, archived, panel = (
                parent / case,
                native_file.parent / case,
                panel_file.parent / case,
            )
            require_sha(witness, prior["witness_sha256"])
            require_sha(archived, native["artifacts"][case])
            require_sha(panel, row["sha256"])
            with (
                np.load(witness, allow_pickle=False) as saved,
                np.load(archived, allow_pickle=False) as old,
            ):
                actual = session.run(names, {session.get_inputs()[0].name: saved["input"]})
                heads = {h: head_metrics(a, saved[h], h, gates) for a, h in zip(actual, HEADS)}
                vs_parent = {
                    h: head_metrics(a, saved["graph_" + h], h, gates) for a, h in zip(actual, HEADS)
                }
                parent_bits = {
                    h: int(
                        np.count_nonzero(a.view(np.uint32) != saved["graph_" + h].view(np.uint32))
                    )
                    for a, h in zip(actual, HEADS)
                }
                labels = reconstruct(actual, thresholds)
                original = instances(
                    reconstruct([saved[h] for h in HEADS], thresholds), old["nuclei"], gates
                )
                converted = instances(labels, old["nuclei"], gates)
                vs_parent_instances = instances(labels, saved["nuclei"], gates)
            with np.load(panel, allow_pickle=False) as annotated:
                truth = score(labels, annotated["nuclei"])
            np.savez_compressed(
                output / case, probability=actual[0], distance=actual[1], nuclei=labels
            )
            result["fields"].append(
                {
                    "field": row["field"],
                    "source_sha256": row["image_sha256"],
                    "metadata": row["meta"],
                    "witness": case,
                    "witness_sha256": sha256_file(output / case),
                    "heads": heads,
                    "vs_ancestor_heads": vs_parent,
                    "different_ancestor_float_words": parent_bits,
                    "original_vs_archive": original,
                    "converted_vs_archive": converted,
                    "vs_ancestor_instances": vs_parent_instances,
                    "converted_vs_annotations": truth,
                    "passed": all(
                        s["allclose"] for group in (heads, vs_parent) for s in group.values()
                    )
                    and all(s["passed"] for s in (original, converted, vs_parent_instances)),
                }
            )
            print(row["field"], result["fields"][-1]["passed"], flush=True)
        result["passed"] = len(result["fields"]) == 16 and all(
            r["passed"] for r in result["fields"]
        )
    finally:
        write_json(output / "parity.json", result)
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--optimized", type=Path)
    parser.add_argument("--optimized-sha256")
    args = parser.parse_args()
    if bool(args.optimized) != bool(args.optimized_sha256):
        parser.error("Supply optimized graph and hash together")
    raise SystemExit(
        0
        if evaluate(args.root, args.parent, args.output, args.optimized, args.optimized_sha256)
        else 1
    )
