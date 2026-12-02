"""Locate the preserved COMPASS P3 box discrepancy by substituting native stage outputs."""

import argparse
import gc
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from radiation_edge_ai.comet_demo import SETTINGS, file_hash, verify_source, write_json
from radiation_edge_ai.comet_heads import numerical_runtime

RECEIPT = "400944b41fc44de628faa1bb5e6b1c02dca9c0672de0e00a4e3b71e1859f5803"
ROOT = "/network/model.23/cv2.0/cv2.0."
FIELDS = (
    ("neck_p3", "/network/model.16/cv2/act/Mul_output_0"),
    ("box_block0", ROOT + "0/act/Mul_output_0"),
    ("box_block1", ROOT + "1/act/Mul_output_0"),
)
OUTPUT = ROOT + "2/Conv_output_0"
ANCHORS = (4571, 8364)


def native_stages(assets, row, reference):
    import torch
    from torchvision.transforms.functional import to_tensor

    source = assets / "COMPASS"
    weights = assets / "best_yolo11x_seg.pt"
    verify_source(source, weights)
    sys.path.insert(0, str(source.resolve()))
    from compass.datasets import resize_image
    from compass.models import image_size_for_model, load_model, predict_batch

    torch.set_num_threads(4)
    runner = load_model("yolo", str(weights), "cpu")
    seq = runner.model.model[23].cv2[0]
    stages = {}

    def capture_input(module, args):
        stages["neck_p3"] = args[0].detach().cpu().numpy().copy()

    def capture(key):
        def hook(module, args, result):
            stages[key] = result.detach().cpu().numpy().copy()

        return hook

    handles = [
        seq.register_forward_pre_hook(capture_input),
        seq[0].register_forward_hook(capture("box_block0")),
        seq[1].register_forward_hook(capture("box_block1")),
        seq[2].register_forward_hook(capture("box_logits")),
    ]
    try:
        with zipfile.ZipFile(assets / "deep_comet_annotation.zip") as archive:
            buf = archive.read(row["member"])
        import hashlib

        if hashlib.sha256(buf).hexdigest() != row["image_sha256"]:
            raise ValueError("The registered training image changed")
        with Image.open(io.BytesIO(buf)) as im:
            img = resize_image(to_tensor(im.convert("RGB")), image_size_for_model("yolo"))
        with torch.inference_mode():
            predict_batch("yolo", runner, [img], device="cpu", **SETTINGS)
    finally:
        for handle in handles:
            handle.remove()
    if not np.array_equal(stages.pop("box_logits"), reference):
        raise ValueError("The native instrumentation did not reproduce archived P3 box logits")
    return stages


def suffix(graph, start, shape):
    import onnx

    needed = {OUTPUT}
    nodes = []
    for node in reversed(graph.graph.node):
        if set(node.output) & needed and start not in node.output:
            needed.difference_update(node.output)
            needed.update(node.input)
            nodes.append(node)
    weights = [x for x in graph.graph.initializer if x.name in needed]
    if needed - {x.name for x in weights} != {start}:
        raise ValueError("Unexpected P3 box-head dependency")
    mk = onnx.helper.make_tensor_value_info
    sub = onnx.helper.make_graph(
        list(reversed(nodes)),
        "COMPASS P3 box suffix",
        [mk(start, onnx.TensorProto.FLOAT, list(shape))],
        [mk(OUTPUT, onnx.TensorProto.FLOAT, [1, 64, 88, 120])],
        weights,
    )
    result = onnx.helper.make_model(sub, opset_imports=graph.opset_import)
    result.ir_version = graph.ir_version
    onnx.checker.check_model(result)
    return result.SerializeToString()


def widths(tensor):
    """Stride-8 horizontal DFL span, using the released 16-bin box channels."""
    ans = {}
    for anchor in ANCHORS:
        y, x = divmod(anchor, 120)
        head = tensor[0, :, y, x].reshape(4, 16).astype(np.float64)
        prob = np.exp(head - head.max(axis=1, keepdims=True))
        means = (prob @ np.arange(16)) / prob.sum(axis=1)
        ans[str(anchor)] = float(8 * (means[0] + means[2]))
    return ans


def compare(assets, raw_dir, out):
    import onnx
    import onnxruntime as ort

    versions = numerical_runtime()
    receipt = raw_dir / "head_receipt.json"
    if file_hash(receipt) != RECEIPT:
        raise ValueError("Expected the sealed failed v2 raw-head decision")
    prior = json.loads(receipt.read_bytes())
    row = next(r for r in prior["fields"] if r["field"] == "seq1039")
    files = [raw_dir / ("seq1039." + s + ".npz") for s in ("native", "ort")]
    for p, key in zip(files, ("native_sha256", "ort_evidence_sha256")):
        if file_hash(p) != row[key]:
            raise ValueError("Archived witness changed")
    if prior["passed"] or "/TRAIN_DATA/" not in row["member"]:
        raise ValueError("Expected the prior training-only failed gate")
    graph_path = raw_dir / "compass_raw_heads.onnx"
    if file_hash(graph_path) != prior["raw_onnx_sha256"]:
        raise ValueError("Unknown raw graph")
    out.mkdir(parents=True, exist_ok=False)
    config = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(out.resolve() / "ultralytics-config")))
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    report = {
        "scope": "One registered training witness with two historical P3 width exceptions",
        "field": "seq1039",
        "anchor_indices": list(ANCHORS),
        "source_receipt_sha256": RECEIPT,
        "raw_onnx_sha256": prior["raw_onnx_sha256"],
        "runtime": versions,
        "status": "started",
        "hardware_placement": False,
        "ptq_attempted": False,
    }
    try:
        with (
            np.load(files[0], allow_pickle=False) as z,
            np.load(files[1], allow_pickle=False) as zz,
        ):
            ref, actual = z["p3_logits"][:, :64].copy(), zz["p3_logits"][:, :64].copy()
        stages = native_stages(assets, row, ref)
        gc.collect()
        graph = onnx.load(str(graph_path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        data = {"original_ort": widths(actual), "original_native": widths(ref)}
        outside = {}
        for key, name in FIELDS:
            session = ort.InferenceSession(
                suffix(graph, name, stages[key].shape), options, providers=["CPUExecutionProvider"]
            )
            (logits,) = session.run([OUTPUT], {name: stages[key]})
            delta = np.abs(logits.astype(np.float64) - ref)
            outside[key] = int(
                np.count_nonzero(delta > 1.0e-4 + 1.0e-4 * np.abs(ref.astype(np.float64)))
            )
            data["ort_on_native_" + key] = widths(logits)
            del session
        names = ["original_ort", *["ort_on_native_" + n for n, _ in FIELDS], "original_native"]
        differences = {
            f"{left}_minus_{right}": {
                str(i): data[left][str(i)] - data[right][str(i)] for i in ANCHORS
            }
            for left, right in zip(names, names[1:])
        }
        report.update(
            status="complete",
            captured_native_final_box_logits_bit_exact=True,
            compared_box_scalars=ref.size,
            original_raw_box_exceptions=int(
                np.count_nonzero(
                    np.abs(actual.astype(np.float64) - ref)
                    > 1.0e-4 + 1.0e-4 * np.abs(ref.astype(np.float64))
                )
            ),
            residual_raw_box_exceptions_after_native_substitution=outside,
            reconstructed_float64_widths_pixels=data,
            successive_width_differences_pixels=differences,
            interpretation="The first contrast includes differences already present at the neck P3 input and any ORT arithmetic/fusion change introduced by extracting the suffix. Subsequent contrasts hold upstream native activations fixed. Widths use one common float64 DFL calculation.",
        )
    except Exception as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        write_json(out / "receipt.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("assets", "raw_dir", "out"):
        p.add_argument(item, type=Path)
    args = p.parse_args()
    compare(args.assets, args.raw_dir, args.out)
