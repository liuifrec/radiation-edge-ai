"""Export the unchanged COMPASS neural forward and audit the frozen public-input parity gate."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from radiation_edge_ai.comet_demo import (
    SOURCE,
    WEIGHT_SHA,
    file_hash,
    panel,
    verify_source,
    write_json,
)


def compare_outputs(reference, candidate, gate):
    rows = []
    if len(reference) != len(candidate) or len(reference) != len(gate["outputs"]):
        raise ValueError("Unexpected number of neural outputs")
    for name, ref, out in zip(gate["outputs"], reference, candidate):
        if ref.shape != out.shape or ref.dtype != np.float32 or out.dtype != np.float32:
            raise ValueError("Unexpected neural output shape or precision")
        if not np.isfinite(ref).all() or not np.isfinite(out).all():
            raise ValueError("Non-finite neural output")
        error = np.abs(out.astype(np.float64) - ref)
        limit = gate["atol"] + gate["rtol"] * np.abs(ref.astype(np.float64))
        outside = np.flatnonzero(error > limit)
        witnesses = []
        for flat_index in outside[:16]:
            index = tuple(int(i) for i in np.unravel_index(flat_index, ref.shape))
            witnesses.append(
                {
                    "index": list(index),
                    "pytorch": float(ref[index]),
                    "onnx": float(out[index]),
                    "abs_error": float(error[index]),
                    "allowed_abs_error": float(limit[index]),
                }
            )
        rows.append(
            {
                "name": name,
                "shape": list(ref.shape),
                "elements": ref.size,
                "outside": len(outside),
                "first_16_exceptions": witnesses,
                "max_abs": float(error.max()),
                "mae": float(error.mean()),
            }
        )
    return rows


def export(assets, manifest_path, source, native, output, replay=None):
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    weights = assets / "best_yolo11x_seg.pt"
    verify_source(source, weights)
    manifest, _ = panel(assets / "deep_comet_annotation.zip")
    receipt = json.loads((native / "native_receipt.json").read_text("utf-8"))
    if (
        json.loads(manifest_path.read_text("utf-8")) != manifest
        or receipt["manifest_sha256"] != file_hash(manifest_path)
        or receipt["weight_sha256"] != WEIGHT_SHA
        or receipt["source_commit"] != SOURCE
    ):
        raise ValueError("Native receipt, frozen panel or pretrained weight identity mismatch")
    names = [Path(row["image"]).stem for row in manifest["members"]]
    inputs = []
    for name in names:
        path = native / (name + ".network_input.npy")
        if file_hash(path) != receipt["output_sha256"][path.name]:
            raise ValueError(f"Native tensor identity mismatch for {name}")
        inputs.append(np.load(path, allow_pickle=False))
    if any(x.shape != inputs[0].shape or x.dtype != np.float32 for x in inputs):
        raise ValueError("The frozen native inputs do not share an FP32 shape")

    class NeuralOutputs(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            detection, auxiliary = self.model(x)
            return detection, auxiliary[2]

    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=False)
    path = (replay or output) / "compass_yolo11x_seg.onnx"
    model = NeuralOutputs(YOLO(str(weights)).model.float().eval().fuse()).eval()
    first = torch.from_numpy(inputs[0])
    with torch.inference_mode():
        model(first)  # Create the same fixed-grid anchors as the native predictor.
        if replay is None:
            torch.onnx.export(
                model,
                first,
                str(path),
                opset_version=11,
                input_names=["image"],
                output_names=["detections", "prototypes"],
                dynamic_axes=None,
            )
        else:
            previous = json.loads((replay / "onnx_receipt.json").read_text("utf-8"))
            if (
                previous["onnx_sha256"] != file_hash(path)
                or previous["native_receipt_sha256"] != file_hash(native / "native_receipt.json")
                or previous["gate"] != manifest["onnx_gate"]
            ):
                raise ValueError("Original graph, native receipt or parity gate mismatch")
    onnx.checker.check_model(str(path))
    graph = onnx.load(str(path))
    ops = dict(sorted(Counter(n.op_type for n in graph.graph.node).items()))
    del graph
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    rows = []
    with torch.inference_mode():
        for name, x in zip(names, inputs):
            ref = [v.numpy() for v in model(torch.from_numpy(x))]
            started = time.perf_counter()
            candidate = session.run(["detections", "prototypes"], {"image": x})
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "field": name,
                    "ort_s": elapsed,
                    "outputs": compare_outputs(ref, candidate, manifest["onnx_gate"]),
                }
            )
    passed = all(r["outside"] == 0 for f in rows for r in f["outputs"])
    write_json(
        output / "onnx_receipt.json",
        {
            "schema": "compass-neural-onnx-parity-v1",
            "replayed_onnx_receipt_sha256": file_hash(replay / "onnx_receipt.json")
            if replay
            else None,
            "pass": passed,
            "ort": ort.__version__,
            "onnx": onnx.__version__,
            "weight_sha256": WEIGHT_SHA,
            "source_commit": SOURCE,
            "manifest_sha256": file_hash(manifest_path),
            "native_receipt_sha256": file_hash(native / "native_receipt.json"),
            "onnx_sha256": file_hash(path),
            "onnx_bytes": path.stat().st_size,
            "opset": 11,
            "operators": ops,
            "input_shape": list(first.shape),
            "gate": manifest["onnx_gate"],
            "fields": rows,
        },
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "manifest", "source", "native", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--replay-onnx",
        type=Path,
        help="Audit an already exported graph, retaining the original receipt",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        passed = export(
            args.assets,
            args.manifest,
            args.source.resolve(),
            args.native,
            args.output,
            args.replay_onnx,
        )
    except Exception as error:
        if args.output.is_dir():
            write_json(args.output / "failure.json", {"status": "failed", "error": repr(error)})
        raise
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
