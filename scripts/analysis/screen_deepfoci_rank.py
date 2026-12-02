"""Check the released DeepFoci center-volume ONNX boundary and list its volumetric operations."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.deepfoci_public import WEIGHT, released_detector


def screen(release, output):
    import onnx
    import onnxruntime as ort
    import torch

    native_dir = release / "native-02"
    receipt_path = native_dir / "native.json"
    if (
        sha256_file(receipt_path)
        != "20ae0c0ca4ca37bebb954c2dced2ae6fb27ecbb1511af457efc1d301486c61c1"
    ):
        raise ValueError("Expected the registered center-volume native receipt")
    receipt = json.loads(receipt_path.read_bytes())
    saved = native_dir / "input_scores_points.npz"
    if sha256_file(saved) != receipt["artifacts"][saved.name] or receipt["weight_sha256"] != WEIGHT:
        raise ValueError("Native comparison does not describe the registered release")
    with np.load(saved, allow_pickle=False) as archive:
        x, expected = archive["input"], archive["native"]
        points = {k: archive[k + "_predicted_yxz"] for k in ("points_53BP1", "points_gH2AX")}
    if x.shape != (1, 3, 96, 96, 48) or x.dtype != np.float32 or expected.shape != x.shape[1:]:
        raise ValueError("Expected the original central three-channel volume")
    output.mkdir(parents=True, exist_ok=False)
    data = {
        "schema": "deepfoci_rank_five_screen_v1",
        "checkpoint_sha256": WEIGHT,
        "native_receipt_sha256": sha256_file(receipt_path),
        "input_record_sha256": sha256_file(saved),
        "engineering_scope": "One registered volumetric crop; no independent biological qualification",
        "criteria": {"all_finite": True, "rtol": 1e-4, "atol": 1e-5, "both_peak_lists_exact": True},
        "status": "started",
    }
    try:
        torch.set_num_threads(2)
        model = released_detector(release)
        from evaluate_detections import detect

        if model.training:
            raise ValueError("The release mode changed")
        gp = output / "deepfoci_rank5.onnx"
        torch.onnx.export(
            model,
            torch.from_numpy(x),
            str(gp),
            input_names=["volume"],
            output_names=["scores"],
            opset_version=11,
            dynamo=False,
        )
        graph = onnx.load(str(gp))
        onnx.checker.check_model(graph)
        inferred = onnx.shape_inference.infer_shapes(graph)
        descriptors = {
            v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]
        }
        spatial_ops = []
        for node in graph.graph.node:
            if node.op_type in ("Conv", "MaxPool", "ConvTranspose"):
                kernel = next(a for a in node.attribute if a.name == "kernel_shape")
                spatial_ops.append(
                    {
                        "name": node.name,
                        "op": node.op_type,
                        "kernel": list(kernel.ints),
                        "input_shape": descriptors.get(node.input[0]),
                        "output_shape": descriptors.get(node.output[0]),
                    }
                )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        session = ort.InferenceSession(str(gp), opts, providers=["CPUExecutionProvider"])
        (actual,) = session.run(["scores"], {"volume": x})
        if (
            actual.shape != (1, *expected.shape)
            or actual.dtype != np.float32
            or not np.isfinite(actual).all()
        ):
            raise ValueError("Malformed or nonfinite ONNX score volume")
        delta = np.abs(actual[0].astype(np.float64) - expected)
        excess = int(
            np.count_nonzero(delta > 1.0e-5 + 1.0e-4 * np.abs(expected.astype(np.float64)))
        )
        matched = {}
        for channel, k in enumerate(points):
            settings = model.postprocessing_params[channel]
            observed = np.asarray(
                sorted(detect(actual[0, channel], settings["T"], settings["h"], settings["d"])),
                dtype=int,
            ).reshape(-1, 3)
            matched[k] = {
                "count": len(observed),
                "identical_coordinates": np.array_equal(observed, points[k]),
            }
        data.update(
            onnx_sha256=sha256_file(gp),
            opset=11,
            geometries=spatial_ops,
            op_counts=dict(collections.Counter(n.op_type for n in graph.graph.node)),
            scalar_count=delta.size,
            max_abs=float(delta.max()),
            outside_tolerance=excess,
            marker_peaks=matched,
            status="passed"
            if not excess and all(v["identical_coordinates"] for v in matched.values())
            else "failed",
            runtime={
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
            },
        )
    except Exception as exc:
        data.update(status="failed", error=repr(exc))
        raise
    finally:
        (output / "receipt.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # Import the actual released marker decoder only after the loader validates its source.
    result = screen(args.release, args.output)
    raise SystemExit(0 if result["status"] == "passed" else 2)
