"""Compare the released StarDist nuclear instance model and fixed KL720 candidate graphs."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.mndino_demo import score, write_json
from radiation_edge_ai.mnfinder_screen import (
    STAR_FILES,
    STAR_SHA,
    dense_ids,
    read_panel,
    require_sha,
)

POLICY = Path(__file__).resolve().parents[2] / "docs/STARDIST_ENGINEERING_V1.json"
SHAPES = ((1, 1, 160, 160), (1, 32, 160, 160))
HEADS = ("probability", "distance")


def load(path):
    return json.loads(path.read_bytes())


def load_model(root):
    # These candidates run on the workstation CPU. The original native run used TensorFlow CPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    from stardist.models import StarDist2D

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if version("stardist") != "0.9.1" or tf.config.get_visible_devices("GPU"):
        raise ValueError("Expected the StarDist 0.9.1 CPU environment")
    require_sha(root / "stardist-fluo.zip", STAR_SHA)
    for name, digest in STAR_FILES.items():
        require_sha(root / "stardist-fluo" / name, digest)
    model = StarDist2D(None, name="stardist-fluo", basedir=root)
    if model.keras_model.count_params() != 1425185 or tuple(model.config.grid) != (2, 2):
        raise ValueError("Unexpected native network")
    return model, tf


def decode(detector, heads):
    """Use the released sparse candidate selection and polygon decoder on these unpadded fields."""
    from stardist.nms import _ind_prob_thresh

    prob, raw_dist = heads
    prob = prob[0, 0]
    dist = np.maximum(1e-3, raw_dist[0].transpose(1, 2, 0))
    selected = _ind_prob_thresh(prob, detector.thresholds.prob, b=2)
    points = np.column_stack(np.where(selected)) * np.asarray(detector.config.grid)
    labels, _ = detector._instances_from_prediction(
        (320, 320),
        prob[selected],
        dist[selected],
        points=points,
        prob_thresh=detector.thresholds.prob,
        nms_thresh=detector.thresholds.nms,
    )
    return dense_ids(labels)


def head_metrics(values, expected, name, gates):
    shape = SHAPES[HEADS.index(name)]
    if any(
        a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all()
        for a in (values, expected)
    ):
        raise ValueError(f"Invalid {name} head, expected finite float32 {shape}")
    difference = np.abs(values - expected)
    return {
        "allclose": bool(
            np.allclose(values, expected, atol=gates[name + "_atol"], rtol=gates[name + "_rtol"])
        ),
        "mae": float(difference.mean(dtype=np.float64)),
        "max_abs": float(difference.max()),
        "elements": values.size,
    }


def instances(prediction, archived, gates):
    stats = score(prediction, archived)
    count, reference = stats["predicted"], stats["reference"]
    mean_area = np.count_nonzero(prediction) / count if count else 0.0
    ref_area = np.count_nonzero(archived) / reference if reference else 0.0
    shift = abs(mean_area - ref_area) / ref_area if ref_area else None
    area_ok = (
        shift <= gates["maximum_field_mean_area_relative_change"]
        if shift is not None
        else not count
    )
    dice = stats["dice"] if stats["dice"] is not None else 1.0
    return {
        **stats,
        "mean_area_px2": mean_area,
        "reference_mean_area_px2": ref_area,
        "relative_mean_area_change": shift,
        "different_label_pixels": int((prediction != archived).sum()),
        "passed": count == reference == stats["tp"]
        and dice >= gates["minimum_field_foreground_dice"]
        and area_ok,
    }


def export_graph(model, tf, path):
    import onnx
    import tf2onnx

    signature = [tf.TensorSpec((1, 1, 320, 320), tf.float32, name="fluorescence")]

    @tf.function(input_signature=signature)
    def neural(x):
        prob, dist = model.keras_model(tf.transpose(x, (0, 2, 3, 1)), training=False)
        return (
            tf.transpose(prob, (0, 3, 1, 2), name="probability"),
            tf.transpose(dist, (0, 3, 1, 2), name="radial_distances"),
        )

    tf2onnx.convert.from_function(
        neural, input_signature=signature, opset=11, output_path=str(path)
    )
    onnx.checker.check_model(str(path))


def runtime(graph):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    shapes = [tuple(o.shape) for o in session.get_outputs()]
    if (
        len(session.get_inputs()) != 1
        or tuple(session.get_inputs()[0].shape) != (1, 1, 320, 320)
        or len(shapes) != 2
        or set(shapes) != set(SHAPES)
    ):
        raise ValueError(f"Unexpected graph I/O contract: {shapes}")
    return session, [session.get_outputs()[shapes.index(shape)].name for shape in SHAPES]


def check_graph(root, output, optimized=None, expected_graph=None):
    from csbdeep.utils import normalize

    output.mkdir(parents=True, exist_ok=False)
    policy = load(POLICY)
    identities = policy["release"]
    panel_path = root / "panel-01/panel.json"
    native_path = root / "stardist-native-02/native.json"
    require_sha(panel_path, identities["panel_sha256"])
    require_sha(native_path, identities["native_receipt_sha256"])
    panel, native = read_panel(panel_path), load(native_path)
    if native["panel_sha256"] != sha256_file(panel_path):
        raise ValueError("Native results belong to another panel")
    model, tf = load_model(root)
    if optimized is None:
        graph = output / "stardist.onnx"
        export_graph(model, tf, graph)
    else:
        graph = optimized
        require_sha(graph, expected_graph)
    session, names = runtime(graph)
    report = {
        "phase": "optimized_fp32" if optimized else "onnx_fp32",
        "policy_sha256": hashlib.sha256(POLICY.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "weight_sha256": STAR_FILES["weights_best.h5"],
        "graph_sha256": sha256_file(graph),
        "graph_bytes": graph.stat().st_size,
        "panel_sha256": sha256_file(panel_path),
        "native_sha256": sha256_file(native_path),
        "runtime": {
            name: version(name)
            for name in (
                "tensorflow",
                "stardist",
                "csbdeep",
                "numpy",
                "onnxruntime",
                "onnx",
                "tf2onnx",
            )
        },
        "head_names_probability_then_distance": names,
        "fields": [],
        "passed": False,
    }
    try:
        for row in panel["fields"]:
            filename = row["file"]
            source, archive = panel_path.parent / filename, native_path.parent / filename
            require_sha(source, row["sha256"])
            require_sha(archive, native["artifacts"][filename])
            with np.load(source, allow_pickle=False) as arrays:
                x = normalize(arrays["image"], 1, 99.8)[None, None]
                annotated = arrays["nuclei"]
            with np.load(archive, allow_pickle=False) as arrays:
                archived = arrays["nuclei"]
            expected = [
                a.numpy().transpose(0, 3, 1, 2)
                for a in model.keras_model(x.transpose(0, 2, 3, 1), training=False)
            ]
            actual = session.run(names, {session.get_inputs()[0].name: x})
            heads = {
                h: head_metrics(a, e, h, policy["fp32"]) for h, a, e in zip(HEADS, actual, expected)
            }
            original = instances(decode(model, expected), archived, policy["fp32"])
            predicted = decode(model, actual)
            converted = instances(predicted, archived, policy["fp32"])
            capture = output / filename
            np.savez_compressed(
                capture,
                input=x,
                probability=expected[0],
                distance=expected[1],
                graph_probability=actual[0],
                graph_distance=actual[1],
                nuclei=predicted,
            )
            result = {
                "field": row["field"],
                "source_sha256": row["image_sha256"],
                "source_group": row["dataset"],
                "coordinates_yx": row["yx"],
                "metadata": row["meta"],
                "witness": filename,
                "witness_sha256": sha256_file(capture),
                "heads": heads,
                "original_vs_archive": original,
                "converted_vs_archive": converted,
                "converted_vs_annotations": score(predicted, annotated),
                "passed": all(m["allclose"] for m in heads.values())
                and original["passed"]
                and converted["passed"],
            }
            report["fields"].append(result)
            print(f"{row['field']}: {result['passed']} {converted['predicted']} nuclei", flush=True)
        report["passed"] = len(report["fields"]) == 16 and all(
            row["passed"] for row in report["fields"]
        )
    finally:
        write_json(output / "parity.json", report)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Authenticated previous MNFinder/StarDist experiment root"
    )
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument("--optimized", type=Path)
    parser.add_argument("--optimized-sha256")
    args = parser.parse_args()
    if bool(args.optimized) != bool(args.optimized_sha256):
        parser.error("Supply --optimized and --optimized-sha256 together")
    raise SystemExit(
        0 if check_graph(args.root, args.output, args.optimized, args.optimized_sha256) else 1
    )
