"""Export the unchanged released neural graph and apply the prospectively declared witness gate."""
import argparse
import json
from pathlib import Path

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from screen_deepblink_foci import WEIGHT


def compare(weights, native, out):
    import onnx
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    result = {"status": "started", "native_sha256": sha256_file(native/"receipt.json"), "rows": []}
    out.mkdir(parents=True, exist_ok=False)
    try:
        receipt = json.loads((native/"receipt.json").read_bytes())
        if sha256_file(weights) != WEIGHT or receipt.get("status") != "native_measured" or receipt["weights_sha256"] != WEIGHT:
            raise ValueError("Native witness or released-weight qualification missing")
        witnesses = {"z%03d.npz" % r["section"]: sha256_file(native/("z%03d.npz" % r["section"]))
                     for r in receipt["sections"]}
        if len(witnesses) != 3:
            raise ValueError("Expected three different prospectively selected sections")
        (out/"native_inputs.json").write_text(json.dumps(witnesses, indent=2), encoding="utf-8")
        result["witness_manifest_sha256"] = sha256_file(out/"native_inputs.json")
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(2)
        model = tf.keras.models.load_model(weights, compile=False)
        signature = [tf.TensorSpec([1,256,256,1], tf.float32, name="image")]
        @tf.function(input_signature=signature)
        def neural(image):
            return tf.identity(model(image, training=False), name="spots")
        path = out/"deepblink.onnx"
        graph, _ = tf2onnx.convert.from_function(neural, input_signature=signature, opset=11, output_path=str(path))
        onnx.checker.check_model(graph)
        result["onnx_sha256"] = sha256_file(path)
        result["onnx_bytes"] = path.stat().st_size
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for entry in receipt["sections"]:
            file = native / ("z%03d.npz" % entry["section"])
            if witnesses[file.name] != sha256_file(file):
                raise ValueError("Unbound native witness")
            with np.load(file, allow_pickle=False) as data:
                actual = session.run(None, {session.get_inputs()[0].name: data["input"]})[0][0]
                expected = data["native"]
                if actual.shape != expected.shape or not np.isfinite(actual).all():
                    raise ValueError("Bad ONNX geometry or values")
                diff = np.abs(actual-expected)
                selected = expected[...,0] > .5
                changed = int((selected != (actual[...,0] > .5)).sum())
                outside = int((diff > 1e-5 + 1e-4*np.abs(expected)).sum())
                stride = 256//expected.shape[0]
                point_max_px = float((diff[...,1:3][selected]*stride).max()) if selected.any() else 0.
                result["rows"].append(dict(section=entry["section"], scalars=int(diff.size), max_abs=float(diff.max()),
                                           outside=outside, cells_changed=changed, point_max_px=point_max_px,
                                           passed=not outside and not changed and point_max_px <= .01))
        result["status"] = "passed" if len(result["rows"]) == 3 and all(r["passed"] for r in result["rows"]) else "failed"
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        (out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights","native","out"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    raise SystemExit(0 if compare(args.weights,args.native,args.out)["status"]=="passed" else 1)

