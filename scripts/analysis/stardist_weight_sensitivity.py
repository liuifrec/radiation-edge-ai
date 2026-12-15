"""Training-only layer-43 weight sensitivity on four measured V5 inputs.

Symmetric per-output-channel rounding is a proxy, not a vendor simulator.
The gate concerns perturbation relative to untouched FP32. Distances to the
actual signed layer 44 are descriptive, never a tuning or deployment gate.
"""

import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np
import stardist_decoder_boundaries as cuts
from stardist_bie import read, sha, write
from stardist_coupled_control import signed
from stardist_stem_equalize import CONSUMER, require

SCORE = "16409c465232cc5682d4c1ba1b6881ea5d52b8ba6cfb96a50bc1a0582d415084"


def rounded(weights, bits):
    require(
        bits in (8, 16)
        and weights.ndim == 4
        and weights.dtype == np.float32
        and np.isfinite(weights).all(),
        "Invalid weights or width",
    )
    peak = np.max(np.abs(weights.astype(np.float64)), axis=(1, 2, 3), keepdims=True)
    step = np.where(peak == 0, 1.0, peak / ((1 << (bits - 1)) - 1))
    return (np.rint(weights / step) * step).astype(np.float32)


def difference(actual, expected, step):
    require(
        actual.shape == expected.shape
        and np.isfinite(actual).all()
        and np.isfinite(expected).all()
        and np.isfinite(step).all()
        and (step > 0).all(),
        "Invalid activation or step",
    )
    delta = np.abs(actual.astype(np.float64) - expected) / step
    return {
        "elements": delta.size,
        "mean_absolute_steps": float(delta.mean()),
        "peak_absolute_steps": float(delta.max()),
        "outside_one_step_count": int(np.count_nonzero(delta > 1)),
    }


def supports_hypothesis(low, high):
    return (
        low["elements"] == high["elements"] > 0
        and low["mean_absolute_steps"] >= 1.0
        and low["outside_one_step_count"] > 0.01 * low["elements"]
        and high["mean_absolute_steps"] <= 0.25 * low["mean_absolute_steps"]
        and high["outside_one_step_count"] <= low["outside_one_step_count"]
    )


def sessions(graph, first, last):
    import onnx
    import onnxruntime as ort

    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    part = onnx.utils.Extractor(model).extract_model([first], [last])
    conv, relu = [n for n in part.graph.node if n.op_type != "Constant"]
    require(
        conv.name == CONSUMER
        and conv.op_type == "Conv"
        and conv.input[0] == first
        and relu.op_type == "Relu"
        and relu.input[0] == conv.output[0]
        and relu.output[0] == last,
        "Unexpected 42 to 44 cut",
    )
    const = {n.output[0]: n.attribute[0].t for n in part.graph.node if n.op_type == "Constant"}
    kernel, bias = (const[k] for k in conv.input[1:])
    original = onnx.numpy_helper.to_array(kernel).copy()
    require(original.shape == (32, 32, 3, 3) and list(bias.dims) == [32], "Changed Conv parameters")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    result, hashes = {}, {"bias": hashlib.sha256(bias.raw_data).hexdigest()}
    for mode, weights in (
        ("fp32", original),
        ("int8", rounded(original, 8)),
        ("int16", rounded(original, 16)),
    ):
        kernel.raw_data = weights.tobytes()
        onnx.checker.check_model(part)
        hashes[mode] = hashlib.sha256(kernel.raw_data).hexdigest()
        result[mode] = ort.InferenceSession(
            part.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
    return result, hashes


def run(campaign, root, follow, work):
    directory, score = work / "stardist-cuts", work / "stardist-cuts.json"
    require(sha(score) == SCORE, "Changed V5 decoder evidence")
    data = read(score)
    plan, captures = cuts.verified_capture(
        SimpleNamespace(
            campaign=campaign,
            root=root,
            follow=follow,
            directory=directory,
            launch_sha256=data["launch_sha256"],
        )
    )
    graph = root / "stem-v5/optimized.onnx"
    radix = read(root / "stem-v5-bie/metadata/radix.json")
    require(
        sha(graph) == data["graph_sha256"] == plan["graph_sha256"]
        and data["script_sha256"] == sha(Path(cuts.__file__))
        and data["all_controls_bitwise"] is True
        and radix[CONSUMER]["weight_bitwidth"] == [8]
        and len(data["fields"]) == len(captures) == 4,
        "Wrong graph, controls or weight precision",
    )
    layers = plan["layers"][:2]
    first, last = [t["source_tensor"] for t in layers]
    models, hashes = sessions(graph, first, last)
    fields = []
    for i, field in enumerate(data["fields"]):
        a, b = field["scores"][:2]
        case = directory / f"case-{i:02d}"
        stats = b["activation"]
        require(
            (a["index"], b["index"]) == (42, 44)
            and field["id"] == plan["members"][i]["id"]
            and stats["bits"] == 15
            and stats["dtype"] == "<i2"
            and stats["native_signed_sha256"] == captures[i][1]["sha256"],
            "Changed training input or target",
        )
        words, scale = signed(case, layers[0], a)
        x = (words * scale).astype(np.float32)
        codes = np.fromfile(case / "tap-44.bin", dtype="<i2").reshape(layers[1]["shape"])
        require(codes.min() >= -16384 and codes.max() <= 16383, "Invalid signed 15-bit target")
        step = (
            np.exp2(-np.asarray(stats["radix_per_channel"], np.float64))
            / np.asarray(stats["scale_per_channel"], np.float64)
        )[None, :, None, None]
        values = {k: session.run([last], {first: x})[0] for k, session in models.items()}
        against = {k: cuts.interval(v, codes * step, stats) for k, v in values.items()}
        require(
            against["fp32"]["outside_one_step_count"] == b["interval"]["outside_one_step_count"]
            and np.isclose(
                against["fp32"]["mean_absolute_steps"],
                b["interval"]["mean_absolute_steps"],
                rtol=1e-6,
                atol=1e-6,
            ),
            "Unrounded interval differs from original replay",
        )
        delta = {k: difference(values[k], values["fp32"], step) for k in ("int8", "int16")}
        fields.append(
            {
                "id": field["id"],
                "training_index": field["training_index"],
                "input_sha256": field["input_sha256"],
                "vs_actual_44": against,
                "vs_fp32": delta,
                "supports_weight_hypothesis": supports_hypothesis(delta["int8"], delta["int16"]),
            }
        )
    return {
        "phase": "training_only_conv43_ideal_weight_rounding",
        "script_sha256": sha(Path(__file__)),
        "graph_sha256": data["graph_sha256"],
        "bie_sha256": data["bie_sha256"],
        "score_sha256": SCORE,
        "capture_launch_sha256": data["launch_sha256"],
        "parameter_sha256": hashes,
        "fields": fields,
        "supports_weight_hypothesis": all(f["supports_weight_hypothesis"] for f in fields),
        "interpretation": "Nearest-even symmetric per-output maximum proxy. Original bias, FP32 arithmetic. No vendor weight emulation or attribution.",
        "gate": "All four vs FP32. INT8 mean >=1 step and >1% outside one. INT16 mean <=25% of INT8 with no increase in outside count.",
        "physical_execution": False,
        "bie_inference": False,
        "qualified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "root", "follow", "work", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Require fresh output")
    result = run(args.campaign, args.root, args.follow, args.work)
    write(args.output, result)
    print(result["supports_weight_hypothesis"], sha(args.output))
