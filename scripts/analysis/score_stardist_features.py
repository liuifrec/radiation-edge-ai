"""Compare signed KL720 internal features to source ONNX at the same projected training input."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from stardist_bie import load_tensor
from stardist_internal_features import IMAGE, digest, ensure, mapping, read, write
from stardist_training_precision import metrics, nearest

MAPPING = "13033311674e85d8e182a57be76b572dfc00f85b3109b7f022deffb94ebec6d4"
PUBLIC_HEADS = ("Identity:0", "Identity_1:0")


def sessions(graph, layers):
    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    known = {v.name: v for v in list(model.graph.value_info) + list(model.graph.output)}
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 2
    original = ort.InferenceSession(str(graph), opts, providers=["CPUExecutionProvider"])
    ensure(tuple(x.name for x in original.get_outputs()) == PUBLIC_HEADS, "Wrong graph heads")
    for layer in layers:
        name = layer["source_tensor"]
        if name not in PUBLIC_HEADS:
            model.graph.output.append(known[name])
    tapped = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    return original, tapped


def compare_feature(path, feature, layer, descriptor, reference):
    shape = tuple(layer["shape"])
    (bits,) = descriptor["output_datapath_bitwidth"]
    dtype = {8: "|i1", 15: "<i2", 16: "<i2"}[bits]
    ensure(
        feature["dtype"] == dtype
        and path.name == f"tap-{layer['index']:02d}.bin"
        and digest(path) == feature["sha256"]
        and 0 <= feature["native_float_max_abs"] <= 1e-7
        and len(feature["native_float_sha256"]) == 64,
        "Unbound compact signed buffer or failed native float check",
    )
    words = np.fromfile(path, dtype=dtype).reshape(shape)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    ensure(
        words.min() >= lo
        and words.max() <= hi
        and reference.shape == shape
        and reference.dtype == np.float32
        and np.isfinite(reference).all(),
        "Signed range or source tensor changed",
    )
    scale = np.asarray(descriptor["output_scale"], dtype=np.float64)
    radix = np.asarray(descriptor["output_datapath_radix"], dtype=np.int32)
    ensure(
        scale.shape == radix.shape == (1, shape[1])
        and np.isfinite(scale).all()
        and np.all(scale > 0),
        "Per-channel fixed-point descriptor differs",
    )
    # The compact simulator codes are channel-major, in the source tensor's spatial order.
    step = np.exp2(-radix.astype(np.float64)) / scale
    ensure(np.isfinite(step).all() and (step > 0).all(), "Nonfinite quantization step")
    step = step[:, :, None, None]
    signed_value = words * step
    delta = np.abs(signed_value - reference)
    steps = delta / step
    exceeds_step = steps > 1
    outside = int(np.count_nonzero(exceeds_step))
    below = reference < lo * step
    above = reference > hi * step
    outside_range = int(np.count_nonzero(exceeds_step & (below | above)))
    # Any signed code incurs more than one step of absolute error at these locations.
    unavoidable = int(
        np.count_nonzero((reference < (lo - 1) * step) | (reference > (hi + 1) * step))
    )
    count = words.size
    row = {
        "index": layer["index"],
        "native_signed_sha256": feature["sha256"],
        "native_float_text_sha256": feature["native_float_sha256"],
        "native_float_max_abs": feature["native_float_max_abs"],
        "dtype": dtype,
        "bits": bits,
        "elements": count,
        "scale_per_channel": scale[0].tolist(),
        "radix_per_channel": radix[0].tolist(),
        "peak_absolute_error": float(delta.max()),
        "mean_absolute_error": float(delta.mean()),
        "p95_absolute_error_in_steps": float(np.quantile(steps, 0.95)),
        "peak_absolute_error_in_steps": float(steps.max()),
        "mean_absolute_error_in_steps": float(steps.mean()),
        "outside_one_step_count": outside,
        "outside_one_step_fraction": outside / count,
        "outside_one_step_and_source_outside_range_count": outside_range,
        "outside_one_step_unavoidable_from_signed_range_count": unavoidable,
        "at_minimum_code_fraction": float(np.mean(words == lo)),
        "at_maximum_code_fraction": float(np.mean(words == hi)),
        "source_below_range_fraction": float(np.mean(below)),
        "source_above_range_fraction": float(np.mean(above)),
    }
    return row, signed_value


def score(graph, generation, inputs, diagnosis, training, metadata, capture, output):
    plan = read(capture / "mapping.json")
    ensure(digest(capture / "mapping.json") == MAPPING, "Unrecognized internal capture")
    launch = read(capture / "launch.json")
    ensure(
        launch["returncode"] == 0
        and launch["command"][-2:] == ["--vendor-features", MAPPING]
        and IMAGE in launch["command"]
        and launch["log_sha256"] == digest(capture / "vendor.log"),
        "Incomplete or unbound internal capture",
    )
    ensure(
        plan == mapping(graph, generation, inputs, diagnosis, training, metadata),
        "Mapping disagrees with source graph, vendor descriptors or training selection",
    )
    layers = plan["layers"]
    names = [layer["source_tensor"] for layer in layers]
    ensure(len(set(names)) == len(layers) == 21, "Expected 21 unique source features")
    original, tapped = sessions(graph, layers)
    (descriptor,) = read(diagnosis)["ioinfo"]["input"]
    scales = read(metadata / "radix.json")
    rows = []
    for i, member in enumerate(plan["members"]):
        case = capture / f"case-{i:02d}"
        receipt = read(case / "receipt.json")
        ensure(
            receipt["id"] == member["id"]
            and receipt["input_sha256"] == member["input_sha256"]
            and receipt["bie_sha256"] == plan["bie_sha256"]
            and receipt["mapping_sha256"] == MAPPING
            and [v["index"] for v in receipt["features"]] == [v["index"] for v in layers],
            "Capture differs from the ordered training-feature plan",
        )
        x, clipped = nearest(load_tensor(inputs, member), descriptor)
        feed = {descriptor["name"]: x}
        source_heads = original.run(list(PUBLIC_HEADS), feed)
        outputs = list(dict.fromkeys([*names, *PUBLIC_HEADS]))
        source = dict(zip(outputs, tapped.run(outputs, feed)))
        # Exposing intermediate nodes can affect runtime fusion. Check both public endpoints.
        head_checks = {}
        for name, ref, atol in zip(PUBLIC_HEADS, source_heads, (1e-5, 1e-4)):
            observed = source[name]
            ensure(np.allclose(observed, ref, atol=atol, rtol=1e-4), "Taps changed a public head")
            head_checks[name] = float(np.max(np.abs(observed - ref)))
        metrics = []
        for layer, feature in zip(layers, receipt["features"]):
            name = layer["source_tensor"]
            prefix = (
                "layer_output_" if layer["vendor_tensor"] in PUBLIC_HEADS else "layer_"
            ) + layer["vendor_tensor"].replace("/", "_")
            ensure(
                feature["native_prefix"] == prefix,
                "Native file prefix disagrees with mapped tensor",
            )
            if layer["vendor_tensor"] == PUBLIC_HEADS[0]:
                ensure(
                    np.array_equal(source[name], source[PUBLIC_HEADS[0]]),
                    "Named sigmoid source differs from its public probability endpoint",
                )
            row, values = compare_feature(
                case / feature["file"],
                feature,
                layer,
                scales[layer["vendor_node"]],
                source.pop(name),
            )
            if layer["vendor_tensor"] == PUBLIC_HEADS[0]:
                public = member["heads"]["probability"]
                target = training / public["file"]
                ensure(
                    digest(target) == public["sha256"]
                    and np.array_equal(
                        values.astype(np.float32), np.load(target, allow_pickle=False)
                    ),
                    "Decoded signed probability buffer differs from the public BIE",
                )
            metrics.append(row)
            del values
        rows.append(
            {
                "id": member["id"],
                "source_group": member["source_group"],
                "input_sha256": member["input_sha256"],
                "receipt_sha256": digest(case / "receipt.json"),
                "projected_input_clip_fraction": clipped,
                "instrumented_public_head_max_abs": head_checks,
                "layers": metrics,
            }
        )
    common = [
        layer["index"]
        for j, layer in enumerate(layers)
        if all(row["layers"][j]["outside_one_step_count"] > 0 for row in rows)
    ]
    write(
        output,
        {
            "scope": "Four training fields from four acquisition groups. One frozen default INT8 BIE.",
            "graph_sha256": plan["graph_sha256"],
            "bie_sha256": plan["bie_sha256"],
            "input_manifest_sha256": plan["inputs_sha256"],
            "diagnosis_sha256": plan["diagnosis_sha256"],
            "metadata_sha256": plan["metadata_sha256"],
            "mapping_sha256": MAPPING,
            "capture_launch_sha256": digest(capture / "launch.json"),
            "layers": layers,
            "unmapped": plan["unmapped"],
            "fields": rows,
            "first_layer_outside_one_local_step_on_every_field": common[0] if common else None,
            "layers_outside_one_local_step_on_every_field": common,
            "interpretation": "First measured departure in graph order. Weight, accumulator, arithmetic and compiler contributions remain unresolved.",
        },
    )


def intervene(
    graph, generation, inputs, diagnosis, training, metadata, capture, internal_score, output
):
    """Inject only the first captured ReLU values into the unchanged downstream FP32 graph."""
    ensure(
        digest(internal_score)
        == "0d9514f8a7da6bd74fe76959f3cf514eca615b10a1cc94c274ffa6119ecd7121",
        "Intervention requires the completed four-field internal localization",
    )
    measured = read(internal_score)
    plan = mapping(graph, generation, inputs, diagnosis, training, metadata)
    ensure(
        digest(capture / "mapping.json") == measured["mapping_sha256"] == MAPPING
        and read(capture / "mapping.json") == plan
        and digest(capture / "launch.json") == measured["capture_launch_sha256"],
        "Different four-field source, feature mapping or capture",
    )
    layer = plan["layers"][0]
    name = layer["source_tensor"]
    ensure(
        layer["operator"] == "Relu"
        and layer["index"] == 42
        and layer["index"] == measured["first_layer_outside_one_local_step_on_every_field"],
        "The measured earliest common tap changed",
    )
    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    suffix = onnx.utils.Extractor(model).extract_model([name], list(PUBLIC_HEADS))
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 2
    payload = suffix.SerializeToString()
    downstream = ort.InferenceSession(payload, opts, providers=["CPUExecutionProvider"])
    ensure([v.name for v in downstream.get_inputs()] == [name], "Unexpected suffix boundary")
    original, tapped = sessions(graph, [layer])
    (input_info,) = read(diagnosis)["ioinfo"]["input"]
    descriptor = read(metadata / "radix.json")[layer["vendor_node"]]
    (bits,) = descriptor["output_datapath_bitwidth"]
    step = (
        np.exp2(-np.asarray(descriptor["output_datapath_radix"], np.float64))
        / np.asarray(descriptor["output_scale"], np.float64)
    )[:, :, None, None]
    lower, upper = -(1 << (bits - 1)) * step, ((1 << (bits - 1)) - 1) * step
    fields = []
    for i, (member, prior) in enumerate(zip(plan["members"], measured["fields"])):
        case = capture / f"case-{i:02d}"
        receipt = case / "receipt.json"
        ensure(
            member["id"] == prior["id"] and digest(receipt) == prior["receipt_sha256"],
            "Different measured training field",
        )
        feature = read(receipt)["features"][0]
        ensure(feature["index"] == layer["index"], "Wrong captured stem")
        x, _ = nearest(load_tensor(inputs, member), input_info)
        feed = {input_info["name"]: x}
        expected = original.run(list(PUBLIC_HEADS), feed)
        (pristine,) = tapped.run([name], feed)
        _, signed = compare_feature(case / feature["file"], feature, layer, descriptor, pristine)
        baseline = downstream.run(list(PUBLIC_HEADS), {name: pristine})
        match = [bool(np.array_equal(a, b)) for a, b in zip(baseline, expected)]
        ensure(
            all(match),
            "Pristine stem through the extracted suffix changed the original public heads",
        )
        constrained = np.clip(pristine.astype(np.float64), lower, upper).astype(np.float32)
        actual = []
        for head in ("probability", "distance"):
            entry = member["heads"][head]
            path = training / entry["file"]
            ensure(digest(path) == entry["sha256"], "Original BIE training head changed")
            actual.append(np.load(path, allow_pickle=False))
        bie_delta = actual[0].astype(np.float64) - expected[0]
        peak = np.unravel_index(np.abs(bie_delta).argmax(), bie_delta.shape)
        arms = {
            "pristine": baseline,
            "clip_without_rounding": downstream.run(list(PUBLIC_HEADS), {name: constrained}),
            "captured_signed": downstream.run(
                list(PUBLIC_HEADS), {name: signed.astype(np.float32)}
            ),
        }
        comparisons = {}
        for label, heads in arms.items():
            for value, original_head in zip(heads, expected):
                ensure(
                    value.shape == original_head.shape and np.isfinite(value).all(),
                    "Invalid downstream head",
                )
            delta = float(heads[0][peak]) - float(expected[0][peak])
            comparisons[label] = {
                "vs_pristine": metrics(heads, expected),
                "vs_actual_bie": metrics(heads, actual),
                "probability_at_bie_peak": float(heads[0][peak]),
                "signed_change_at_bie_peak": delta,
                "fraction_of_bie_signed_change_at_its_peak": delta / float(bie_delta[peak])
                if bie_delta[peak]
                else None,
            }
        fields.append(
            {
                "id": member["id"],
                "source_group": member["source_group"],
                "input_sha256": member["input_sha256"],
                "signed_tap_sha256": feature["sha256"],
                "population": "same four registered training fields",
                "pristine_suffix_outputs_bit_exact": match,
                "actual_bie_vs_pristine": metrics(actual, expected),
                "bie_peak_yx": [int(v) for v in peak[-2:]],
                "tie_count_at_absolute_maximum": int(
                    np.count_nonzero(np.abs(bie_delta) == abs(bie_delta[peak]))
                ),
                "pristine_probability_at_bie_peak": float(expected[0][peak]),
                "bie_probability_at_peak": float(actual[0][peak]),
                "bie_signed_change_at_peak": float(bie_delta[peak]),
                "arms": comparisons,
            }
        )
    write(
        output,
        {
            "scope": "Four previously selected calibration fields. Interventions on one ReLU with a common remaining FP32 suffix.",
            "parent_score_sha256": digest(internal_score),
            "mapping_sha256": MAPPING,
            "graph_sha256": plan["graph_sha256"],
            "bie_sha256": plan["bie_sha256"],
            "suffix_sha256": hashlib.sha256(payload).hexdigest(),
            "layer": layer,
            "comparison_baseline": "Untouched full source FP32 graph on the closest representable model input.",
            "fields": fields,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "graph",
        "generation",
        "inputs",
        "diagnosis",
        "training",
        "metadata",
        "capture",
    ):
        parser.add_argument(arg, type=Path)
    intervention = sys.argv[1:2] == ["intervene"]
    if intervention:
        parser.add_argument("internal_score", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[2:] if intervention else sys.argv[1:])
    if intervention:
        intervene(**vars(args))
    else:
        score(**vars(args))
