"""Replay two authenticated v5 signed features separately through unchanged FP32 suffixes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import stardist_aligned as v5
import stardist_aligned_ptq as ptq
from stardist_bie import POLICY_HASH, load_tensor, policy, read, sha, write
from stardist_shared_step import measure
from stardist_stem_equalize import require

TAPS = {42: "functional_1/conv2d_1/Relu:0", 87: "functional_1/features_1/Relu:0"}
INDICES = [1, 4, 7, 10]


def exact(actual, expected):
    require(
        len(actual) == len(expected) == 2
        and all(
            a.dtype == b.dtype == np.float32
            and a.shape == b.shape
            and np.isfinite(a).all()
            and a.tobytes() == b.tobytes()
            for a, b in zip(actual, expected)
        ),
        "Both unmodified public heads must be bitwise identical",
    )


def panel(plan, rows):
    require(
        [(layer["index"], layer["source_tensor"]) for layer in plan["layers"]] == list(TAPS.items())
        and [m["training_index"] for m in plan["members"]] == INDICES
        and all(
            all(member[k] == value for k, value in rows[i].items())
            for member, i in zip(plan["members"], INDICES)
        ),
        "Expected both ordered taps on all four historical training fields",
    )


def suffix(model, name, outputs):
    import onnx
    import onnxruntime as ort

    cut = onnx.utils.Extractor(model).extract_model([name], list(outputs))
    onnx.checker.check_model(cut)
    payload = cut.SerializeToString()
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 2
    run = ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    require(
        [x.name for x in run.get_inputs()] == [name]
        and [x.name for x in run.get_outputs()] == list(outputs),
        "Unexpected suffix boundary",
    )
    return run, hashlib.sha256(payload).hexdigest()


def compare(actual, ancestor, control, thresholds, limits):
    return {
        "vs_unprojected_ancestor": measure(actual, ancestor, thresholds, limits),
        "vs_projected_control": measure(actual, control, thresholds, limits),
    }


def nearest_activation(pristine, stats):
    """Isolate ideal nearest-even rounding and clipping on just this grid."""
    bits = stats["bits"]
    radix = np.asarray(stats["radix_per_channel"], np.float64)
    scale = np.asarray(stats["scale_per_channel"], np.float64)
    require(
        pristine.ndim == 4
        and pristine.shape[0] == 1
        and pristine.dtype == np.float32
        and np.isfinite(pristine).all()
        and bits == 8
        and scale.shape == radix.shape == (pristine.shape[1],)
        and np.isfinite(scale).all()
        and (scale > 0).all()
        and np.isfinite(radix).all()
        and (radix == np.floor(radix)).all(),
        "Unexpected activation grid",
    )
    step = (np.exp2(-radix) / scale)[None, :, None, None]
    require(np.isfinite(step).all() and (step > 0).all(), "Invalid step")
    words = np.clip(np.rint(pristine / step), -128, 127)
    return (words * step).astype(np.float32)


def replay(case, layer, feature, descriptor, context, feed, control):
    from score_stardist_features import PUBLIC_HEADS, compare_feature

    index, name = layer["index"], layer["source_tensor"]
    tapped, downstream, _ = context
    require(
        feature["index"] == index
        and feature["file"] == f"tap-{index:02d}.bin"
        and feature["native_prefix"] == "layer_" + layer["vendor_tensor"].replace("/", "_"),
        "Wrong captured feature",
    )
    pristine, *observed = tapped.run([name, *PUBLIC_HEADS], feed)
    exact(observed, control)
    exact(downstream.run(list(PUBLIC_HEADS), {name: pristine}), control)
    stats, signed = compare_feature(case / feature["file"], feature, layer, descriptor, pristine)
    actual = downstream.run(list(PUBLIC_HEADS), {name: signed.astype(np.float32)})
    rounded = nearest_activation(pristine, stats)
    isolated = downstream.run(list(PUBLIC_HEADS), {name: rounded})
    return stats, actual, isolated


def score(campaign, release, root, capture, launch_sha256):
    import onnx
    import onnxruntime as ort
    import stardist_aligned_features as source
    from check_stardist_kl720 import runtime
    from score_stardist_features import PUBLIC_HEADS, sessions
    from stardist_training_precision import metrics, nearest

    from radiation_edge_ai.mnfinder_screen import STAR_FILES

    require(sha(capture / "launch.json") == launch_sha256, "Different capture launch")
    plan = source.verify(campaign, root, capture)
    parent, inputs, rows, _, _, descriptor = v5.training(campaign, root / "shared-step.json")
    panel(plan, rows)
    graph = root / "stem-v5/optimized.onnx"
    training = root / "stem-v5-training"
    threshold_file = release / "stardist-fluo/thresholds.json"
    radix = root / "stem-v5-bie/metadata/radix.json"
    require(sha(training / "training.json") == source.TRAINING, "Changed training decision")
    report = read(training / "training.json")
    provenance = report["provenance"]
    require(
        sha(graph) == plan["graph_sha256"] == provenance["graph_sha256"] == ptq.GRAPH
        and plan["bie_sha256"] == provenance["bie_sha256"]
        and sha(parent) == report["parent_sha256"]
        and sha(radix) == provenance["radix_sha256"]
        and sha(threshold_file) == report["thresholds_sha256"] == STAR_FILES["thresholds.json"]
        and report["descriptor_sha256"] == source.DESCRIPTOR
        and report["qualified"] is False,
        "Different source, graph, BIE or decoder",
    )
    scales, thresholds, limits = read(radix), read(threshold_file), policy()["quantized"]
    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    ancestor, names = runtime(parent)
    contexts = {}
    for layer in plan["layers"]:
        original, tapped = sessions(graph, [layer])
        contexts[layer["index"]] = (tapped, *suffix(model, layer["source_tensor"], PUBLIC_HEADS))

    fields = []
    for i, member in enumerate(plan["members"]):
        index = member["training_index"]
        case = capture / f"case-{i:02d}"
        record = read(case / "receipt.json")
        raw = load_tensor(inputs, member)
        projected, clipped = nearest(raw, descriptor)
        feed = {descriptor["name"]: projected}
        expected = ancestor.run(names, {descriptor["name"]: raw})
        control = original.run(list(PUBLIC_HEADS), feed)
        exact(original.run(list(PUBLIC_HEADS), {descriptor["name"]: raw}), expected)
        exact(control, ancestor.run(names, feed))
        previous = report["fields"][index]
        actual = []
        for head in ("probability", "distance"):
            meta = member["heads"][head]
            path = training / "raw" / f"{index:02d}-{head}.npy"
            require(
                meta["file"] == path.name
                and sha(path) == meta["sha256"] == previous["heads"][head],
                "Changed original training output",
            )
            actual.append(np.load(str(path), allow_pickle=False))
        bie = compare(actual, expected, control, thresholds, limits)
        require(
            all(value == previous[key] for key, value in bie["vs_unprojected_ancestor"].items()),
            "Training measurements changed",
        )
        taps = []
        for layer, feature in zip(plan["layers"], record["features"]):
            key = layer["index"]
            stats, heads, isolated = replay(
                case, layer, feature, scales[layer["vendor_node"]], contexts[key], feed, control
            )
            taps.append(
                {
                    "index": key,
                    "unmodified_cut_bitwise": True,
                    "activation": stats,
                    "ideal_grid_only": compare(isolated, expected, control, thresholds, limits),
                    **compare(heads, expected, control, thresholds, limits),
                    "vs_actual_bie": metrics(heads, actual),
                }
            )
        require(len(taps) == len(TAPS), "Missing tap")
        fields.append(
            {
                "id": member["id"],
                "training_index": index,
                "source_group": member["source_group"],
                "input_sha256": member["input_sha256"],
                "receipt_sha256": sha(case / "receipt.json"),
                "projected_input_clip_fraction": clipped,
                "projected_vs_unprojected": measure(control, expected, thresholds, limits),
                "actual_bie": bie,
                "taps": taps,
            }
        )
    return {
        "candidate": report["candidate"],
        "phase": "training_only_suffix_replay",
        "scope": "Four previously selected calibration fields. One signed feature substitution per FP32 suffix.",
        "interpretation": "Diagnostic comparisons only. Each capture includes upstream effects. Neither cut isolates their cause.",
        "training_screen_passed": report["training_screen_passed"],
        "qualified": False,
        "physical_execution": False,
        "bie_inference": False,
        "capture_launch_sha256": launch_sha256,
        "mapping_sha256": sha(capture / "mapping.json"),
        "training_sha256": source.TRAINING,
        "descriptor_sha256": source.DESCRIPTOR,
        "policy_sha256": POLICY_HASH,
        "thresholds_sha256": sha(threshold_file),
        "parent_sha256": sha(parent),
        "graph_sha256": sha(graph),
        "bie_sha256": plan["bie_sha256"],
        "script_sha256": sha(Path(__file__)),
        "onnxruntime": ort.__version__,
        "layers": [
            {**layer, "suffix_sha256": contexts[layer["index"]][2]} for layer in plan["layers"]
        ],
        "fields": fields,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "release", "root", "capture", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--launch-sha256", required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    require(not output.exists(), "Output already exists")
    write(output, score(**args))
