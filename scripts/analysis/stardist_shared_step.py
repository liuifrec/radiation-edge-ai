"""Training-only sensitivity to a shared signed grid after power-of-two channel alignment.

This changes one FP32 activation in memory. No model is generated or promoted.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import stardist_stem_equalize as v4
from stardist_bie import load_tensor, policy, read, sha, write
from stardist_stem_equalize import require


def aligned_grid(peaks):
    peaks = np.asarray(peaks, np.float64)
    require(
        peaks.shape == (32,)
        and np.isfinite(peaks).all()
        and (peaks >= 0).all()
        and peaks.max() > 0,
        "Invalid training maxima",
    )
    step = float(np.exp2(np.ceil(np.log2(peaks.max() / 127))))
    active = peaks > 0
    gain = np.zeros(32, np.int32)
    gain[active] = np.floor(np.log2(127 * step / peaks[active])).astype(np.int32)
    require(
        np.all(gain >= 0) and (np.ldexp(peaks, gain) <= 127 * step).all(),
        "Proposed alignment would saturate",
    )
    return step, gain


def project(feature, step, gain):
    require(
        feature.dtype == np.float32
        and feature.shape[:2] == (1, 32)
        and feature.ndim == 4
        and np.isfinite(feature).all()
        and (feature >= 0).all(),
        "Invalid first activation",
    )
    shift = gain[None, :, None, None]
    units = np.ldexp(feature.astype(np.float64), shift) / step
    require(np.isfinite(units).all() and units.max() <= 127, "Shared grid would clip")
    return np.ldexp(np.rint(units) * step, -shift).astype(np.float32)


def measure(actual, expected, thresholds, limits):
    from stardist_fixed_repeat import reconstruct
    from stardist_training_precision import metrics
    from radiation_edge_ai.mndino_demo import score

    for outputs in (actual, expected):
        require(
            len(outputs) == 2
            and all(
                x.shape == (1, c, 160, 160) and x.dtype == np.float32 and np.isfinite(x).all()
                for x, c in zip(outputs, (1, 32))
            ),
            "Invalid FP32 heads",
        )
    data = metrics(actual, expected)
    mask, ref = (reconstruct(heads, thresholds) for heads in (actual, expected))
    stats = score(mask, ref)
    p, r = stats["predicted"], stats["reference"]
    area = float(np.count_nonzero(mask) / p) if p else 0
    original = float(np.count_nonzero(ref) / r) if r else 0
    data.update(
        field_count_abs_error=abs(p - r),
        field_foreground_dice=stats["dice"],
        field_mean_area_relative_change=abs(area - original) / original if original else None,
    )
    checks = {}
    for k, value in data.items():
        if k == "field_foreground_dice":
            checks[k] = value is None or value >= limits[k + "_min"]
        elif value is None:
            checks[k] = k == "field_mean_area_relative_change" and p == r == 0
        else:
            checks[k] = value <= limits[k + "_max"]
    return {"values": data, "checks": checks, "nuclei": stats}


def evaluate(campaign, release):
    import onnx
    import onnxruntime as ort
    from score_stardist_features import PUBLIC_HEADS, sessions
    from stardist_training_precision import nearest
    from radiation_edge_ai.mnfinder_screen import STAR_FILES

    plan = v4.protocol()
    graph, inputs, rows, peaks, _, desc = v4.training(campaign, plan)
    q = policy()["quantized"]
    path = release / "stardist-fluo/thresholds.json"
    require(sha(path) == STAR_FILES["thresholds.json"], "Different decoder thresholds")
    thresholds = read(path)
    step, gain = aligned_grid(peaks)
    name = plan["target"] + ":0"
    original, tapped = sessions(graph, [{"source_tensor": name}])
    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    suffix = onnx.utils.Extractor(model).extract_model([name], list(PUBLIC_HEADS))
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 2
    payload = suffix.SerializeToString()
    downstream = ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    require([i.name for i in downstream.get_inputs()] == [name], "Unexpected graph cut")
    fields = []
    observed = np.zeros(32)
    for row in rows:
        raw = load_tensor(inputs, row)
        x, _ = nearest(raw, desc)
        feed = {desc["name"]: x}
        (feature,) = tapped.run([name], feed)
        require(feature.shape == (1, 32, 320, 320), "Unexpected boundary")
        observed = np.maximum(observed, feature.max(axis=(0, 2, 3)))
        control = downstream.run(list(PUBLIC_HEADS), {name: feature})
        baseline = original.run(list(PUBLIC_HEADS), feed)
        require(
            all(a.tobytes() == b.tobytes() for a, b in zip(control, baseline)),
            "Graph cut changed outputs",
        )
        actual = downstream.run(list(PUBLIC_HEADS), {name: project(feature, step, gain)})
        expected = original.run(list(PUBLIC_HEADS), {desc["name"]: raw})
        fields.append(
            {
                "id": row["id"],
                "input_sha256": row["input_sha256"],
                "source_group": row["source_group"],
                **measure(actual, expected, thresholds, q),
            }
        )
    require(np.array_equal(peaks, observed), "Training maxima changed")
    p, r, tp = (sum(f["nuclei"][k] for f in fields) for k in ("predicted", "reference", "tp"))
    require(r > 0, "No reference instances")
    relative = abs(p - r) / r
    f1 = 2 * tp / (p + r)
    return {
        "phase": "training_only_shared_step_sensitivity",
        "description": "Projected input plus one ideal rounded feature vs unprojected source FP32",
        "training_screen_passed": (
            all(all(f["checks"].values()) for f in fields)
            and relative <= q["pooled_count_relative_error_max"]
            and f1 >= q["pooled_instance_f1_iou50_min"]
        ),
        "input_manifest_sha256": plan["inputs_sha256"],
        "split_audit_sha256": plan["split_audit_sha256"],
        "graph_sha256": sha(graph),
        "suffix_sha256": hashlib.sha256(payload).hexdigest(),
        "policy_sha256": plan["engineering_policy_sha256"],
        "thresholds_sha256": sha(path),
        "script_sha256": sha(Path(__file__)),
        "onnxruntime": ort.__version__,
        "step": step,
        "gain_exponents": gain.tolist(),
        "peaks": peaks.tolist(),
        "unmodified_cut_bitwise": True,
        "fields": fields,
        "pooled": {
            "prediction": p,
            "reference": r,
            "matched": tp,
            "relative_count_error": relative,
            "f1": f1,
        },
        "physical_execution": False,
        "bie_inference": False,
        "qualified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "release", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh receipt")
    result = evaluate(args.campaign, args.release)
    write(args.output, result)
    print(result["training_screen_passed"], result["pooled"])
    raise SystemExit(0 if result["training_screen_passed"] else 1)
