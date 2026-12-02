"""Score a completed int8 deepBlink BIE against the prospectively registered engineering gates."""
import argparse
import json
from pathlib import Path

import numpy as np

from deepblink_smfish_bie import POLICY, inputs, read, sha
from screen_deepblink_foci import matched


def points(matrix):
    row, col = np.nonzero(matrix[...,0] > .5)
    return 4 * (np.stack((row, col), axis=1) + matrix[row, col, 1:])


def score(inputs_dir, run, expected_digest):
    receipt, policy = inputs(inputs_dir, expected_digest, POLICY)
    gate = policy["bie"]
    launch = read(run / "launch.json")
    completed = read(run / "worker.json")
    if (launch["returncode"] != 0 or launch["worker_sha256"] != sha(run / "worker.json")
            or completed["inputs_sha256"] != expected_digest or completed["status"] != "complete"
            or completed["graph_sha256"] != policy["optimized_sha256"] or completed["physical_execution"]
            or completed["bie_sha256"] != sha(run / "fixed_pooling_int8.bie")):
        raise ValueError("Unbound or incomplete BIE measurement")
    fx_report = run / "kneron_flow/model_fx_report.json"
    actual_precision = read(fx_report)
    if (any(actual_precision["kdp720/" + key + " bitwidth"] != "int8"
            for key in ("input", "output", "cpu", "datapath", "weight"))
            or actual_precision["kdp720/ip_eval/cpu_node"] != "N/A"
            or actual_precision["kdp720/bie"] != "input.kdp720.scaled.bie"
            or sha(fx_report.parent / "input.kdp720.scaled.bie") != completed["bie_sha256"]):
        raise ValueError("Different vendor precision, placement or BIE payload")
    fields = receipt["engineering"] + receipt["radiation"]
    if [row["id"] for row in completed["rows"]] != [f["id"] for f in fields]:
        raise ValueError("Changed engineering membership")
    rows = []
    for field, result in zip(fields, completed["rows"]):
        key = field["id"]
        reference_file = inputs_dir / (key + "_reference.npz")
        if (sha(reference_file) != field["native_sha256"] or field["input_sha256"] != result["input_sha256"]
                or any(sha(run / (key+"_"+tag+".npy")) != result[tag+"_sha256"] for tag in ("float","fixed"))):
            raise ValueError("Unbound raw or reference field: " + key)
        with np.load(reference_file, allow_pickle=False) as saved:
            reference, annotations = saved["native"], saved["annotations"]
        value = np.load(run / (key + "_float.npy"), allow_pickle=False)
        fixed = np.load(run / (key + "_fixed.npy"), allow_pickle=False)
        if (value.shape != (1,64,64,3) or fixed.shape != value.shape or reference.shape != value.shape[1:]
                or value.dtype != np.float32 or fixed.dtype != np.int32 or not np.isfinite(value).all()
                or not np.isfinite(reference).all()):
            raise ValueError(f"Invalid BIE dense heads {value.shape}, {fixed.shape} for {key}")
        value, fixed = value[0], fixed[0]
        diff = np.abs(value.astype(np.float64) - reference)
        means, maxima = diff.mean(axis=(0,1)), diff.max(axis=(0,1))
        native_points, bie_points = points(reference), points(value)
        n, b = len(native_points), len(bie_points)
        rows.append({"id": key, "channel_mae": means.tolist(), "channel_max_abs": maxima.tolist(),
            "native_count": n, "bie_count": b, "count_change": b-n,
            "native_to_bie_matched": matched(native_points, bie_points, gate["matching_radius_px"]),
            "n_annotations": len(annotations),
            "native_annotation_tp": matched(annotations, native_points, gate["annotation_matching_radius_px"]),
            "bie_annotation_tp": matched(annotations, bie_points, gate["annotation_matching_radius_px"]),
            "simulator_fixed_code_range": [int(fixed.min()), int(fixed.max())],
            "numeric_pass": bool(means[0] <= gate["probability_mae"] and maxima[0] <= gate["probability_max_abs"]
                                 and max(means[1:]) <= gate["each_offset_mae"] and max(maxima[1:]) <= gate["each_offset_max_abs"]),
        })
    panel = rows[:len(receipt["engineering"])]
    native_count = sum(r["native_count"] for r in panel)
    bie_count = sum(r["bie_count"] for r in panel)
    positive = sum(r["n_annotations"] for r in panel)
    match = sum(r["native_to_bie_matched"] for r in panel)
    precision = match / max(bie_count,1)
    recall = match / max(native_count,1)
    count_shift = sum(abs(r["count_change"]) for r in panel) / max(native_count,1)
    f1 = {name: 2*sum(r[name+"_annotation_tp"] for r in panel)/max(1,positive+count)
          for name,count in (("native",native_count),("bie",bie_count))}
    checks = {"per_field_numeric": all(r["numeric_pass"] for r in rows),
              "per_field_counts": all(abs(r["count_change"]) <= gate["per_image_absolute_count_change"] for r in panel),
              "pooled_counts": count_shift <= gate["pooled_absolute_count_change_fraction"],
              "point_precision": precision >= gate["min_pooled_point_precision"],
              "point_recall": recall >= gate["min_pooled_point_recall"], "positive_readout": positive > 0,
              "annotation_f1": f1["native"]-f1["bie"] <= gate["max_pooled_annotation_f1_drop"],
              "radiation_counts": [r["bie_count"] for r in rows[len(panel):]] == gate["require_original_radiation_counts"]}
    return {"passed": all(checks.values()), "checks": checks, "bie_sha256": completed["bie_sha256"],
            "inputs_sha256": expected_digest, "launch_sha256": sha(run/"launch.json"),
            "quantization_report_sha256": sha(fx_report), "rows": rows,
            "point_precision": precision, "point_recall": recall, "pooled_count_change": count_shift,
            "positive_annotations": positive, "annotation_f1": f1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "run", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--inputs-sha256", required=True)
    args = parser.parse_args()
    report = score(args.inputs, args.run, args.inputs_sha256)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    raise SystemExit(0 if report["passed"] else 2)
