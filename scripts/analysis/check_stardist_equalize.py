"""Audit the v4 StarDist BIE descriptors against clean training inputs without running the BIE."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import stardist_equalize_ptq as ptq
import stardist_stem_equalize as v4
from stardist_bie import read, sha, write
from stardist_internal_features import META
from stardist_stem_equalize import require


def compare_nodes(before, after, target):
    """Keep calibration statistics distinct from changes to actual arithmetic."""
    require(set(before) == set(after), "Different native graph nodes")
    stem = {v4.STEM, v4.CONSUMER}
    local = stem | {n for n, row in before.items() if stem.intersection(row["input_node_name"])}
    require(
        before[target]["input_node_name"] == [v4.STEM]
        and before[v4.CONSUMER]["input_node_name"] == [target],
        "Unexpected stem topology",
    )
    changed, review = [], []
    for name in sorted(before):
        old, new = before[name], after[name]
        for key in sorted(old.keys() | new.keys()):
            if key in old and key in new and old[key] == new[key]:
                continue
            if key.startswith(
                ("input_min_val_", "input_max_val_", "output_min_val_", "output_max_val_")
            ):
                continue
            changed.append([name, key])
            if name not in local or key in ("input_node_name", "cpu_mode") or "bitwidth" in key:
                review.append([name, key])
    return {"local_nodes": sorted(local), "changes": changed, "review": review}


def training_range(record, expected, observations):
    scale, radix = [
        np.asarray(record[k], dtype=np.float64) for k in ("output_scale", "output_datapath_radix")
    ]
    require(
        record["output_datapath_bitwidth"] == [8]
        and scale.shape == radix.shape == (1, 32)
        and np.isfinite(scale).all()
        and (scale > 0).all()
        and np.isfinite(radix).all()
        and (radix == np.floor(radix)).all(),
        "Invalid first-ReLU INT8 descriptor",
    )
    upper = (127 * np.exp2(-radix) / scale).reshape(32)
    require(np.isfinite(upper).all() and (upper > 0).all(), "Invalid signed range")
    peaks = np.zeros(32)
    counts = np.zeros(32, dtype=np.int64)
    fields = []
    for field, values in observations:
        require(
            values.shape == (1, 32, 320, 320)
            and values.dtype == np.float32
            and np.isfinite(values).all()
            and (values >= 0).all(),
            "Invalid projected feature",
        )
        high = values.max(axis=(0, 2, 3))
        beyond = (values > upper[None, :, None, None]).sum(axis=(0, 2, 3))
        peaks = np.maximum(peaks, high)
        counts += beyond
        fields.append({"id": field, "maxima": high.tolist(), "above_range": int(beyond.sum())})
    require(
        len({f["id"] for f in fields}) == len(fields) == 12, "Expected 12 unique training fields"
    )
    return {
        "fields": fields,
        "maxima": peaks.tolist(),
        "predicted_maxima_match": np.array_equal(expected, peaks),
        "upper": upper.tolist(),
        "radix": radix[0].tolist(),
        "scale": scale[0].tolist(),
        "outside_channels": np.flatnonzero(peaks > upper).tolist(),
        "above_range_by_channel": counts.tolist(),
        "above_range": int(counts.sum()),
        "values": len(fields) * 32 * 320 * 320,
    }


def projected(graph, target, inputs, rows, descriptor):
    from score_stardist_features import sessions
    from stardist_bie import load_tensor
    from stardist_training_precision import nearest

    name = target + ":0"
    _, tapped = sessions(graph, [{"source_tensor": name}])
    for row in rows:
        x, _ = nearest(load_tensor(inputs, row), descriptor)
        (values,) = tapped.run([name], {descriptor["name"]: x})
        yield row["id"], values


def generation(root, inputs, rows, plan):
    out = root / "stem-v4-bie"
    args = SimpleNamespace(
        source=root / "stem-v4",
        placement=root / "stem-v4-place",
        parity=root / "stem-v4-fp32/parity.json",
        parity_sha256=ptq.PARITY,
        inputs=inputs,
        output=out,
    )
    require(
        ptq.admit(args.source, args.placement, args.parity, inputs, ptq.PARITY) == rows,
        "Changed calibration membership",
    )
    return verified_artifacts(args, rows, plan, ptq, v4.POLICY, {})


def verified_artifacts(args, rows, plan, driver, protocol_sha, extra):
    out = args.output
    launch = read(out / "work/launch.json")
    worker = read(out / "worker.json")
    require(
        launch["command"] == driver.command(args, rows)
        and launch["physical_execution"] is False
        and launch["returncode"] == 0
        and launch["worker_sha256"] == sha(out / "worker.json"),
        "Generation command or receipt mismatch",
    )
    report = out / "kneron_flow/model_fx_report.json"
    actual = read(report)["kdp720/bie"]
    files = {
        "bie": out / driver.BIE,
        "precision_report": report,
        "radix": out / "metadata/radix.json",
        "shape": out / "metadata/SnrShapeInfo.json",
        "script": Path(driver.__file__),
    }
    expected = {
        "candidate": plan["id"],
        "model_id": plan["model_id"],
        "model_version": plan["version"],
        "protocol_sha256": protocol_sha,
        "policy_sha256": plan["engineering_policy_sha256"],
        "image": plan["image"],
        "training_sha256": driver.TRAINING,
        "placement_sha256": driver.PLACEMENT,
        "parity_sha256": driver.PARITY,
        "inputs_sha256": plan["inputs_sha256"],
        "split_audit_sha256": plan["split_audit_sha256"],
        "graph_sha256": driver.GRAPH,
        "calibration": rows,
        "physical_execution": False,
        "inference": False,
        "status": "bie_generated",
    }
    expected.update(extra)
    expected.update({k + "_sha256": sha(f) for k, f in files.items()})
    require(
        worker == expected
        and Path(actual).name == actual
        and sha(report.parent / actual) == worker["bie_sha256"],
        "Generated artifacts differ from admitted analysis",
    )
    return files, {k: v for k, v in expected.items() if k.endswith("_sha256")}


def audit(campaign, root):
    plan = v4.protocol()
    details = v4.training(campaign, plan)
    _, inputs, rows, *_ = details
    files, provenance = generation(root, inputs, rows, plan)
    return assess(campaign, root / "stem-v4/optimized.onnx", plan, details, files, provenance)


def assess(campaign, graph, plan, details, files, provenance):
    from check_stardist_range_pilot import io_info

    _, inputs, rows, peaks, shift, descriptor = details
    generation_dir = files["bie"].parent
    base = campaign / "stardist_clean12_internal_metadata_01"
    require(all(sha(base / k) == val for k, val in META.items()), "Prior native metadata changed")
    parent = campaign / "stardist_clean12_int8_01/stardist_fixed_repeat.bie"
    target = plan["target"]
    emitted = read(files["radix"])
    changes = compare_nodes(read(base / "radix.json"), emitted, target)
    observations = projected(graph, target, inputs, rows, descriptor)
    span = training_range(emitted[target], np.ldexp(peaks, -shift), observations)
    report = read(files["precision_report"])
    widths = {
        k: report["kdp720/" + k + " bitwidth"]
        for k in ("input", "output", "weight", "datapath", "cpu")
    }
    checks = {
        "distinct_bie": provenance["bie_sha256"] != plan["ancestor_bie_sha256"],
        "ordered_io_identical": io_info(parent) == io_info(files["bie"]),
        "shape_sources_identical": read(base / "SnrShapeInfo.json") == read(files["shape"]),
        "nominal_int8": set(widths.values()) == {"int8"},
        "full_neural": report["kdp720/ip_eval/cpu_node"] == "N/A"
        and float(report["kdp720/ip_eval/fps"]) > 0,
        "only_local_changes": not changes["review"],
        "peaks_as_predicted": span["predicted_maxima_match"],
        "all_peaks_in_range": not span["outside_channels"] and span["above_range"] == 0,
    }
    return {
        "candidate": plan["id"],
        "phase": "descriptor",
        "passed": all(checks.values()),
        "checks": checks,
        "widths": widths,
        "changes": changes,
        "training_range": span,
        "provenance": provenance,
        "checker_sha256": sha(Path(__file__)),
        "worker_sha256": sha(generation_dir / "worker.json"),
        "launch_sha256": sha(generation_dir / "work/launch.json"),
        "physical_execution": False,
        "bie_inference": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.campaign, args.root)
    write(args.output, result)
    print(result["checks"])
    raise SystemExit(0 if result["passed"] else 1)
