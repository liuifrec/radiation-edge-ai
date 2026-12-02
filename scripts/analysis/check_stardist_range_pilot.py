"""Check the emitted KL720 StarDist stem range before admitting a training readout."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from score_stardist_features import sessions
from stardist_bie import GRAPH, load_tensor, prepared
from stardist_internal_features import BIE, META, ensure, read, write
from stardist_training_precision import INPUTS, nearest

from radiation_edge_ai.audit_utils import sha256_file

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/STARDIST_STEM_RANGE_V3.json"
PLAN_SHA = "cfac69a42b703ec2bbb5f4a101f5d853918904a5a0b57c40488b8b75a5f86a84"
LOW_LEVEL = "e6a85ae2241d1d90fa6f060e438ed9d513ee9f62d0f2b5b1bbb42a2a554a8393"
CONFIG_SHA = "be9767690c95a46e64c1a91905a09f8edd79ed9b664cb560f3a19ace9e663791"
TARGET = "functional_1/conv2d_1/Relu"
PARAMETERS = (
    "output_datapath_bitwidth",
    "output_datapath_radix",
    "output_scale",
    "input_datapath_bitwidth",
    "input_datapath_radix",
    "input_scale",
    "weight_bitwidth",
    "weight_radix",
    "weight_scale",
    "bias_bitwidth",
    "bias_radix",
    "bias_scale",
    "cpu_mode",
)
SHIFTS = (
    "coarse_shift",
    "fine_shift",
    "total_shift",
    "pconv_shift",
    "working_input_radix",
    "working_output_radix",
    "working_input_bitwidth",
    "working_output_bitwidth",
)


def frozen_plan():
    ensure(
        hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN_SHA,
        "Pilot protocol changed",
    )
    return read(PLAN)


def io_info(path):
    with zipfile.ZipFile(path) as model:
        ensure(model.namelist().count("ioinfo.json") == 1, "Ambiguous native I/O metadata")
        return json.loads(model.read("ioinfo.json"))


def vector(record, name):
    a = np.asarray(record[name])
    ensure(
        a.shape in ((32,), (1, 32)) and np.isfinite(a).all(), "Expected 32 finite channels: " + name
    )
    return a.reshape(32)


def differences(before, after, config):
    """Allow the requested emitted output and exactly its edge into direct consumers."""
    ensure(
        set(config) == {TARGET} and set(config[TARGET]) == {"radix", "scale"},
        "Wrong configuration scope",
    )
    requested_radix = vector(config[TARGET], "radix")
    requested_scale = vector(config[TARGET], "scale")
    gates = {"nodes_identical": set(before) == set(after)}
    changes, violations, arithmetic = [], [], []
    expected = {"output_scale": requested_scale, "output_datapath_radix": requested_radix}
    gates["target_emitted"] = all(
        np.array_equal(vector(after[TARGET], k), v) for k, v in expected.items()
    )
    gates["target_changed"] = not np.array_equal(
        vector(before[TARGET], "output_datapath_radix"),
        vector(after[TARGET], "output_datapath_radix"),
    )
    consumers = []
    for node in sorted(before.keys() & after.keys()):
        a, b = before[node], after[node]
        parents = a.get("input_node_name", [])
        if parents != b.get("input_node_name", []):
            violations.append([node, "input_node_name"])
        direct = [i for i, x in enumerate(parents) if x == TARGET]
        if direct:
            consumers.append(node)
        for k in PARAMETERS:
            if a.get(k) == b.get(k):
                continue
            changes.append([node, k])
            if node == TARGET and k in expected:
                continue
            if direct and k in ("input_datapath_radix", "input_scale"):
                continue
            violations.append([node, k])
        for k, val in (("input_datapath_radix", requested_radix), ("input_scale", requested_scale)):
            if direct:
                prior = list(a[k])
                for i in direct:
                    prior[i] = val.tolist()
                if prior != b.get(k):
                    violations.append([node, k + "_direct_edge"])
        for k in SHIFTS:
            if a.get(k) != b.get(k):
                arithmetic.append([node, k])
                if node != TARGET and not direct:
                    violations.append([node, k])
    gates["unchanged_unrelated_descriptors"] = not violations
    gates["consumers_present"] = bool(consumers)
    return {
        "checks": gates,
        "direct_consumers": consumers,
        "critical_changes": changes,
        "arithmetic_changes": arithmetic,
        "unexpected_changes": violations,
    }


def training_span(graph, inputs, ancestor_info, old, config):
    """Independently derive the smallest power-of-two expansion across all 12 source fields."""
    manifest = prepared(inputs, INPUTS)
    _, tapped = sessions(graph, [{"source_tensor": TARGET + ":0"}])
    scale = vector(old, "output_scale")
    prior = vector(old, "output_datapath_radix")
    upper = 127 * np.exp2(-prior.astype(np.float64)) / scale
    maxima = np.zeros(32)
    (descriptor,) = ancestor_info["input"]
    for field in manifest["calibration"]:
        x, _ = nearest(load_tensor(inputs, field), descriptor)
        (observed,) = tapped.run([TARGET + ":0"], {descriptor["name"]: x})
        maxima = np.maximum(maxima, observed.max(axis=(0, 2, 3)))
    shift = np.ceil(np.log2(np.maximum(1.0, maxima / upper))).astype(np.int32)
    requested = config[TARGET]
    expected = np.array_equal(vector(requested, "radix"), prior - shift) and np.array_equal(
        vector(requested, "scale"), scale
    )
    return {
        "config_matches_training_rule": bool(expected),
        "source_maximum_by_channel": maxima.tolist(),
        "expected_radix": (prior - shift).tolist(),
        "expected_scale": scale.tolist(),
    }


def descriptor(graph, inputs, ancestor, ancestor_metadata, config, generation):
    plan = frozen_plan()
    ensure(
        sha256_file(graph) == GRAPH and sha256_file(ancestor) == BIE,
        "Wrong source graph or default BIE",
    )
    ensure(
        all(sha256_file(ancestor_metadata / k) == v for k, v in META.items()),
        "Wrong default native metadata",
    )
    ensure(sha256_file(config) == CONFIG_SHA, "Supplied stem range constraint changed")
    cfg = read(config)
    base_shape = read(ancestor_metadata / "SnrShapeInfo.json")
    base_radix = read(ancestor_metadata / "radix.json")
    old_io = io_info(ancestor)
    span = training_span(graph, inputs, old_io, base_radix[TARGET], cfg)
    result = {
        "schema": "stardist_named_range_descriptor_v1",
        "passed": False,
        "plan_sha256": PLAN_SHA,
        "candidate": plan["id"],
        "config_sha256": sha256_file(config),
        "ancestor_bie_sha256": BIE,
        "inputs_sha256": INPUTS,
        "graph_sha256": GRAPH,
        "training_span": span,
    }
    launchpath = generation / "launch.json"
    if not launchpath.is_file():
        launchpath = generation / "work/launch.json"
    launch = read(launchpath)
    result["launch_sha256"] = sha256_file(launchpath)
    if launch["returncode"] != 0:
        result["reason"] = "Vendor generation failed"
        result["returncode"] = launch["returncode"]
        return result
    ensure(
        sha256_file(generation / "config.json") == CONFIG_SHA,
        "Generated pilot used a different config",
    )
    w = read(generation / "worker.json")
    fpath = generation / "kneron_flow/model_fx_report.json"
    report = read(fpath)
    bie = generation / "stardist_stem_range.bie"
    actual = sha256_file(bie)
    artifact = report["kdp720/bie"]
    ensure(
        Path(artifact).name == artifact and sha256_file(fpath.parent / artifact) == actual,
        "Returned BIE mismatch",
    )
    ensure(
        w["candidate"] == plan["id"]
        and w["status"] == "bie_generated"
        and w["model_version"] == "0003"
        and w["bie_sha256"] == actual
        and w["inputs_sha256"] == INPUTS
        and w["graph_sha256"] == GRAPH
        and w["config_sha256"] == sha256_file(config)
        and w["precision_report_sha256"] == sha256_file(fpath)
        and w["sdk_sha256"] == LOW_LEVEL,
        "Pilot generation provenance mismatch",
    )
    native = generation / "metadata"
    shape = read(native / "SnrShapeInfo.json")
    radix = read(native / "radix.json")
    result.update(differences(base_radix, radix, cfg))
    widths = {
        k: report["kdp720/" + k + " bitwidth"]
        for k in ("input", "output", "weight", "datapath", "cpu")
    }
    result["checks"].update(
        distinct_bie=actual != BIE,
        source_training_range=span["config_matches_training_rule"],
        ordered_io_identical=old_io == io_info(bie),
        all_feature_shapes_and_sources_identical=shape == base_shape,
        nominal_int8=set(widths.values()) == {"int8"},
        explicit_all_neural_placement=report["kdp720/ip_eval/cpu_node"] == "N/A"
        and float(report["kdp720/ip_eval/fps"]) > 0,
    )
    result.update(
        passed=all(result["checks"].values()),
        bie_sha256=actual,
        precision_report_sha256=sha256_file(fpath),
        actual_precision=widths,
        worker_sha256=sha256_file(generation / "worker.json"),
        emitted_radix_sha256=sha256_file(native / "radix.json"),
        emitted_shapes_sha256=sha256_file(native / "SnrShapeInfo.json"),
        actual_target_radix=vector(radix[TARGET], "output_datapath_radix").tolist(),
        actual_target_scale=vector(radix[TARGET], "output_scale").tolist(),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["descriptor"])
    for key in (
        "graph",
        "inputs",
        "ancestor",
        "ancestor_metadata",
        "config",
        "generation",
        "output",
    ):
        parser.add_argument(key, type=Path)
    args = vars(parser.parse_args())
    args.pop("stage")
    output = args.pop("output")
    result = descriptor(**args)
    write(output, result)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
