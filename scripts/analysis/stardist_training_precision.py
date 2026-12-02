"""Localize INT8 input/output quantization effects on the 12 registered training fields."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from check_stardist_kl720 import runtime
from stardist_bie import GRAPH, expect, load_tensor, policy, prepared, read, sha, write

CLEAN_BIE = "2e4ff49dfcd3737c348e2373a953b2388a462b8e8a8f5f78dc137b66b34364f5"
INPUTS = "da918fab71b6c9a5668db46c60aa2623a06fd776a5fe77a69682d122855672af"


def nearest(value, descriptor):
    """Return the closest dequantized transport value and fraction beyond the two endpoints."""
    expect(
        value.dtype == np.float32
        and list(value.shape) == descriptor["onnx_shape"] == descriptor["shape"]
        and descriptor["bitw"] == 8
        and descriptor["ch_dim"] == 1
        and np.isfinite(value).all(),
        "Expected the authenticated signed INT8 NCHW tensor",
    )
    scales = np.asarray(descriptor["scale"], np.float64).reshape(1, -1, 1, 1)
    radix = np.asarray(descriptor["radix"], np.int32).reshape(1, -1, 1, 1)
    expect(
        scales.shape == radix.shape
        and scales.size == value.shape[1]
        and np.isfinite(scales).all()
        and (scales > 0).all(),
        "Unexpected quantization domains",
    )
    words = np.ldexp(value.astype(np.float64) * scales, radix)
    clipped = np.mean((words < -128) | (words > 127))
    decoded = np.ldexp(np.clip(np.rint(words), -128, 127).astype(np.float32), -radix)
    return (decoded / scales.astype(np.float32)).astype(np.float32), float(clipped)


def metrics(actual, reference):
    p, d = [np.abs(a.astype(np.float64) - b) for a, b in zip(actual, reference)]
    return {
        "probability_mae": float(p.mean()),
        "probability_max_abs": float(p.max()),
        "radial_mae_px": float(d.mean()),
        "radial_p95_abs_px": float(np.quantile(d, 0.95)),
    }


def run(graph, bie, inputs, readout, output):
    expect(sha(graph) == GRAPH and sha(bie) == CLEAN_BIE, "Changed clean model")
    manifest = prepared(inputs, INPUTS)
    receipt = read(readout / "readout.json")
    expect(
        receipt["role"] == "training_only_precision_diagnostic"
        and receipt["bie_sha256"] == CLEAN_BIE
        and receipt["inputs_sha256"] == INPUTS
        and receipt["graph_sha256"] == GRAPH,
        "Unbound training readout",
    )
    with zipfile.ZipFile(bie) as archive:
        expect(archive.namelist().count("ioinfo.json") == 1, "Ambiguous native I/O descriptor")
        metadata = archive.read("ioinfo.json")
    io = json.loads(metadata)
    (input_info,) = io["input"]
    head_info = sorted(io["output"], key=lambda h: h["onnx_shape"][1])
    expect(input_info["name"] == "fluorescence" and len(head_info) == 2, "Unexpected BIE endpoints")
    session, names = runtime(graph)
    expect([h["name"] for h in head_info] == names, "Graph and BIE heads differ")
    limits = policy()["quantized"]
    rows = []
    for i, field in enumerate(manifest["calibration"]):
        witness = read(readout / f"field-{i:02d}.json")
        expect(
            witness["id"] == field["id"]
            and witness["input_sha256"] == field["input_sha256"]
            and witness["index"] == i
            and witness["bie_sha256"] == CLEAN_BIE,
            "Changed training witness",
        )
        actual = []
        for name, desc in zip(("probability", "distance"), head_info):
            record = witness["heads"][name]
            path = readout / record["file"]
            expect(sha(path) == record["sha256"], "Changed actual BIE head")
            array = np.load(path, allow_pickle=False)
            expect(
                list(array.shape) == desc["shape"]
                and array.dtype == np.float32
                and np.isfinite(array).all(),
                "Invalid actual BIE head",
            )
            actual.append(array)
        x = load_tensor(inputs, field)
        raw = session.run(names, {input_info["name"]: x})
        input_q, input_clip = nearest(x, input_info)
        from_input = session.run(names, {input_info["name"]: input_q})
        from_output, out_clip = zip(*(nearest(a, d) for a, d in zip(raw, head_info)))
        both = [nearest(a, d)[0] for a, d in zip(from_input, head_info)]
        observed = {
            name: metrics(values, raw)
            for name, values in (
                ("input_boundary", from_input),
                ("output_boundary", from_output),
                ("joint_boundaries", both),
                ("default_bie", actual),
            )
        }
        rows.append(
            {
                "id": field["id"],
                "group": field["source_group"],
                "input_sha256": field["input_sha256"],
                "witness_sha256": sha(readout / f"field-{i:02d}.json"),
                "clip_fraction": dict(
                    zip(("input", "probability", "distance"), (input_clip, *out_clip))
                ),
                "metrics": observed,
                "failed": {
                    n: [k for k, v in record.items() if v > limits[k + "_max"]]
                    for n, record in observed.items()
                },
                "actual_vs_joint": metrics(actual, both),
            }
        )
    support = {}
    for side, other in (
        ("input_boundary", "output_boundary"),
        ("output_boundary", "input_boundary"),
    ):
        support[side] = {}
        for k in rows[0]["metrics"]["default_bie"]:
            groups = {
                r["group"]
                for r in rows
                if k in r["failed"]["default_bie"]
                and k in r["failed"][side]
                and k not in r["failed"][other]
            }
            support[side][k] = sorted(groups)
    write(
        output,
        {
            "scope": "12 in-sample calibration fields; training-only precision localization",
            "bie_sha256": CLEAN_BIE,
            "graph_sha256": GRAPH,
            "inputs_sha256": INPUTS,
            "ioinfo_sha256": hashlib.sha256(metadata).hexdigest(),
            "ioinfo": io,
            "training_readout_sha256": sha(readout / "readout.json"),
            "fields": rows,
            "simultaneous_failure_groups": support,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "bie", "inputs", "training_readout", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.graph, args.bie, args.inputs, args.training_readout, args.output)
