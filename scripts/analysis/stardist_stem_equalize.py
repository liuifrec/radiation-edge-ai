"""Test a single dyadic StarDist stem change on clean training inputs before KL720 placement."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/STARDIST_STEM_EQUALIZE_V4.json"
POLICY = "f36942419166870efa2e5bf715cea423f120e9a99e5bdce53576067850cf261a"
STEM = "functional_1/conv2d_1/BiasAdd"
CONSUMER = "functional_1/conv2d_1_2/BiasAdd"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    raw = PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == POLICY, "Changed v4 protocol")
    return json.loads(raw)


def shifts(maxima, scale, radix):
    peak, gain, bits = [np.asarray(v, dtype=np.float64) for v in (maxima, scale, radix)]
    require(
        all(v.shape == (32,) and np.isfinite(v).all() for v in (peak, gain, bits))
        and (peak >= 0).all()
        and (gain > 0).all()
        and (bits == 9).all(),
        "Invalid clean stem calibration or ancestor descriptor",
    )
    upper = 127 / (gain * np.exp2(bits))
    result = np.ceil(np.log2(np.maximum(1.0, peak / upper)))
    require((result <= 2).all(), "Stem range exceeds the two-bit budget")
    return result.astype(np.int32)


def rescale(values, powers):
    """Reject overflow, underflow with information loss and non-finite inputs."""
    require(values.dtype == np.float32 and np.isfinite(values).all(), "Invalid Conv parameter")
    with np.errstate(over="ignore", under="ignore"):
        scaled = np.ldexp(values, powers)
        require(
            scaled.shape == values.shape
            and scaled.dtype == values.dtype
            and np.isfinite(scaled).all()
            and np.ldexp(scaled, -powers).tobytes() == values.tobytes(),
            "Non-reversible float32 scaling",
        )
    return scaled


def transform(model, shift, target):
    import onnx

    nodes = model.graph.node
    by_name = {n.name: n for n in nodes}
    first, relu, second = [by_name[name] for name in (STEM, target, CONSUMER)]
    require(
        [first.op_type, relu.op_type, second.op_type] == ["Conv", "Relu", "Conv"]
        and first.output[0] == relu.input[0]
        and relu.output[0] == second.input[0],
        "Expected the frozen Conv-ReLU-Conv path",
    )
    constants = {n.output[0]: n for n in nodes if n.op_type == "Constant"}
    changed = []
    for key, shape, powers in (
        (first.input[1], (32, 1, 3, 3), -shift[:, None, None, None]),
        (first.input[2], (32,), -shift),
        (second.input[1], (32, 32, 3, 3), shift[None, :, None, None]),
    ):
        (attribute,) = constants[key].attribute
        tensor = attribute.t
        values = onnx.numpy_helper.to_array(tensor)
        require(values.shape == shape and tensor.raw_data, "Unexpected Conv constant")
        tensor.raw_data = rescale(values, powers).tobytes()
        changed.append(key)
    for name in [*changed, first.output[0], relu.output[0]]:
        require(
            sum(list(n.input).count(name) for n in nodes) == 1
            and all(o.name != name for o in model.graph.output),
            "Shared stem tensor",
        )
    onnx.checker.check_model(model)
    return changed


def training(campaign, plan):
    from stardist_bie import policy, read

    graph = campaign / "stardist_repeat_opt_01/optimized.onnx"
    inputs = campaign / "stardist_ptq_inputs_clean12_01"
    ranges = campaign / "stardist_stem_range_v3_config_01/preparation.json"
    radix = campaign / "stardist_clean12_internal_metadata_01/radix.json"
    bie = campaign / "stardist_clean12_int8_01/stardist_fixed_repeat.bie"
    policy()
    for path, field in (
        (graph, "ancestor_optimized"),
        (ranges, "training_ranges"),
        (radix, "ancestor_radix"),
        (bie, "ancestor_bie"),
        (inputs / "inputs.json", "inputs"),
        (inputs / "split-audit.json", "split_audit"),
    ):
        require(sha(path) == plan[field + "_sha256"], f"Changed {field}")
    # Do not use prepared(), which opens the held-out arrays as well.
    rows = read(inputs / "inputs.json")["calibration"]
    original = read(ranges)
    require(
        len(rows) == 12
        and len({r["source_group"] for r in rows}) == 4
        and [r["input"] for r in rows] == [f"train-{i:02d}.npy" for i in range(12)]
        and [(r["id"], r["input_sha256"]) for r in rows]
        == [(r["id"], r["input_sha256"]) for r in original["fields"]],
        "Changed training membership",
    )
    peaks = np.max([r["max_per_channel"] for r in original["fields"]], axis=0)
    record = read(radix)[plan["target"]]
    (scale,), (bits,) = record["output_scale"], record["output_datapath_radix"]
    shift = shifts(peaks, scale, bits)
    require(shift.tolist() == original["shift_bits"], "Different calibration rule")
    with zipfile.ZipFile(bie) as archive:
        (descriptor,) = json.loads(archive.read("ioinfo.json"))["input"]
    return graph, inputs, rows, peaks, shift, descriptor


def exact(before, after):
    require(
        before.shape == after.shape
        and before.dtype == after.dtype
        and np.isfinite(before).all()
        and np.isfinite(after).all(),
        "Invalid output",
    )
    return {
        "values": before.size,
        "bitwise": before.tobytes() == after.tobytes(),
        "max_abs": float(np.max(np.abs(before.astype(np.float64) - after))),
        "source_sha256": hashlib.sha256(before.tobytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(after.tobytes()).hexdigest(),
    }


def prepare(campaign, release, out):
    plan = protocol()
    prove_training(release, out, plan, POLICY, Path(__file__), training(campaign, plan))


def prove_training(release, out, plan, policy_sha, driver, details):
    import onnx
    import onnxruntime as ort
    from check_stardist_kl720 import HEADS, decode, load_model, runtime
    from stardist_bie import load_tensor, write
    from stardist_training_precision import nearest

    parent, inputs, rows, peaks, shift, descriptor = details
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", plan)
    graph = out / "optimized.onnx"
    model = onnx.load(str(parent))
    changed = transform(model, shift, plan["target"])
    onnx.save(model, str(graph))
    require(sha(graph) != sha(parent), "No new candidate")
    receipt = {
        "protocol_sha256": policy_sha,
        "candidate": plan["id"],
        "script_sha256": sha(driver),
        "parent_sha256": sha(parent),
        "graph_sha256": sha(graph),
        "onnxruntime": ort.__version__,
        "changed_constants": changed,
        "shift_bits": shift.tolist(),
        "scaled_training_max": np.ldexp(peaks, -shift).tolist(),
        "physical_execution": False,
        "training_only": True,
        "fields": [],
        "passed": False,
    }
    try:
        detector, _ = load_model(release)
        a, names = runtime(parent)
        b, other = runtime(graph)
        require(names == other, "Output names differ")
        for row in rows:
            x = load_tensor(inputs, row)
            projected, _ = nearest(x, descriptor)
            result = {"id": row["id"], "input_sha256": row["input_sha256"]}
            for mode, tensor in (("clean", x), ("projected", projected)):
                src = a.run(names, {"fluorescence": tensor})
                dst = b.run(names, {"fluorescence": tensor})
                require(all(v.dtype == np.float32 for v in src + dst), "Non-FP32 head")
                result[mode] = {k: exact(s, t) for k, s, t in zip(HEADS, src, dst)}
                if mode == "clean":
                    result[mode]["labels"] = exact(decode(detector, src), decode(detector, dst))
            result["passed"] = all(
                v["bitwise"] for m in ("clean", "projected") for v in result[m].values()
            )
            receipt["fields"].append(result)
            print(row["id"], result["passed"], flush=True)
        receipt["passed"] = all(r["passed"] for r in receipt["fields"])
    except Exception as exc:
        receipt["error"] = repr(exc)
        raise
    finally:
        write(out / "parity.json", receipt)
    require(receipt["passed"], "Training parity failed")
    print("graph", sha(graph), "receipt", sha(out / "parity.json"), flush=True)


def admission(source, receipt_sha256):
    plan = protocol()
    receipt = source / "parity.json"
    require(sha(receipt) == receipt_sha256, "Training receipt changed")
    result = json.loads(receipt.read_bytes())
    # The original clean12 run preceded an administrative wording correction.
    # Its protocol and preparation code remain an inseparable historical pair.
    accepted = {
        (POLICY, sha(Path(__file__))),
        (
            "d37c7c45d3175f6b15b242bae664e320aa676923fc888b1fc1f03b5c36d2de71",
            "e0debae0415f770e1396b523d95b47d2149bd1da791e6477ee6829c66baaed07",
        ),
    }
    return verified_training(result, source, plan, accepted)


def verified_training(result, source, plan, accepted):
    fields = result["fields"]
    require(
        (result["protocol_sha256"], result["script_sha256"]) in accepted
        and result["candidate"] == plan["id"]
        and result["parent_sha256"] == plan["ancestor_optimized_sha256"]
        and result["graph_sha256"] == sha(source / "optimized.onnx")
        and result["training_only"] is True
        and result["passed"] is True
        and len(fields) == len({f["id"] for f in fields}) == 12
        and all(
            f["passed"] is True
            and set(f["clean"]) == {"labels", "probability", "distance"}
            and set(f["projected"]) == {"probability", "distance"}
            and all(
                v["bitwise"] and v["candidate_sha256"] == v["source_sha256"]
                for m in ("clean", "projected")
                for v in f[m].values()
            )
            for f in fields
        ),
        "Incomplete clean12 parity evidence",
    )
    return result


def place(source, output, expected):
    screen_graph(
        source,
        output,
        expected,
        protocol(),
        PROTOCOL,
        POLICY,
        Path(__file__),
        admission(source, expected),
    )


def screen_graph(source, output, expected, plan, protocol_path, policy_sha, driver, receipt):
    from stardist_bie import write

    output.mkdir(parents=True, exist_ok=False)
    (output / "work").mkdir()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "3g",
        "--memory-swap",
        "3g",
        "--env",
        "PYTHONPATH=/repo/src",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{ROOT / 'src'}:/repo/src:ro",
        "-v",
        f"{ROOT / 'scripts/analysis'}:/repo/scripts/analysis:ro",
        "-v",
        f"{protocol_path}:/repo/docs/{protocol_path.name}:ro",
        "-v",
        f"{source.resolve()}:/source:ro",
        "-v",
        f"{output.resolve()}:/evidence",
        "-w",
        "/evidence/work",
        "--entrypoint",
        "/usr/bin/timeout",
        plan["image"],
        "-k",
        "10",
        "240",
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        f"/repo/scripts/analysis/{driver.name}",
        "worker",
        expected,
    ]
    start = time.monotonic()
    with (output / "vendor.log").open("xb") as log:
        status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    metadata = output / "vendor.json"
    vendor = json.loads(metadata.read_bytes()) if metadata.is_file() else {}
    passed = bool(
        status == 0
        and vendor.get("support_status") == "supported"
        and vendor.get("positive_evidence")
        and vendor.get("cpu_partition_sources")
        and vendor.get("cpu_nodes") == []
    )
    write(
        output / "screen.json",
        {
            "stage": "KL720 IP screen",
            "image": plan["image"],
            "command": cmd,
            "candidate": plan["id"],
            "onnx_sha256": receipt["graph_sha256"],
            "export_receipt_sha256": expected,
            "protocol_sha256": policy_sha,
            "training_protocol_sha256": receipt["protocol_sha256"],
            "artifacts": {p.name: sha(p) for p in output.iterdir() if p.is_file()},
            "returncode": status,
            "elapsed_seconds": time.monotonic() - start,
            "passed": passed,
            "physical_execution": False,
        },
    )
    require(passed, "Placement requires explicit full-neural evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    for key in ("campaign", "release", "output"):
        prep.add_argument(key, type=Path)
    screen = actions.add_parser("place")
    screen.add_argument("source", type=Path)
    screen.add_argument("output", type=Path)
    screen.add_argument("receipt_sha256")
    actions.add_parser("worker").add_argument("receipt_sha256")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.campaign, args.release, args.output)
    elif args.action == "place":
        place(args.source, args.output, args.receipt_sha256)
    else:
        from screen_stardist_kl720 import worker

        admission(Path("/source"), args.receipt_sha256)
        sys.exit(worker("place", protocol()["model_id"]))
