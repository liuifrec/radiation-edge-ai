"""Prepare a train-only StarDist calibration and score the default BIE against frozen FP32 outputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
GRAPH = "206a7e4ca94a1ed71fd7c47820e82b1475326ed93c0eef913deba000f8556ec4"
PARITY = "d923eb4706e491bfc9aa453ed05e5de73cd1dfb1de1b4ed8393b55518c01b3e0"
SOURCES = "682bfcafb287b2b91379b722dacbbdc46fb6c7431bd192018b9a574952bca731"
ORIGINAL_PARITY = "02fd233f4f6259c3172f4c40b163f7e9db4b83d346f5a710d8ff96b55b31340a"
POLICY_HASH = "641fd146e61c7c402712fbcbfabef001b021bbd3a0e5918efc6d1e80910da9f0"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def policy():
    path = Path(__file__).resolve().parents[2] / "docs/STARDIST_ENGINEERING_V1.json"
    expect(
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == POLICY_HASH,
        "Wrong numerical acceptance policy",
    )
    return read(path)


def placement(folder):
    result, vendor = read(folder / "screen.json"), read(folder / "vendor.json")
    expect(
        result["stage"] == "KL720 IP screen"
        and result["image"] == IMAGE
        and result["returncode"] == 0
        and result["onnx_sha256"] == GRAPH
        and result["export_receipt_sha256"] == PARITY
        and result["artifacts"]["vendor.json"] == sha(folder / "vendor.json")
        and vendor["support_status"] == "supported"
        and vendor["positive_evidence"]
        and vendor["cpu_partition_sources"]
        and not vendor["cpu_nodes"],
        "The fixed-repeat graph lacks a qualifying fresh all-neural placement report",
    )
    return sha(folder / "screen.json")


def append_tensor(out, rows, name, key, group, source_digest, x):
    expect(
        x.shape == (1, 1, 320, 320) and x.dtype == np.float32 and np.isfinite(x).all(),
        "Invalid normalized 320x320 input",
    )
    leaf = name + ".npy"
    np.save(out / leaf, x, allow_pickle=False)
    rows.append(
        {
            "id": key,
            "source_group": group,
            "source_sha256": source_digest,
            "input": leaf,
            "input_sha256": sha(out / leaf),
        }
    )


def prepare(args):
    from csbdeep.utils import normalize
    from tifffile import imread

    receipt = placement(args.placement)
    expect(sha(args.training / "source.json") == SOURCES, "Wrong frozen training-source inventory")
    expect(sha(args.parent / "parity.json") == ORIGINAL_PARITY, "Wrong registered FP32 readout")
    declared = policy()
    sources = read(args.training / "source.json")
    heldout = read(args.parent / "parity.json")["fields"]
    groups = declared["calibration"]["acquisitions"]
    members = sources["members"]
    expect(
        len(members) == 14 and {m["source_group"] for m in members} == set(groups),
        "Wrong training membership",
    )
    expect(
        not ({m["source_group"] for m in members} & {m["source_group"] for m in heldout}),
        "Engineering acquisition leakage",
    )
    hashes = [m["sha256"] for m in members] + [m["source_sha256"] for m in heldout]
    expect(len(set(hashes)) == len(hashes), "Duplicate source field or test image in calibration")
    args.output.mkdir(parents=True, exist_ok=False)
    train, test = [], []
    for i, m in enumerate(members):
        path = args.training / m["file"]
        expect(sha(path) == m["sha256"], "Training image changed")
        image = imread(path)
        expect(
            image.ndim == 2 and min(image.shape) >= 320, "Training field requires a 2D DNA channel"
        )
        y, x = ((s - 320) // 2 for s in image.shape)
        value = normalize(image[y : y + 320, x : x + 320], 1, 99.8)[None, None]
        append_tensor(
            args.output, train, f"train-{i:02}", m["file"], m["source_group"], m["sha256"], value
        )
        train[-1].update(
            origin_yx=[y, x], full_shape=list(image.shape), git_blob_sha1=m["git_blob_sha1"]
        )
    for i, r in enumerate(heldout):
        path = args.parent / r["witness"]
        expect(sha(path) == r["witness_sha256"], "Readout witness changed")
        with np.load(path, allow_pickle=False) as data:
            append_tensor(
                args.output,
                test,
                f"readout-{i:02}",
                r["field"],
                r["source_group"],
                r["source_sha256"],
                data["input"],
            )
    write(
        args.output / "inputs.json",
        {
            "variant": "stardist-versatile-fluo-320-fixed-repeat-v1",
            "graph_sha256": GRAPH,
            "placement_sha256": receipt,
            "policy_sha256": POLICY_HASH,
            "sources_sha256": SOURCES,
            "readout_parity_sha256": ORIGINAL_PARITY,
            "calibration": train,
            "readout": test,
        },
    )


def load_tensor(root, item):
    path = root / item["input"]
    expect(
        root.resolve() in path.resolve().parents and sha(path) == item["input_sha256"],
        "Prepared input changed",
    )
    x = np.load(str(path), allow_pickle=False)
    expect(
        x.shape == (1, 1, 320, 320) and x.dtype == np.float32 and np.isfinite(x).all(),
        "Invalid network input",
    )
    return x


def prepared(root, identity):
    path = root / "inputs.json"
    expect(sha(path) == identity, "Different input receipt")
    gate = read(path)
    expect(
        gate["sources_sha256"] == SOURCES
        and gate["readout_parity_sha256"] == ORIGINAL_PARITY
        and gate["policy_sha256"] == POLICY_HASH
        and len(gate["calibration"]) == 14
        and len(gate["readout"]) == 16,
        "Different training or readout membership",
    )
    return gate


def generate(inputs_digest):
    import ktc
    import onnx

    out, inputs = Path("/evidence"), Path("/inputs")
    gate = prepared(inputs, inputs_digest)
    expect(sha(Path("/model/optimized.onnx")) == GRAPH, "Different model")
    report = {
        "status": "started",
        "graph_sha256": GRAPH,
        "inputs_sha256": inputs_digest,
        "placement_sha256": gate["placement_sha256"],
    }
    try:
        calibration = [load_tensor(inputs, r) for r in gate["calibration"]]
        model = ktc.ModelConfig(32804, "0001", "720", onnx_model=onnx.load("/model/optimized.onnx"))
        produced = model.analysis(
            {"fluorescence": calibration}, threads=2, output_dir=str(out / "kneron_flow")
        )
        expect(produced and Path(produced).is_file(), "Vendor analysis did not produce a BIE")
        bie = out / "stardist_fixed_repeat.bie"
        shutil.copyfile(str(produced), str(bie))
        report.update(status="bie_generated", bie_sha256=sha(bie))
    except (Exception, SystemExit) as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        write(out / "worker.json", report)


def field_readout(inputs_digest, bie_digest, begin, end):
    import ktc

    out, inputs, bie = Path("/evidence"), Path("/inputs"), Path("/model/stardist_fixed_repeat.bie")
    gate = prepared(inputs, inputs_digest)
    expect(
        sha(bie) == bie_digest and 0 <= begin < end <= len(gate["readout"]),
        "Different BIE or field range",
    )
    for index in range(begin, end):
        row = gate["readout"][index]
        witness = out / f"field-{index:02d}.json"
        key = {
            "id": row["id"],
            "input_sha256": row["input_sha256"],
            "bie_sha256": bie_digest,
            "index": index,
        }
        if witness.exists():
            done = read(witness)
            expect(
                all(done[k] == v for k, v in key.items())
                and set(done["heads"]) == {"probability", "distance"}
                and all(
                    sha(out / meta["file"]) == meta["sha256"] for meta in done["heads"].values()
                ),
                "Completed field changed",
            )
            continue
        x = load_tensor(inputs, row)
        attempt = out / f"field-{index:02d}-{uuid.uuid4().hex[:12]}"
        attempt.mkdir()
        heads = ktc.kneron_inference(
            [x], input_names=["fluorescence"], bie_file=str(bie), platform=720, data_type="float"
        )
        raw = []
        for j, h in enumerate(heads):
            h = np.asarray(h)
            path = attempt / f"raw-{j}.npy"
            np.save(str(path), h, allow_pickle=False)
            raw.append(
                {
                    "file": path.relative_to(out).as_posix(),
                    "sha256": sha(path),
                    "shape": list(h.shape),
                    "dtype": str(h.dtype),
                }
            )
        write(attempt / "raw.json", {**key, "heads": raw})
        by_size = {np.asarray(h).size: np.asarray(h) for h in heads}
        expect(
            len(heads) == 2 and set(by_size) == {160 * 160, 32 * 160 * 160},
            "Unexpected raw BIE heads",
        )
        verified = {}
        for name, channels in (("probability", 1), ("distance", 32)):
            a = by_size[channels * 160 * 160]
            if a.shape == (channels, 160, 160):
                a = a[None]
            expect(
                a.shape == (1, channels, 160, 160)
                and a.dtype == np.float32
                and np.isfinite(a).all(),
                "Unexpected BIE " + name + " shape or type: " + repr((a.shape, str(a.dtype))),
            )
            path = attempt / (name + ".npy")
            np.save(str(path), a, allow_pickle=False)
            verified[name] = {"file": path.relative_to(out).as_posix(), "sha256": sha(path)}
        tmp = attempt / "completed.json"
        write(tmp, {**key, "heads": verified, "raw": raw})
        os.replace(str(tmp), str(witness))
        print(f"{index + 1}/16 {row['id']}", flush=True)


def vendor_run(model, inputs, output, work, worker_args, budget):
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
        "-v",
        f"{model.resolve()}:/model:ro",
        "-v",
        f"{inputs.resolve()}:/inputs:ro",
        "-v",
        f"{Path(__file__).resolve()}:/pilot.py:ro",
        "-v",
        f"{output.resolve()}:/evidence",
        "-w",
        "/evidence/" + work.relative_to(output).as_posix(),
        "--entrypoint",
        "/usr/bin/timeout",
        IMAGE,
        "-k",
        "10",
        str(budget),
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        "/pilot.py",
        *worker_args,
    ]
    with (work / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    write(
        work / "launch.json",
        {"command": cmd, "returncode": code, "log_sha256": sha(work / "vendor.log")},
    )
    return code


def quantize(args):
    binding = placement(args.placement)
    expect(sha(args.model / "optimized.onnx") == GRAPH, "Wrong optimized graph")
    digest = sha(args.inputs / "inputs.json")
    expect(
        prepared(args.inputs, digest)["placement_sha256"] == binding,
        "Wrong preparation/placement binding",
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    work = out / "work"
    work.mkdir()
    return vendor_run(args.model, args.inputs, out, work, ["--generate", digest], 1200)


def readout(args):
    bie_result = read(args.bie / "worker.json")
    digest = sha(args.inputs / "inputs.json")
    bie_sha = sha(args.bie / "stardist_fixed_repeat.bie")
    expect(
        read(args.bie / "work/launch.json")["returncode"] == 0
        and bie_result["status"] == "bie_generated"
        and bie_result["inputs_sha256"] == digest
        and bie_result["graph_sha256"] == GRAPH
        and bie_result["bie_sha256"] == bie_sha,
        "Incomplete or changed BIE",
    )
    prepared(args.inputs, digest)
    out = args.output.resolve()
    ident = {
        "inputs_sha256": digest,
        "graph_sha256": GRAPH,
        "bie_sha256": bie_sha,
        "readout_parity_sha256": ORIGINAL_PARITY,
    }
    if args.resume:
        expect(
            read(out / "readout.json") == ident,
            "Readout directory belongs to a different BIE or panel",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "readout.json", ident)
    expect(0 <= args.start < args.stop <= 16, "Expected zero-based [start,stop) in 0..16")
    work = out / ("job-" + uuid.uuid4().hex[:12])
    work.mkdir()
    return vendor_run(
        args.bie,
        args.inputs,
        out,
        work,
        ["--readout", digest, bie_sha, str(args.start), str(args.stop)],
        1800,
    )


def score_bie(args):
    from stardist_fixed_repeat import reconstruct

    from radiation_edge_ai.mndino_demo import score
    from radiation_edge_ai.mnfinder_screen import STAR_FILES

    expect(sha(args.parent / "parity.json") == ORIGINAL_PARITY, "Wrong FP32 witness set")
    thresh = args.root / "stardist-fluo/thresholds.json"
    expect(sha(thresh) == STAR_FILES["thresholds.json"], "Wrong native NMS thresholds")
    thresholds = read(thresh)
    ref = read(args.parent / "parity.json")
    result = read(args.bie / "readout.json")
    expect(
        result["graph_sha256"] == GRAPH and result["readout_parity_sha256"] == ORIGINAL_PARITY,
        "Wrong readout model or source",
    )
    result["rows"] = [read(args.bie / f"field-{i:02d}.json") for i in range(16)]
    expect(
        all(
            r["index"] == i and r["bie_sha256"] == result["bie_sha256"]
            for i, r in enumerate(result["rows"])
        ),
        "Wrong readout ordering or BIE",
    )
    q = policy()["quantized"]
    output = []
    tp = pred = reference = 0
    for item, earlier in zip(result["rows"], ref["fields"]):
        expect(item["id"] == earlier["field"], "Readout identity mismatch")
        path = args.parent / earlier["witness"]
        expect(sha(path) == earlier["witness_sha256"], "Changed native output")
        actual = []
        for h in ("probability", "distance"):
            artifact = item["heads"][h]
            filename = args.bie / artifact["file"]
            expect(sha(filename) == artifact["sha256"], "Changed BIE head")
            actual.append(np.load(filename, allow_pickle=False))
        with np.load(path, allow_pickle=False) as data:
            delta = [
                np.abs(a.astype(np.float64) - data[h])
                for a, h in zip(actual, ("probability", "distance"))
            ]
            original = reconstruct([data["probability"], data["distance"]], thresholds)
        mask = reconstruct(actual, thresholds)
        stats = score(mask, original)
        p, r = stats["predicted"], stats["reference"]
        area = float(np.count_nonzero(mask) / p) if p else 0
        ref_area = float(np.count_nonzero(original) / r) if r else 0
        rel = abs(area - ref_area) / ref_area if ref_area else None
        metrics = {
            "probability_mae": float(delta[0].mean()),
            "probability_max_abs": float(delta[0].max()),
            "radial_mae_px": float(delta[1].mean()),
            "radial_p95_abs_px": float(np.quantile(delta[1], 0.95)),
            "field_count_abs_error": abs(p - r),
            "field_foreground_dice": stats["dice"],
            "field_mean_area_relative_change": rel,
        }
        checks = {
            k: metrics[k] <= q[k + "_max"]
            for k in (
                "probability_mae",
                "probability_max_abs",
                "radial_mae_px",
                "radial_p95_abs_px",
                "field_count_abs_error",
            )
        }
        checks["field_foreground_dice"] = (
            stats["dice"] is None or stats["dice"] >= q["field_foreground_dice_min"]
        )
        checks["field_mean_area_relative_change"] = (
            rel <= q["field_mean_area_relative_change_max"] if rel is not None else p == 0
        )
        tp += stats["tp"]
        pred += p
        reference += r
        output.append({"field": item["id"], "nuclei": stats, "metrics": metrics, "checks": checks})
    pooled_count = abs(pred - reference) / reference
    f1 = 2 * tp / (pred + reference)
    passed = (
        all(all(row["checks"].values()) for row in output)
        and pooled_count <= q["pooled_count_relative_error_max"]
        and f1 >= q["pooled_instance_f1_iou50_min"]
    )
    write(
        args.output,
        {
            "passed": passed,
            "bie_sha256": result["bie_sha256"],
            "native_fields": len(output),
            "fields": output,
            "pooled_nuclei": {
                "predicted": pred,
                "reference": reference,
                "matched_iou50": tp,
                "f1": f1,
                "relative_count_error": pooled_count,
            },
            "policy_sha256": POLICY_HASH,
            "readout_sha256": sha(args.bie / "readout.json"),
        },
    )
    return 0 if passed else 2


if __name__ == "__main__":
    if sys.argv[1:2] == ["--generate"]:
        generate(sys.argv[2])
        sys.exit(0)
    if sys.argv[1:2] == ["--readout"]:
        field_readout(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="phase", required=True)
    for name, params in (
        ("prepare", ("placement", "training", "parent", "output")),
        ("quantize", ("placement", "model", "inputs", "output")),
        ("readout", ("bie", "inputs", "output")),
        ("score", ("root", "parent", "bie", "output")),
    ):
        sub = stages.add_parser(name)
        for p in params:
            sub.add_argument(p, type=Path)
        if name == "readout":
            sub.add_argument("--start", type=int, default=0)
            sub.add_argument("--stop", type=int, default=16)
            sub.add_argument("--resume", action="store_true")
    arg = parser.parse_args()
    if arg.phase == "prepare":
        prepare(arg)
    elif arg.phase == "quantize":
        sys.exit(quantize(arg))
    elif arg.phase == "readout":
        sys.exit(readout(arg))
    else:
        sys.exit(score_bie(arg))
