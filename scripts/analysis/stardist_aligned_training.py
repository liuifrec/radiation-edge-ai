"""Run one descriptor-gated StarDist v5 BIE screen on the 12 calibration fields only."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import stardist_bie as bie
from stardist_bie import expect as require
from stardist_bie import load_tensor, read, sha, write

BIE = "stardist_aligned.bie"
CHECKS = {
    "distinct_bie",
    "ordered_io_identical",
    "shape_sources_identical",
    "nominal_int8",
    "full_neural",
    "only_local_changes",
    "peaks_as_predicted",
    "all_peaks_in_range",
    "shared_grid_exact",
}
HEADS = (("probability", 1), ("distance", 32))


def descriptor(args, plan):
    require(args.authorize_training, "Explicit training authorization required")
    require(sha(args.descriptor) == args.descriptor_sha256, "Wrong descriptor digest")
    gate = read(args.descriptor)
    require(
        gate["candidate"] == plan["id"]
        and gate["phase"] == "descriptor"
        and gate["passed"] is True
        and CHECKS <= gate["checks"].keys()
        and all(value is True for value in gate["checks"].values())
        and gate["physical_execution"] is False
        and gate["bie_inference"] is False,
        "Incomplete or failing descriptor",
    )
    root = args.generation
    worker, launch = root / "worker.json", root / "work/launch.json"
    require(
        sha(worker) == gate["worker_sha256"] and sha(launch) == gate["launch_sha256"],
        "Changed generation receipts",
    )
    record, run = read(worker), read(launch)
    require(
        run["returncode"] == 0
        and run["physical_execution"] is False
        and run["worker_sha256"] == gate["worker_sha256"]
        and record["status"] == "bie_generated"
        and record["candidate"] == plan["id"]
        and record["model_id"] == plan["model_id"]
        and record["model_version"] == plan["version"]
        and record["image"] == plan["image"] == bie.IMAGE
        and record["physical_execution"] is False
        and record["inference"] is False
        and gate["provenance"] == {k: v for k, v in record.items() if k.endswith("_sha256")},
        "Inconsistent generation provenance",
    )
    files = {
        "config": root / "config.json",
        "graph": args.source / "optimized.onnx",
        "training": args.source / "parity.json",
        "bie": root / BIE,
        "precision_report": root / "kneron_flow/model_fx_report.json",
        "radix": root / "metadata/radix.json",
        "shape": root / "metadata/SnrShapeInfo.json",
    }
    require(
        all(sha(path) == record[key + "_sha256"] for key, path in files.items())
        and record["graph_sha256"] != plan["ancestor_optimized_sha256"]
        and record["bie_sha256"] != plan["ancestor_bie_sha256"],
        "Changed generated model or metadata",
    )
    return record


def command(model, inputs, output, rows):
    require(
        [r["input"] for r in rows] == [f"train-{i:02d}.npy" for i in range(12)],
        "Unexpected mount list",
    )
    manifest = output / "training-inputs.json"
    mounts = [
        (Path(__file__), "worker.py"),
        (Path(bie.__file__), "stardist_bie.py"),
        (manifest, "training.json"),
        (model, BIE),
        *((inputs / r["input"], "inputs/" + r["input"]) for r in rows),
    ]
    volumes = []
    for path, target in mounts:
        volumes.extend(["-v", f"{path.resolve(strict=True)}:/{target}:ro"])
    return [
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
        *volumes,
        "-v",
        f"{output.resolve() / 'raw'}:/evidence",
        "-w",
        "/evidence",
        "--entrypoint",
        "/usr/bin/timeout",
        bie.IMAGE,
        "-k",
        "10",
        "1800",
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        "/worker.py",
        "--worker",
        sha(manifest),
    ]


def normalize(heads):
    arrays = [np.asarray(x) for x in heads]
    by_size = {x.size: x for x in arrays}
    require(len(arrays) == 2 and set(by_size) == {25600, 819200}, "Unexpected BIE heads")
    for name, channels in HEADS:
        head = by_size[channels * 160 * 160]
        if head.ndim == 3:
            head = head[None]
        require(
            head.shape == (1, channels, 160, 160)
            and head.dtype == np.float32
            and np.isfinite(head).all(),
            "Invalid BIE " + name,
        )
        yield name, head


def worker(digest):
    manifest, model, out = Path("/training.json"), Path("/") / BIE, Path("/evidence")
    require(sys.version_info[:2] == (3, 7) and sha(manifest) == digest, "Invalid worker")
    data = read(manifest)
    rows = data["calibration"]
    require(
        sha(model) == data["bie_sha256"]
        and [r["input"] for r in rows] == [f"train-{i:02d}.npy" for i in range(12)],
        "Changed model or calibration",
    )
    tensors = [load_tensor(Path("/inputs"), row) for row in rows]
    import ktc

    for i, x in enumerate(tensors):
        heads = ktc.kneron_inference(
            [x], input_names=["fluorescence"], bie_file=str(model), platform=720, data_type="float"
        )
        hashes = {}
        for name, array in normalize(heads):
            path = out / f"{i:02d}-{name}.npy"
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            hashes[name] = sha(path)
        write(out / f"{i:02d}.json", {"input": rows[i], "manifest": digest, "heads": hashes})
        print(f"{i + 1}/12 {rows[i]['id']}", flush=True)


def aggregate(fields, limits):
    require(len(fields) == len({f["id"] for f in fields}) == 12, "Incomplete training panel")
    p, r, tp = (sum(f["nuclei"][k] for f in fields) for k in ("predicted", "reference", "tp"))
    require(r > 0, "No reference instances")
    relative, f1 = abs(p - r) / r, 2 * tp / (p + r)
    checks = {
        "all_fields": all(f["checks"] and all(f["checks"].values()) for f in fields),
        "count": relative <= limits["pooled_count_relative_error_max"],
        "instances": f1 >= limits["pooled_instance_f1_iou50_min"],
    }
    return {
        "training_screen_passed": all(checks.values()),
        "checks": checks,
        "fields": fields,
        "pooled": {
            "prediction": p,
            "reference": r,
            "matched": tp,
            "relative_count_error": relative,
            "f1": f1,
        },
    }


def evaluate(raw, digest, rows, expected, thresholds, limits):
    from stardist_shared_step import measure

    fields = []
    for i, row in enumerate(rows):
        receipt = read(raw / f"{i:02d}.json")
        require(receipt["input"] == row and receipt["manifest"] == digest, "Wrong BIE field")
        actual = []
        for name, _ in HEADS:
            path = raw / f"{i:02d}-{name}.npy"
            require(sha(path) == receipt["heads"][name], "Changed BIE head")
            actual.append(np.load(str(path), allow_pickle=False))
        fields.append(
            {**row, "heads": receipt["heads"], **measure(actual, expected[i], thresholds, limits)}
        )
    return aggregate(fields, limits)


def launch(args):
    import stardist_aligned as v5
    import stardist_aligned_ptq as ptq

    plan = v5.protocol()
    record = descriptor(args, plan)
    parent, inputs, rows, *_ = v5.stem.training(args.campaign, plan)
    require(
        record["calibration"] == rows
        and record["protocol_sha256"] == v5.POLICY
        and record["script_sha256"] == sha(Path(ptq.__file__))
        and record["config_sha256"] == ptq.CONFIG
        and record["sdk_sha256"] == ptq.SDK
        and record["graph_sha256"] == ptq.GRAPH
        and record["training_sha256"] == ptq.TRAINING
        and record["placement_sha256"] == ptq.PLACEMENT
        and record["parity_sha256"] == ptq.PARITY
        and record["inputs_sha256"] == plan["inputs_sha256"]
        and record["split_audit_sha256"] == plan["split_audit_sha256"]
        and record["policy_sha256"] == bie.POLICY_HASH,
        "Training or policy mismatch",
    )
    from check_stardist_kl720 import runtime

    from radiation_edge_ai.mnfinder_screen import STAR_FILES

    path = args.release / "stardist-fluo/thresholds.json"
    require(sha(path) == STAR_FILES["thresholds.json"], "Different decoder thresholds")
    thresholds, limits = read(path), bie.policy()["quantized"]
    session, names = runtime(parent)
    expected = [session.run(names, {"fluorescence": load_tensor(inputs, r)}) for r in rows]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    write(
        output / "training-inputs.json",
        {
            "candidate": plan["id"],
            "descriptor_sha256": args.descriptor_sha256,
            "bie_sha256": record["bie_sha256"],
            "calibration": rows,
        },
    )
    cmd = command(args.generation / BIE, inputs, output, rows)
    start = time.monotonic()
    with (output / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    write(
        output / "launch.json",
        {
            "command": cmd,
            "returncode": code,
            "elapsed_seconds": time.monotonic() - start,
            "physical_execution": False,
            "log_sha256": sha(output / "vendor.log"),
        },
    )
    require(code == 0, "Training-only BIE simulator failed")
    require(sha(args.descriptor) == args.descriptor_sha256, "Changed descriptor during screening")
    metrics = evaluate(output / "raw", cmd[-1], rows, expected, thresholds, limits)
    write(
        output / "training.json",
        {
            "candidate": plan["id"],
            "phase": "training_only_bie",
            "reference": "Unprojected inputs on the frozen FP32 ancestor",
            "parent_sha256": sha(parent),
            "thresholds_sha256": sha(path),
            "descriptor_sha256": args.descriptor_sha256,
            "manifest_sha256": cmd[-1],
            "launch_sha256": sha(output / "launch.json"),
            "script_sha256": sha(Path(__file__)),
            "provenance": read(args.descriptor)["provenance"],
            "physical_execution": False,
            "qualified": False,
            **metrics,
        },
    )
    print(metrics["checks"], metrics["pooled"])
    return metrics["training_screen_passed"]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("campaign", "release", "source", "generation", "descriptor", "output"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--descriptor-sha256", required=True)
        parser.add_argument("--authorize-training", action="store_true")
        raise SystemExit(0 if launch(parser.parse_args()) else 1)
