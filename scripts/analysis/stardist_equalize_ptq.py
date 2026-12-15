"""One clean12 default INT8 analysis of the gated StarDist v4 graph. No inference or NEF."""

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import stardist_bie as bie
import stardist_stem_equalize as v4
from stardist_bie import read, sha, write
from stardist_stem_equalize import require

TRAINING = "f9b8f5de2fd8b0cab1f32d14a37682ba093a203c55d1ed9efdc5ace97b48ae08"
PLACEMENT = "4d851c3058abbc935a761bfeddf570dea2325265ce0debac959a6df29d9b0bf3"
REPORT = "e84796a84a2c687d1c161ac7c3be9c93d5976f9a9ccb635e06382ac138112041"
GRAPH = "9380dd361e601e6631818290642beaa1257f4868e01f59cfd46ab6777b5a41a7"
PARITY = "6db6b659d938207a8e248731ab9c0f0533e97530f3cd130f0a67364de3caf263"
BIE = "stardist_equalize.bie"
META = ("radix.json", "SnrShapeInfo.json")


def check_fields(fields, members):
    sizes = {"probability": 25600, "distance": 819200}
    require(len(fields) == len(members) == 16, "Incomplete FP32 comparison")
    for field, member in zip(fields, members):
        require(
            field["field"] == member["id"]
            and field["source_sha256"] == member["source_sha256"]
            and field["passed"] is True
            and all(
                field[key]["passed"] is True
                for key in ("original_vs_archive", "converted_vs_archive", "vs_ancestor_instances")
            )
            and all(
                set(field[key]) == set(sizes)
                and all(
                    field[key][name]["allclose"] is True and field[key][name]["elements"] == count
                    for name, count in sizes.items()
                )
                for key in ("heads", "vs_ancestor_heads")
            ),
            "Wrong or failing FP32 field",
        )


def admit(source, placement, parity, inputs, expected):
    plan = v4.protocol()
    bie.policy()
    require(
        sha(parity) == expected == PARITY
        and sha(placement / "screen.json") == PLACEMENT
        and sha(inputs / "inputs.json") == plan["inputs_sha256"]
        and sha(inputs / "split-audit.json") == plan["split_audit_sha256"],
        "Changed FP32, placement or clean12 provenance",
    )
    training = v4.admission(source, TRAINING)
    screen = read(placement / "screen.json")
    vendor = read(placement / "vendor.json")
    require(
        training["graph_sha256"] == screen["onnx_sha256"] == GRAPH
        and screen["image"] == plan["image"] == bie.IMAGE
        and screen["candidate"] == plan["id"]
        and screen["export_receipt_sha256"] == TRAINING
        and screen["protocol_sha256"] == v4.POLICY
        and screen["artifacts"]["vendor.json"] == sha(placement / "vendor.json")
        and screen["returncode"] == 0
        and screen["passed"] is True
        and vendor["support_status"] == "supported"
        and vendor["positive_evidence"]
        and vendor["cpu_partition_sources"]
        and vendor["cpu_nodes"] == []
        and vendor["failure_evidence"] == []
        and all(
            sha(placement / "artifacts" / (i + "_model_fx_report.json")) == REPORT
            for i in ("001", "005")
        ),
        "Missing full-neural KL720 placement",
    )
    result, manifest = read(parity), read(inputs / "inputs.json")
    require(
        result["phase"] == "optimized_fp32"
        and result["passed"] is True
        and result["candidate"] == plan["id"]
        and result["model_id"] == plan["model_id"]
        and result["version"] == plan["version"]
        and result["protocol_sha256"] == v4.POLICY
        and result["policy_sha256"] == plan["engineering_policy_sha256"] == bie.POLICY_HASH
        and result["graph_sha256"] == GRAPH
        and result["training_sha256"] == TRAINING
        and result["placement_sha256"] == PLACEMENT
        and result["ancestor_parity_sha256"] == bie.PARITY
        and result["inputs_sha256"] == plan["inputs_sha256"]
        and result["split_audit_sha256"] == bie.SPLIT_AUDIT,
        "Missing qualifying v4 FP32 receipt",
    )
    check_fields(result["fields"], manifest["readout"])
    rows = manifest["calibration"]
    require(
        [r["input"] for r in rows] == ["train-%02d.npy" % i for i in range(12)]
        and [(r["id"], r["input_sha256"]) for r in rows]
        == [(r["id"], r["input_sha256"]) for r in training["fields"]]
        and all(sha(inputs / r["input"]) == r["input_sha256"] for r in rows),
        "Changed calibration tensors",
    )
    return rows


def generate(expected):
    out, inputs = Path("/evidence"), Path("/inputs")
    plan = v4.protocol()
    record = {
        "candidate": plan["id"],
        "model_id": plan["model_id"],
        "model_version": plan["version"],
        "protocol_sha256": v4.POLICY,
        "policy_sha256": bie.POLICY_HASH,
        "image": plan["image"],
        "training_sha256": TRAINING,
        "placement_sha256": PLACEMENT,
        "parity_sha256": expected,
        "inputs_sha256": plan["inputs_sha256"],
        "split_audit_sha256": bie.SPLIT_AUDIT,
        "graph_sha256": GRAPH,
        "script_sha256": sha(Path(__file__)),
        "physical_execution": False,
        "inference": False,
        "status": "started",
    }
    try:
        require(sys.version_info[:2] == (3, 7), "Expected vendor Python 3.7")
        rows = admit(Path("/source"), Path("/placement"), Path("/parity.json"), inputs, expected)
        samples = [bie.load_tensor(inputs, row) for row in rows]
        record["calibration"] = rows
        import ktc
        import onnx

        flow = out / "kneron_flow"
        model = ktc.ModelConfig(
            plan["model_id"], plan["version"], "720", onnx_model=onnx.load("/source/optimized.onnx")
        )
        produced = model.analysis({"fluorescence": samples}, threads=2, output_dir=str(flow))
        report = flow / "model_fx_report.json"
        name = read(report)["kdp720/bie"]
        require(
            produced and Path(name).name == name and Path(produced).samefile(flow / name),
            "Generated BIE does not match vendor report",
        )
        path = out / BIE
        shutil.copyfile(str(produced), str(path))
        metadata = out / "metadata"
        metadata.mkdir()
        lib = ctypes.CDLL("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
        dump = lib.dump_radix_json
        dump.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
        dump.restype = None
        dump(720, os.fsencode(path), os.fsencode(metadata))
        require(all(read(metadata / leaf) for leaf in META), "Incomplete metadata")
        record.update(
            status="bie_generated",
            bie_sha256=sha(path),
            precision_report_sha256=sha(report),
            radix_sha256=sha(metadata / META[0]),
            shape_sha256=sha(metadata / META[1]),
        )
    except (Exception, SystemExit) as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        write(out / "worker.json", record)


def command(args, rows):
    root = v4.ROOT
    mounts = []
    files = [(args.source / leaf, "source/" + leaf) for leaf in ("optimized.onnx", "parity.json")]
    files += [
        (args.placement / leaf, "placement/" + leaf)
        for leaf in (
            "screen.json",
            "vendor.json",
            "artifacts/001_model_fx_report.json",
            "artifacts/005_model_fx_report.json",
        )
    ]
    files += [(args.parity, "parity.json")]
    files += [
        (args.inputs / leaf, "inputs/" + leaf)
        for leaf in ["inputs.json", "split-audit.json"] + [r["input"] for r in rows]
    ]
    files += [
        (root / leaf, "repo/" + leaf)
        for leaf in (
            "docs/STARDIST_ENGINEERING_V1.json",
            "docs/STARDIST_STEM_EQUALIZE_V4.json",
            "scripts/analysis/stardist_stem_equalize.py",
            "scripts/analysis/stardist_bie.py",
            "scripts/analysis/stardist_equalize_ptq.py",
        )
    ]
    for path, target in files:
        mounts.extend(["-v", f"{path.resolve(strict=True)}:/{target}:ro"])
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
        *mounts,
        "-v",
        f"{args.output.resolve()}:/evidence",
        "-w",
        "/evidence/work",
        "--entrypoint",
        "/usr/bin/timeout",
        bie.IMAGE,
        "-k",
        "10",
        "1200",
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        "/repo/scripts/analysis/stardist_equalize_ptq.py",
        "--generate",
        args.parity_sha256,
    ]


def launch(args):
    rows = admit(args.source, args.placement, args.parity, args.inputs, args.parity_sha256)
    cmd = command(args, rows)
    args.output.mkdir(parents=True, exist_ok=False)
    work = args.output / "work"
    work.mkdir()
    start = time.monotonic()
    with (work / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    worker = args.output / "worker.json"
    write(
        work / "launch.json",
        {
            "command": cmd,
            "returncode": code,
            "elapsed_seconds": time.monotonic() - start,
            "physical_execution": False,
            "worker_sha256": sha(worker) if worker.exists() else None,
        },
    )
    require(code == 0 and read(worker)["status"] == "bie_generated", "Default analysis failed")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--generate":
        generate(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("source", "placement", "parity", "inputs", "output"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--parity-sha256", required=True)
        launch(parser.parse_args())
