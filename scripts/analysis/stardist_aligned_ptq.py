"""Single constrained StarDist v5 analysis. Never mount readout tensors or run inference."""

import argparse
import ctypes
import inspect
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import stardist_aligned as v5
import stardist_bie as bie
import stardist_equalize_ptq as previous
from stardist_bie import read, sha, write
from stardist_range_pilot import SDK, TARGET
from stardist_stem_equalize import ROOT, require

TRAINING = "7cd6348b63c09ca5110b859be38d5e1ed0603cd82d561a17c02537b98dda0696"
PLACEMENT = "648ac8cf2bf1c0906c38e7b29aa0cc0ddd15e9c401b1bd99fc6066c2415bbbc0"
PARITY = "e5652750f33c67f728934a0a4ad8903ff6e83337e39c272e71042fcd908d41c9"
GRAPH = "c534960175c069c9f3c32716df6b9e0749277bdfea1ea031c500a9ecd22b2dd2"
REPORT = "e84796a84a2c687d1c161ac7c3be9c93d5976f9a9ccb635e06382ac138112041"
CONFIG = "718c1dc34636bb605b44bdc28de6552d1be19ee8af2ef56a2a655a00589996c5"
BIE = "stardist_aligned.bie"
TRAIN_FILES = tuple("train-%02d.npy" % i for i in range(12))


def configuration():
    return {TARGET: {"radix": [7] * 32, "scale": [1] * 32}}


def admit(args):
    plan = v5.protocol()
    bie.policy()
    root, inputs = args.placement, args.inputs
    require(
        args.training_sha256 == TRAINING == sha(args.source / "parity.json")
        and args.placement_sha256 == PLACEMENT == sha(root / "screen.json")
        and args.parity_sha256 == PARITY == sha(args.parity)
        and sha(inputs / "inputs.json") == plan["inputs_sha256"]
        and plan["target"] == TARGET
        and sha(inputs / "split-audit.json") == plan["split_audit_sha256"] == bie.SPLIT_AUDIT,
        "Wrong v5 receipts or clean12 provenance",
    )
    training = v5.admission(args.source, TRAINING)
    screen, vendor = read(root / "screen.json"), read(root / "vendor.json")
    require(
        screen["stage"] == "KL720 IP screen"
        and screen["protocol_sha256"] == v5.POLICY
        and screen["candidate"] == plan["id"] == training["candidate"]
        and screen["image"] == plan["image"] == bie.IMAGE
        and screen["onnx_sha256"] == training["graph_sha256"] == GRAPH
        and screen["export_receipt_sha256"] == TRAINING
        and screen["artifacts"]["vendor.json"] == sha(root / "vendor.json")
        and screen["returncode"] == 0
        and screen["passed"] is True
        and screen["physical_execution"] is False
        and vendor["support_status"] == "supported"
        and vendor["positive_evidence"]
        and vendor["cpu_partition_sources"]
        and vendor["cpu_nodes"] == []
        and vendor["failure_evidence"] == []
        and all(
            sha(root / "artifacts" / (n + "_model_fx_report.json")) == REPORT
            for n in ("001", "005")
        ),
        "Missing full-neural KL720 placement",
    )
    fp32, manifest = read(args.parity), read(inputs / "inputs.json")
    require(
        fp32["phase"] == "optimized_fp32"
        and fp32["passed"] is True
        and fp32["candidate"] == plan["id"]
        and fp32["model_id"] == plan["model_id"] == 32807
        and fp32["version"] == plan["version"] == "0001"
        and fp32["protocol_sha256"] == v5.POLICY
        and fp32["policy_sha256"] == plan["engineering_policy_sha256"] == bie.POLICY_HASH
        and fp32["graph_sha256"] == GRAPH
        and fp32["training_sha256"] == TRAINING
        and fp32["placement_sha256"] == PLACEMENT
        and fp32["ancestor_graph_sha256"] == bie.GRAPH
        and fp32["physical_execution"] is False
        and fp32["ancestor_parity_sha256"] == bie.PARITY
        and fp32["inputs_sha256"] == plan["inputs_sha256"]
        and fp32["split_audit_sha256"] == bie.SPLIT_AUDIT,
        "Missing qualifying v5 FP32 receipt",
    )
    previous.check_fields(fp32["fields"], manifest["readout"])
    rows = manifest["calibration"]
    require(
        tuple(r["input"] for r in rows) == TRAIN_FILES
        and [(r["id"], r["input_sha256"]) for r in rows]
        == [(r["id"], r["input_sha256"]) for r in training["fields"]]
        and all(sha(inputs / r["input"]) == r["input_sha256"] for r in rows),
        "Changed calibration tensors",
    )
    return rows


def analyze(gen_fx_model, model, samples, flow, config):
    """Reuse the v3 native INT8 settings with exactly one shared-grid constraint."""
    require(len(samples) == 12 and config == configuration(), "Unexpected calibration or override")
    result = gen_fx_model(
        model.onnx_path,
        {"fluorescence": samples},
        720,
        datapath_range_method="percentage",
        data_analysis_pct=0.999,
        data_analysis_16b_pct=0.999999,
        data_analysis_threads=2,
        datapath_bitwidth_mode="int8",
        weight_bitwidth_mode="int8",
        model_in_bitwidth_mode="int8",
        model_out_bitwidth_mode="int8",
        cpu_node_bitwidth_mode="int8",
        percentile=0.001,
        outlier_factor=1.0,
        quantize_mode="default",
        p_output=str(flow),
        compiler_tiling="default",
        mode=1,
        optimize="o0",
        quan_config=config,
    )
    require(result is not None and len(result) > 0, "Native flow rejected the shared grid")


def generate(args):
    plan = v5.protocol()
    out = args.output
    record = {
        "candidate": plan["id"],
        "model_id": plan["model_id"],
        "model_version": plan["version"],
        "protocol_sha256": v5.POLICY,
        "policy_sha256": bie.POLICY_HASH,
        "image": plan["image"],
        "training_sha256": TRAINING,
        "placement_sha256": PLACEMENT,
        "parity_sha256": PARITY,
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
        rows = admit(args)
        samples = [bie.load_tensor(args.inputs, row) for row in rows]
        import ktc
        import onnx
        from sys_flow.run import gen_fx_model

        config = out / "config.json"
        write(config, configuration())
        record.update(
            calibration=rows,
            config_sha256=sha(config),
            sdk_sha256=sha(Path(inspect.getfile(gen_fx_model))),
        )
        require(
            record["config_sha256"] == CONFIG and record["sdk_sha256"] == SDK,
            "Changed native SDK or grid configuration",
        )
        model = ktc.ModelConfig(
            plan["model_id"],
            plan["version"],
            "720",
            onnx_model=onnx.load(str(args.source / "optimized.onnx")),
        )
        flow = out / "kneron_flow"
        analyze(gen_fx_model, model, samples, flow, read(config))
        report = flow / "model_fx_report.json"
        name = read(report)["kdp720/bie"]
        require(Path(name).name == name and (flow / name).is_file(), "Missing returned BIE")
        path, metadata = out / BIE, out / "metadata"
        shutil.copyfile(str(flow / name), str(path))
        metadata.mkdir()
        lib = ctypes.CDLL("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
        dump = lib.dump_radix_json
        dump.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
        dump.restype = None
        dump(720, os.fsencode(path), os.fsencode(metadata))
        require(all(read(metadata / leaf) for leaf in previous.META), "Incomplete metadata")
        record.update(
            status="bie_generated",
            bie_sha256=sha(path),
            precision_report_sha256=sha(report),
            radix_sha256=sha(metadata / previous.META[0]),
            shape_sha256=sha(metadata / previous.META[1]),
        )
    except (Exception, SystemExit) as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        write(out / "worker.json", record)


def command(args, rows):
    """Inherit the pinned sandbox, timeout and individual clean12 mounts."""
    require(tuple(r["input"] for r in rows) == TRAIN_FILES, "Only ordered clean12 training mounts")
    cmd = previous.command(args, rows)
    require(
        cmd[-3:]
        == ["/repo/scripts/analysis/stardist_equalize_ptq.py", "--generate", args.parity_sha256],
        "Unexpected base command",
    )
    mounts = []
    for leaf in (
        "docs/STARDIST_ALIGNED_V5.json",
        "scripts/analysis/stardist_aligned.py",
        "scripts/analysis/stardist_range_pilot.py",
        "scripts/analysis/stardist_aligned_ptq.py",
    ):
        mounts.extend(["-v", f"{(ROOT / leaf).resolve(strict=True)}:/repo/{leaf}:ro"])
    index = cmd.index("-w")
    cmd[index:index] = mounts
    cmd[-3:] = [
        "/repo/scripts/analysis/stardist_aligned_ptq.py",
        "--generate",
        "--training-sha256",
        args.training_sha256,
        "--placement-sha256",
        args.placement_sha256,
        "--parity-sha256",
        args.parity_sha256,
    ]
    return cmd


def launch(args):
    cmd = command(args, admit(args))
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
    require(code == 0 and read(worker)["status"] == "bie_generated", "Aligned PTQ failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if "--generate" in sys.argv[1:]:
        parser.add_argument("--generate", action="store_true")
        parser.set_defaults(
            source=Path("/source"),
            placement=Path("/placement"),
            parity=Path("/parity.json"),
            inputs=Path("/inputs"),
            output=Path("/evidence"),
            action=generate,
        )
    else:
        for key in ("source", "placement", "parity", "inputs", "output"):
            parser.add_argument(key, type=Path)
        parser.set_defaults(action=launch)
    for stage in ("training", "placement", "parity"):
        parser.add_argument("--" + stage + "-sha256", required=True)
    args = parser.parse_args()
    args.action(args)
