"""Last bounded StarDist training experiment. Retain the v6 graph, interface and activation recipe."""

import argparse
import ctypes
import inspect
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import stardist_decoder_precision as previous
from stardist_bie import read, sha, write
from stardist_stem_equalize import require, screen_graph

base = previous.base
SCRIPT = Path(__file__).resolve()
POLICY = sha(SCRIPT)
ID = "stardist-fixed-repeat-clean12-aligned-weight16-v7"
MODEL_ID = 32809
BIE = "stardist_weight16.bie"
TARGET = "functional_1/conv2d_1_2/BiasAdd"
TRAINING = "6aae17db375675c1e286d49f9c3e5acd2068176aadd2ea789986311c3ce559b9"
SENSITIVITY = "1445d251bde1bb6cbd1d4d7f4ee009106288172cf8b052fdad79674a7e666196"


def protocol():
    return dict(previous.protocol(), id=ID, model_id=MODEL_ID)


def admission(args):
    import stardist_decoder_training as trained

    parent, inputs, members, _, hashes = trained.admit(
        args.campaign, args.root, args.follow, args.experiment
    )
    last = args.experiment / "v6-training/training.json"
    control = args.experiment / "weight-control.json"
    require(sha(last) == TRAINING and sha(control) == SENSITIVITY, "Training evidence changed")
    report = read(last)
    require(
        report["candidate"] == previous.ID
        and report["training_screen_passed"] is False
        and report["provenance"] == hashes
        and report["descriptor_sha256"] == trained.DESCRIPTOR
        and report["physical_execution"] is False
        and report["qualified"] is False
        and len(report["fields"]) == len(members) == 12
        and report["parent_sha256"] == sha(parent)
        and any(v is False for v in report["checks"].values()),
        "Expected failed v6 training screen",
    )
    require(
        read(control)["supports_weight_hypothesis"] is True, "No evidence for weight experiment"
    )
    generation = args.experiment / "decoder-v6/generation"
    require(
        read(generation / "metadata/radix.json")[TARGET]["weight_bitwidth"] == [8],
        "Wrong parent weights",
    )
    return {
        "candidate": ID,
        "protocol_sha256": POLICY,
        "target": TARGET,
        "training_sha256": TRAINING,
        "sensitivity_sha256": SENSITIVITY,
        "parent_bie_sha256": hashes["bie_sha256"],
    }


def placed(folder, expected):
    path = folder / "screen.json"
    require(sha(path) == expected, "Placement digest changed")
    record, native = read(path), read(folder / "vendor.json")
    require(
        record["candidate"] == ID
        and record["image"] == previous.bie.IMAGE
        and record["protocol_sha256"] == POLICY
        and record["training_protocol_sha256"] == previous.v5.POLICY
        and record["onnx_sha256"] == base.GRAPH
        and record["export_receipt_sha256"] == base.TRAINING
        and record["artifacts"]["vendor.json"] == sha(folder / "vendor.json")
        and record["passed"] is True
        and record["returncode"] == 0
        and record["physical_execution"] is native["physical_execution"] is False
        and native["support_status"] == "supported"
        and native["positive_evidence"]
        and native["cpu_partition_sources"]
        and native["failure_evidence"] == native["cpu_nodes"] == []
        and all(
            sha(folder / "artifacts" / (k + "_model_fx_report.json")) == base.REPORT
            for k in ("001", "005")
        ),
        "Full neural placement required",
    )


def command(args, rows):
    cmd = previous.command(args, rows)
    idx = cmd.index("-w")
    cmd[idx:idx] = ["-v", f"{SCRIPT}:/repo/scripts/analysis/{SCRIPT.name}:ro"]
    require(cmd[-4].endswith("/stardist_decoder_precision.py"), "Unexpected base generation")
    cmd[-4] = f"/repo/scripts/analysis/{SCRIPT.name}"
    return cmd


def configure(native, model, samples, flow):
    def wider(*a, **kw):
        require(
            kw["weight_bitwidth_mode"] == "int8" and kw["datapath_bitwidth_mode"] == "int16",
            "Different parent recipe",
        )
        kw["weight_bitwidth_mode"] = "int16"
        return native(*a, **kw)

    previous.analyze(wider, model, samples, flow)


def calibrate(screen, digest):
    import ktc
    import onnx
    from sys_flow.run import gen_fx_model

    require(
        sys.version_info[:2] == (3, 7)
        and sha(Path(inspect.getfile(gen_fx_model))) == base.SDK
        and sha(Path("/admission.json")) == digest,
        "Unexpected vendor runtime or admission",
    )
    approval = read(Path("/admission.json"))
    require(
        approval["protocol_sha256"] == POLICY
        and approval["candidate"] == ID
        and approval["training_sha256"] == TRAINING
        and approval["sensitivity_sha256"] == SENSITIVITY
        and approval["target"] == TARGET,
        "Wrong intervention",
    )
    placed(Path("/fresh"), screen)
    args = SimpleNamespace(
        source=Path("/source"),
        inputs=Path("/inputs"),
        parity=Path("/parity.json"),
        placement=Path("/placement"),
        training_sha256=base.TRAINING,
        placement_sha256=base.PLACEMENT,
        parity_sha256=base.PARITY,
    )
    rows = base.admit(args)
    out = Path("/evidence")
    write(out / "config.json", base.configuration())
    require(sha(out / "config.json") == base.CONFIG, "Changed stem config")
    model = ktc.ModelConfig(
        MODEL_ID, "0001", "720", onnx_model=onnx.load(str(args.source / "optimized.onnx"))
    )
    flow = out / "kneron_flow"
    configure(gen_fx_model, model, [previous.bie.load_tensor(args.inputs, r) for r in rows], flow)
    report = flow / "model_fx_report.json"
    name = read(report)["kdp720/bie"]
    require(Path(name).name == name, "Invalid returned BIE")
    shutil.copyfile(str(flow / name), str(out / BIE))
    metadata = out / "metadata"
    metadata.mkdir()
    lib = ctypes.CDLL("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
    dump = lib.dump_radix_json
    dump.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    dump.restype = None
    dump(720, os.fsencode(out / BIE), os.fsencode(metadata))
    write(
        out / "worker.json",
        {
            "candidate": ID,
            "model_id": MODEL_ID,
            "model_version": "0001",
            "protocol_sha256": POLICY,
            "policy_sha256": previous.bie.POLICY_HASH,
            "image": previous.bie.IMAGE,
            "training_sha256": base.TRAINING,
            "placement_sha256": screen,
            "parity_sha256": base.PARITY,
            "inputs_sha256": protocol()["inputs_sha256"],
            "split_audit_sha256": previous.bie.SPLIT_AUDIT,
            "graph_sha256": base.GRAPH,
            "calibration": rows,
            "physical_execution": False,
            "inference": False,
            "status": "bie_generated",
            "admission_sha256": digest,
            "sdk_sha256": base.SDK,
            "config_sha256": base.CONFIG,
            "script_sha256": POLICY,
            "bie_sha256": sha(out / BIE),
            "precision_report_sha256": sha(report),
            "radix_sha256": sha(metadata / "radix.json"),
            "shape_sha256": sha(metadata / "SnrShapeInfo.json"),
        },
    )


def generate(src, rows):
    cmd = command(src, rows)
    work = src.output / "work"
    work.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with (work / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    worker = src.output / "worker.json"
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
    require(
        code == 0 and read(worker)["status"] == "bie_generated", "Weight trial generation failed"
    )


def precision(before, after, target):
    require(target in before and target in after, "Missing named target")
    stable = set(before) == set(after) and all(
        (
            a == after[n]
            if n == "fluorescence"
            else a["input_node_name"] == after[n]["input_node_name"]
            and a["cpu_mode"] is after[n]["cpu_mode"] is False
            and all(x in (8, 15, 16) for x in after[n]["weight_bitwidth"])
            and a["output_datapath_bitwidth"] == after[n]["output_datapath_bitwidth"]
        )
        for n, a in before.items()
    )
    return {
        "same_topology_and_datapath_widths": stable,
        "wider_target_weights": before[target]["weight_bitwidth"] == [8]
        and after[target]["weight_bitwidth"] in ([15], [16]),
    }


def audit(args, src, rows, screen, folder):
    from check_stardist_equalize import verified_artifacts
    from check_stardist_range_pilot import io_info

    from radiation_edge_ai.nasa_bps.training_precision import precision_rows

    driver = SimpleNamespace(
        command=command,
        BIE=BIE,
        TRAINING=base.TRAINING,
        GRAPH=base.GRAPH,
        PLACEMENT=screen,
        PARITY=base.PARITY,
        __file__=str(SCRIPT),
    )
    files, proof = verified_artifacts(
        src,
        rows,
        protocol(),
        driver,
        POLICY,
        {
            "admission_sha256": sha(folder / "admission.json"),
            "sdk_sha256": base.SDK,
            "config_sha256": base.CONFIG,
        },
    )
    require(sha(src.output / "config.json") == base.CONFIG, "Different grid config")
    old = args.experiment / "decoder-v6/generation"
    report = read(files["precision_report"])
    before, after = read(old / "metadata/radix.json"), read(files["radix"])
    _, _, members, peaks, shift, _ = previous.v5.training(
        args.campaign, args.root / "shared-step.json"
    )
    require(members == rows, "Changed training set")
    import numpy as np

    bits, step = previous.grid(after[base.TARGET])
    scaled = np.ldexp(peaks, -shift)
    upper = ((1 << (bits - 1)) - 1) * step
    widths = {
        "weight": "int16",
        "datapath": "int16",
        "input": "int8",
        "output": "int8",
        "cpu": "int8",
    }
    emitted = {k: report.get(f"kdp720/{k} bitwidth") for k in widths}
    html = files["precision_report"].with_suffix(".html")
    layers = precision_rows(html)
    checks = precision(before, after, TARGET)
    checks.update(
        native_request_honored=emitted == widths,
        full_neural=(
            all(r["type"] == "NPU" for r in layers)
            and report["kdp720/ip_eval/cpu_node"] == "N/A"
            and float(report["kdp720/ip_eval/fps"]) > 0
        ),
        unchanged_stem=bool(
            (step <= 2**-7).all()
            and (np.remainder(2**-7, step) == 0).all()
            and (upper >= 127 / 128).all()
            and (scaled <= upper).all()
        ),
        ordered_io_identical=io_info(old / previous.BIE) == io_info(files["bie"]),
        shape_sources_identical=read(old / "metadata/SnrShapeInfo.json") == read(files["shape"]),
        distinct_bie=proof["bie_sha256"] != sha(old / previous.BIE),
    )
    return {
        "candidate": ID,
        "phase": "descriptor",
        "passed": all(checks.values()),
        "checks": checks,
        "requested": widths,
        "reported": emitted,
        "layers": layers,
        "html_sha256": sha(html),
        "weight_widths": [before[TARGET]["weight_bitwidth"], after[TARGET]["weight_bitwidth"]],
        "target": TARGET,
        "provenance": proof,
        "checker_sha256": POLICY,
        "physical_execution": False,
        "bie_inference": False,
        "qualified": False,
    }


def run(args):
    require(args.authorize, "Explicit training experiment authorization required")
    approval = admission(args)
    folder = args.experiment / "decoder-v7"
    src = previous.parent(args.root, args.campaign, folder)
    rows = base.admit(src)
    placement = folder / "placement"
    if args.action == "place":
        folder.mkdir(exist_ok=False)
        write(folder / "admission.json", approval)
        screen_graph(
            src.source,
            placement,
            base.TRAINING,
            protocol(),
            previous.v5.PROTOCOL,
            POLICY,
            SCRIPT,
            previous.v5.admission(src.source, base.TRAINING),
        )
        digest = sha(placement / "screen.json")
        placed(placement, digest)
        print("Verified placement", digest)
        return True
    require(read(folder / "admission.json") == approval, "Changed admission")
    placed(placement, args.placement_sha256)
    if args.action == "generate":
        generate(src, rows)
        return True
    result = audit(args, src, rows, args.placement_sha256, folder)
    destination = folder / "descriptor.json"
    write(destination, result)
    print(result["checks"], result["weight_widths"], sha(destination))
    return result["passed"]


if __name__ == "__main__":
    if sys.argv[1:] == ["worker", base.TRAINING]:
        from screen_stardist_kl720 import worker

        previous.v5.admission(Path("/source"), base.TRAINING)
        sys.exit(worker("place", MODEL_ID))
    if len(sys.argv) == 4 and sys.argv[1] == "--calibrate":
        calibrate(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action", choices=("place", "generate", "check"))
        for key in ("campaign", "root", "follow", "experiment"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--placement-sha256")
        parser.add_argument("--authorize", action="store_true", required=True)
        sys.exit(0 if run(parser.parse_args()) else 1)
