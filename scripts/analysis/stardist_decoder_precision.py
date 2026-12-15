"""Optional V6 datapath-only precision experiment. No BIE inference or compilation.

Use graph-only V5 FP32 evidence for the identical optimized graph. A new ID
requires a new KL720 placement. An admitted result permits only the separate
clean12 training screen with the original engineering limits.
"""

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

import numpy as np
import stardist_aligned as v5
import stardist_aligned_ptq as base
import stardist_bie as bie
from stardist_bie import read, sha, write
from stardist_stem_equalize import ROOT, require, screen_graph

ID = "stardist-fixed-repeat-clean12-aligned-datapath16-v6"
MODEL_ID = 32808
BIE = "stardist_decoder.bie"
TARGETS = (49, 54, 59, 66, 67, 69, 73, 74, 76, 80, 81, 83, 85)
SCRIPT = Path(__file__).resolve()
POLICY = sha(SCRIPT)  # All prospective criteria and the single recipe are in this file.


def protocol():
    parent = v5.protocol()
    require(
        parent["image"] == bie.IMAGE and parent["engineering_policy_sha256"] == bie.POLICY_HASH,
        "Changed V5 graph protocol",
    )
    return {
        "id": ID,
        "model_id": MODEL_ID,
        "version": "0001",
        "image": bie.IMAGE,
        "engineering_policy_sha256": bie.POLICY_HASH,
        "inputs_sha256": parent["inputs_sha256"],
        "split_audit_sha256": bie.SPLIT_AUDIT,
    }


def mechanism(fields, target):
    """An interval discrepancy is not proof that the last operator caused it."""
    require(target in TARGETS and len(fields) == 4, "Expected a named 8-bit decoder or skip cut")
    groups, failures = set(), []
    for field in fields:
        scores = field["scores"]
        j = [score["index"] for score in scores].index(target)
        here = scores[j]
        stats, local = here["activation"], here["interval"]
        require(
            j > 0
            and stats["bits"] == 8
            and stats["dtype"] == "|i1"
            and local["elements"] == stats["elements"]
            and 0 <= local["outside_one_step_count"] <= stats["elements"],
            "Invalid eight-bit interval",
        )
        if local["outside_one_step_count"] == 0:
            continue
        groups.add(field["source_group"])
        before, now, full = (
            s["vs_unprojected_ancestor"]["checks"]
            for s in (scores[j - 1], here, field["actual_bie"])
        )
        require(
            len(before) == 7 and before.keys() == now.keys() == full.keys(), "Missing field checks"
        )
        shared = sorted(
            k for k in now if before[k] is True and now[k] is False and full[k] is False
        )
        if shared:
            failures.append({"id": field["id"], "limits": shared})
    require(len(groups) >= 2 and failures, "Insufficient replicated interval and endpoint evidence")
    return {"acquisitions": sorted(groups), "new_failures_shared_with_bie": failures}


def diagnosis(args):
    import stardist_decoder_boundaries as cuts

    require(sha(args.diagnosis) == args.diagnosis_sha256, "Changed diagnosis")
    data = read(args.diagnosis)
    capture = SimpleNamespace(
        campaign=args.campaign,
        root=args.root,
        follow=args.follow,
        directory=args.capture,
        launch_sha256=data["launch_sha256"],
    )
    plan, tensors = cuts.verified_capture(capture)
    history = read(args.follow / "stem-v5-features-control.json")
    require(
        data["phase"] == "training_only_decoder_localization"
        and data["all_controls_bitwise"] is True
        and data["training_screen_passed"] is False
        and data["physical_execution"] is False
        and data["qualified"] is False
        and data["candidate"] == plan["candidate"] == v5.protocol()["id"]
        and data["graph_sha256"] == plan["graph_sha256"] == base.GRAPH
        and data["bie_sha256"] == plan["bie_sha256"]
        and data["script_sha256"] == plan["worker_sha256"]
        and data["control_sha256"] == plan["control_sha256"]
        and data["policy_sha256"] == bie.POLICY_HASH
        and data["thresholds_sha256"] == history["thresholds_sha256"]
        and data["cuts"] == read(args.capture / "prepare.json")["cuts"]
        and [tuple(c["frontier"]) for c in data["cuts"]] == list(cuts.CUTS)
        and len(data["fields"]) == len(plan["members"]) == len(tensors) == 4,
        "Incomplete or unbound decoder diagnosis",
    )
    for i, (field, row, taps) in enumerate(zip(data["fields"], plan["members"], tensors)):
        require(
            all(
                field[k] == row[k] for k in ("training_index", "id", "source_group", "input_sha256")
            )
            and field["actual_bie"] == history["fields"][i]["actual_bie"]
            and tuple(s["index"] for s in field["scores"]) == cuts.TAPS
            and [s["activation"]["native_signed_sha256"] for s in field["scores"]]
            == [t["sha256"] for t in taps],
            "Changed captured values or field",
        )
    result = mechanism(data["fields"], args.target)
    node = plan["layers"][cuts.TAPS.index(args.target)]["vendor_node"]
    return dict(
        result,
        index=args.target,
        node=node,
        diagnosis_sha256=args.diagnosis_sha256,
        protocol_sha256=POLICY,
        graph_sha256=base.GRAPH,
        parent_parity_sha256=base.PARITY,
    )


def parent(root, campaign, output):
    return SimpleNamespace(
        source=root / "stem-v5",
        placement=root / "stem-v5-place",
        parity=root / "stem-v5-fp32/parity.json",
        inputs=campaign / "stardist_ptq_inputs_clean12_01",
        training_sha256=base.TRAINING,
        placement_sha256=base.PLACEMENT,
        parity_sha256=base.PARITY,
        output=output / "generation",
    )


def placement(folder, digest, source=None):
    screen = folder / "screen.json"
    require(sha(screen) == digest and digest != base.PLACEMENT, "Require a fresh V6 placement")
    record, vendor = read(screen), read(folder / "vendor.json")
    require(
        record["stage"] == "KL720 IP screen"
        and record["candidate"] == ID
        and record["image"] == bie.IMAGE
        and record["protocol_sha256"] == POLICY
        and record["training_protocol_sha256"] == v5.POLICY
        and record["onnx_sha256"] == base.GRAPH
        and record["export_receipt_sha256"] == base.TRAINING
        and record["passed"] is True
        and record["physical_execution"] is False
        and record["returncode"] == 0
        and record["artifacts"]["vendor.json"] == sha(folder / "vendor.json")
        and vendor["physical_execution"] is False
        and vendor["support_status"] == "supported"
        and vendor["positive_evidence"]
        and vendor["cpu_partition_sources"]
        and vendor["cpu_nodes"] == vendor["failure_evidence"] == []
        and all(
            sha(folder / "artifacts" / (k + "_model_fx_report.json")) == base.REPORT
            for k in ("001", "005")
        ),
        "Missing full-neural V6 placement",
    )
    if source is not None:
        require(
            record["command"]
            == [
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
                f"{v5.PROTOCOL}:/repo/docs/{v5.PROTOCOL.name}:ro",
                "-v",
                f"{source.resolve()}:/source:ro",
                "-v",
                f"{folder.resolve()}:/evidence",
                "-w",
                "/evidence/work",
                "--entrypoint",
                "/usr/bin/timeout",
                bie.IMAGE,
                "-k",
                "10",
                "240",
                "/workspace/miniconda/bin/python",
                "-B",
                "-u",
                f"/repo/scripts/analysis/{SCRIPT.name}",
                "worker",
                base.TRAINING,
            ],
            "Unexpected placement command or mount",
        )


def command(args, rows):
    cmd = base.command(args, rows)
    mounts = ["-v", f"{SCRIPT}:/repo/scripts/analysis/{SCRIPT.name}:ro"]
    folder = args.output.parent / "placement"
    for name in (
        "screen.json",
        "vendor.json",
        "artifacts/001_model_fx_report.json",
        "artifacts/005_model_fx_report.json",
    ):
        mounts.extend(["-v", f"{(folder / name).resolve(strict=True)}:/fresh/{name}:ro"])
    mounts.extend(
        ["-v", f"{(args.output.parent / 'admission.json').resolve(strict=True)}:/admission.json:ro"]
    )
    idx = cmd.index("-w")
    cmd[idx:idx] = mounts
    require(
        cmd[-8] == "/repo/scripts/analysis/stardist_aligned_ptq.py", "Changed pinned PTQ worker"
    )
    cmd[-8:] = [
        f"/repo/scripts/analysis/{SCRIPT.name}",
        "--calibrate",
        sha(folder / "screen.json"),
        sha(args.output.parent / "admission.json"),
    ]
    return cmd


def analyze(native, model, samples, flow):
    """Forward V5's actual low-level settings with exactly one precision change."""

    def datapath16(*args, **settings):
        require(settings["datapath_bitwidth_mode"] == "int8", "Different parent precision")
        settings["datapath_bitwidth_mode"] = "int16"
        return native(*args, **settings)

    base.analyze(datapath16, model, samples, flow, base.configuration())


def extra(approval, digest):
    return {
        "config_sha256": base.CONFIG,
        "sdk_sha256": base.SDK,
        "parent_placement_sha256": base.PLACEMENT,
        "diagnosis_sha256": approval["diagnosis_sha256"],
        "admission_sha256": digest,
        "target": approval["node"],
    }


def calibrate(screen, digest):
    import ktc
    import onnx
    from sys_flow.run import gen_fx_model

    out, inputs, source = Path("/evidence"), Path("/inputs"), Path("/source")
    require(
        sys.version_info[:2] == (3, 7)
        and sha(Path("/admission.json")) == digest
        and sha(Path(inspect.getfile(gen_fx_model))) == base.SDK,
        "Changed runtime or authorization",
    )
    approval = read(Path("/admission.json"))
    require(
        approval["index"] in TARGETS
        and approval["protocol_sha256"] == POLICY
        and approval["graph_sha256"] == base.GRAPH,
        "Different approval",
    )
    placement(Path("/fresh"), screen)
    args = SimpleNamespace(
        source=source,
        inputs=inputs,
        parity=Path("/parity.json"),
        placement=Path("/placement"),
        training_sha256=base.TRAINING,
        placement_sha256=base.PLACEMENT,
        parity_sha256=base.PARITY,
    )
    rows = base.admit(args)
    write(out / "config.json", base.configuration())
    require(sha(out / "config.json") == base.CONFIG, "Changed stem grid")
    model = ktc.ModelConfig(
        MODEL_ID, "0001", "720", onnx_model=onnx.load(str(source / "optimized.onnx"))
    )
    flow, metadata = out / "kneron_flow", out / "metadata"
    analyze(gen_fx_model, model, [bie.load_tensor(inputs, row) for row in rows], flow)
    report, path = flow / "model_fx_report.json", out / BIE
    name = read(report)["kdp720/bie"]
    require(Path(name).name == name, "Invalid returned BIE")
    shutil.copyfile(str(flow / name), str(path))
    metadata.mkdir()
    lib = ctypes.CDLL("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
    dump = lib.dump_radix_json
    dump.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    dump.restype = None
    dump(720, os.fsencode(path), os.fsencode(metadata))
    write(
        out / "worker.json",
        {
            **extra(approval, digest),
            "candidate": ID,
            "model_id": MODEL_ID,
            "model_version": "0001",
            "protocol_sha256": POLICY,
            "image": bie.IMAGE,
            "policy_sha256": bie.POLICY_HASH,
            "training_sha256": base.TRAINING,
            "placement_sha256": screen,
            "parity_sha256": base.PARITY,
            "graph_sha256": base.GRAPH,
            "inputs_sha256": protocol()["inputs_sha256"],
            "split_audit_sha256": bie.SPLIT_AUDIT,
            "script_sha256": POLICY,
            "physical_execution": False,
            "inference": False,
            "calibration": rows,
            "status": "bie_generated",
            "bie_sha256": sha(path),
            "precision_report_sha256": sha(report),
            "radix_sha256": sha(metadata / "radix.json"),
            "shape_sha256": sha(metadata / "SnrShapeInfo.json"),
        },
    )


def launch(args, rows):
    cmd = command(args, rows)
    args.output.mkdir(exist_ok=False)
    work = args.output / "work"
    work.mkdir()
    start = time.monotonic()
    with (work / "vendor.log").open("xb") as stream:
        code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    worker = args.output / "worker.json"
    write(
        work / "launch.json",
        {
            "command": cmd,
            "elapsed_seconds": time.monotonic() - start,
            "returncode": code,
            "physical_execution": False,
            "worker_sha256": sha(worker) if worker.is_file() else None,
        },
    )
    require(code == 0 and read(worker)["status"] == "bie_generated", "V6 PTQ failed")


def grid(node):
    (bits,) = node["output_datapath_bitwidth"]
    (scale,), (radix,) = (
        np.asarray(node[k], np.float64) for k in ("output_scale", "output_datapath_radix")
    )
    require(
        bits in (8, 15, 16)
        and scale.ndim == 1
        and scale.size
        and scale.shape == radix.shape
        and np.isfinite(scale).all()
        and (scale > 0).all()
        and np.isfinite(radix).all()
        and (np.floor(radix) == radix).all(),
        "Invalid activation descriptor",
    )
    step = np.exp2(-radix) / scale
    require(np.isfinite(step).all() and (step > 0).all(), "Invalid step size")
    return bits, step


def compare(before, after, node, peaks):
    require(node in before and node in after, "Missing target precision descriptor")
    old_bits, old_step = grid(before[node])
    bits, step = grid(after[node])
    stem_bits, stem_step = grid(after[base.TARGET])
    require(
        old_bits == 8 and step.shape == old_step.shape and peaks.shape == stem_step.shape == (32,),
        "Wrong target or aligned channel count",
    )
    upper = ((1 << (stem_bits - 1)) - 1) * stem_step
    # Check *all* corresponding native nodes, including compiler-inserted skip conversions.
    # The native graph input has neither weights nor a CPU allocation. Keep its
    # entire I/O descriptor fixed and require explicit fields on internal nodes.
    stable = set(before) == set(after) and all(
        (
            pre == after[name]
            if name == "fluorescence"
            else all(
                pre[k] == after[name][k] for k in ("input_node_name", "weight_bitwidth", "cpu_mode")
            )
        )
        and len(pre["output_datapath_bitwidth"]) == len(after[name]["output_datapath_bitwidth"])
        and all(
            b >= a
            for a, b in zip(
                pre["output_datapath_bitwidth"], after[name]["output_datapath_bitwidth"]
            )
        )
        for name, pre in before.items()
    )
    return {
        "stable_topology_weights_and_no_narrowing": stable,
        "effective_target_widening": bits in (15, 16) and bool((step < old_step).all()),
        "aligned_grid_retained": bool(
            (stem_step <= 2**-7).all()
            and np.all(np.remainder(2**-7, stem_step) == 0)
            and (upper >= 127 / 128).all()
        ),
        "all_peaks_in_range": bool(
            np.isfinite(peaks).all() and (peaks >= 0).all() and (peaks <= upper).all()
        ),
    }


def audit(args, parent_args, approval, rows):
    from check_stardist_equalize import verified_artifacts
    from check_stardist_range_pilot import io_info

    from radiation_edge_ai.nasa_bps.training_precision import verify_report

    out = parent_args.output
    driver = SimpleNamespace(
        command=command,
        BIE=BIE,
        TRAINING=base.TRAINING,
        GRAPH=base.GRAPH,
        PLACEMENT=args.placement_sha256,
        PARITY=base.PARITY,
        __file__=str(SCRIPT),
    )
    files, hashes = verified_artifacts(
        parent_args,
        rows,
        protocol(),
        driver,
        POLICY,
        extra(approval, sha(args.output / "admission.json")),
    )
    require(sha(out / "config.json") == base.CONFIG, "Different calibration config")
    precision = verify_report(out / "kneron_flow", files["bie"], "datapath16")
    previous = args.root / "stem-v5-bie"
    before, after = read(previous / "metadata/radix.json"), read(files["radix"])
    _, _, original, peaks, shift, _ = v5.training(args.campaign, args.root / "shared-step.json")
    scaled = np.ldexp(peaks, -shift)
    require(
        original == rows
        and scaled.tolist() == read(parent_args.source / "parity.json")["scaled_training_max"],
        "Changed projected training peaks",
    )
    checks = compare(before, after, approval["node"], scaled)
    checks.update(
        distinct_bie=hashes["bie_sha256"] != sha(previous / base.BIE),
        ordered_io_identical=io_info(previous / base.BIE) == io_info(files["bie"]),
        shape_sources_identical=read(previous / "metadata/SnrShapeInfo.json")
        == read(files["shape"]),
        full_neural=float(read(files["precision_report"])["kdp720/ip_eval/fps"]) > 0,
    )
    old_width, old_step = grid(before[approval["node"]])
    new_width, new_step = grid(after[approval["node"]])
    report = {
        "candidate": ID,
        "phase": "descriptor",
        "effective_precision": {
            "target": approval["node"],
            "bits": [old_width, new_width],
            "step_before": old_step.tolist(),
            "step_after": new_step.tolist(),
            "lost_nodes": sorted(set(before) - set(after)),
            "added_nodes": sorted(set(after) - set(before)),
        },
        "passed": all(checks.values()),
        "checks": checks,
        "precision": precision,
        "evidence": approval,
        "provenance": hashes,
        "checker_sha256": POLICY,
        "worker_sha256": sha(out / "worker.json"),
        "launch_sha256": sha(out / "work/launch.json"),
        "physical_execution": False,
        "bie_inference": False,
        "qualified": False,
    }
    write(args.output / "descriptor.json", report)
    print(checks, sha(args.output / "descriptor.json"))
    return report["passed"]


def run(args):
    require(args.action in ("place", "generate", "check"), "Invalid V6 stage")
    require(args.action == "check" or args.authorize_generation, "Explicit authorization required")
    approval = diagnosis(args)
    src = parent(args.root, args.campaign, args.output)
    rows = base.admit(src)
    fresh = args.output / "placement"
    record = args.output / "admission.json"
    if args.action == "place":
        require(
            {p.name for p in src.source.iterdir()}
            == {"optimized.onnx", "protocol.json", "parity.json"},
            "Unexpected V5 placement source content",
        )
        args.output.mkdir(parents=True, exist_ok=False)
        write(record, approval)
        screen_graph(
            src.source,
            fresh,
            base.TRAINING,
            protocol(),
            v5.PROTOCOL,
            POLICY,
            SCRIPT,
            v5.admission(src.source, base.TRAINING),
        )
        identity = sha(fresh / "screen.json")
        placement(fresh, identity, src.source)
        print("V6 placement", identity)
        return True
    require(read(record) == approval, "Changed diagnosis or target since placement")
    require(args.placement_sha256, "Missing V6 placement hash")
    placement(fresh, args.placement_sha256, src.source)
    if args.action == "generate":
        launch(src, rows)
        return True
    return audit(args, src, approval, rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["worker", base.TRAINING]:
        from screen_stardist_kl720 import worker

        v5.admission(Path("/source"), base.TRAINING)
        sys.exit(worker("place", MODEL_ID))
    if len(sys.argv) == 4 and sys.argv[1] == "--calibrate":
        calibrate(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action", choices=("place", "generate", "check"))
        for key in ("campaign", "root", "follow", "capture", "diagnosis", "output"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--diagnosis-sha256", required=True)
        parser.add_argument("--target", required=True, type=int, choices=TARGETS)
        parser.add_argument("--authorize-generation", action="store_true")
        parser.add_argument("--placement-sha256")
        sys.exit(0 if run(parser.parse_args()) else 1)
