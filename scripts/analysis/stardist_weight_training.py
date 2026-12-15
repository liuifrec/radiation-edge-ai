"""Evaluate the final weight-only trial on the twelve original calibration fields."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import stardist_aligned_training as training
import stardist_weight_trial as trial
from check_stardist_kl720 import runtime
from stardist_bie import load_tensor, policy, read, sha, write
from stardist_stem_equalize import require

from radiation_edge_ai.mnfinder_screen import STAR_FILES


def run(args):
    require(args.authorize and not args.output.exists(), "New authorized training screen required")
    folder = args.experiment / "decoder-v7"
    gate = folder / "descriptor.json"
    require(
        sha(gate) == args.descriptor_sha256 and read(gate)["passed"] is True,
        "Missing or failing final precision descriptor",
    )
    require(read(folder / "admission.json") == trial.admission(args), "Changed admission")
    screen = sha(folder / "placement/screen.json")
    trial.placed(folder / "placement", screen)
    src = trial.previous.parent(args.root, args.campaign, folder)
    rows = trial.base.admit(src)
    actual = trial.audit(args, src, rows, screen, folder)
    require(
        json.loads(json.dumps(actual, allow_nan=False)) == read(gate), "Replayed descriptor differs"
    )
    parent, inputs, members, *_ = trial.previous.v5.training(
        args.campaign, args.root / "shared-step.json"
    )
    path = args.release / "stardist-fluo/thresholds.json"
    require(
        rows == members and sha(path) == STAR_FILES["thresholds.json"],
        "Unexpected panel or thresholds",
    )
    thresholds, limits = read(path), policy()["quantized"]
    session, names = runtime(parent)
    expected = [session.run(names, {"fluorescence": load_tensor(inputs, r)}) for r in rows]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    manifest = out / "training-inputs.json"
    model = src.output / trial.BIE
    write(
        manifest,
        {
            "candidate": trial.ID,
            "descriptor_sha256": args.descriptor_sha256,
            "bie_sha256": actual["provenance"]["bie_sha256"],
            "calibration": rows,
        },
    )
    cmd = training.command(model, inputs, out, rows)
    start = time.monotonic()
    with (out / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    write(
        out / "launch.json",
        {
            "command": cmd,
            "returncode": code,
            "elapsed_seconds": time.monotonic() - start,
            "physical_execution": False,
            "log_sha256": sha(out / "vendor.log"),
        },
    )
    require(
        code == 0
        and sha(manifest) == cmd[-1]
        and sha(model) == actual["provenance"]["bie_sha256"]
        and sha(gate) == args.descriptor_sha256,
        "Failed training simulator or changed model",
    )
    metrics = training.evaluate(out / "raw", cmd[-1], rows, expected, thresholds, limits)
    write(
        out / "training.json",
        {
            "candidate": trial.ID,
            "phase": "training_only_bie",
            "reference": "Unprojected inputs on the frozen FP32 ancestor",
            "parent_sha256": sha(parent),
            "thresholds_sha256": sha(path),
            "descriptor_sha256": args.descriptor_sha256,
            "manifest_sha256": cmd[-1],
            "launch_sha256": sha(out / "launch.json"),
            "script_sha256": sha(Path(__file__)),
            "provenance": actual["provenance"],
            "physical_execution": False,
            "qualified": False,
            **metrics,
        },
    )
    print(metrics["checks"], metrics["pooled"])
    return metrics["training_screen_passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "root", "follow", "experiment", "release", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--descriptor-sha256", required=True)
    parser.add_argument("--authorize", action="store_true", required=True)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
