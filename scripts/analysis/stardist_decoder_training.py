"""Screen the authenticated v6 BIE on training only. Never open a holdout or load a device."""

import argparse
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import stardist_aligned_training as training
import stardist_decoder_precision as recipe
from check_stardist_equalize import verified_artifacts
from check_stardist_kl720 import runtime
from stardist_bie import load_tensor, policy, read, sha, write
from stardist_stem_equalize import require

from radiation_edge_ai.mnfinder_screen import STAR_FILES

DESCRIPTOR = "ded6a805e184dd9cab93f224140cb41fbe4b01cc424065a4f36289bc3923067c"
PLACEMENT = "2819ee6821ea7d612ee362979f988fd8c199ae02bf5cb02e677d88bfcd711206"
DIAGNOSIS = "16409c465232cc5682d4c1ba1b6881ea5d52b8ba6cfb96a50bc1a0582d415084"


def admit(campaign, root, follow, experiment):
    folder = experiment / "decoder-v6"
    descriptor = folder / "descriptor.json"
    require(sha(descriptor) == DESCRIPTOR, "Expected the original v6 descriptor")
    gate = read(descriptor)
    args = SimpleNamespace(
        campaign=campaign,
        root=root,
        follow=follow,
        capture=experiment / "stardist-cuts",
        diagnosis=experiment / "stardist-cuts.json",
        diagnosis_sha256=DIAGNOSIS,
        target=83,
    )
    approval = recipe.diagnosis(args)
    inputs = recipe.parent(root, campaign, folder)
    rows = recipe.base.admit(inputs)
    recipe.placement(folder / "placement", PLACEMENT, inputs.source)
    generation = inputs.output
    admission = folder / "admission.json"
    require(
        gate["candidate"] == recipe.ID
        and gate["phase"] == "descriptor"
        and gate["passed"] is True
        and len(gate["checks"]) == 8
        and all(v is True for v in gate["checks"].values())
        and gate["qualified"] is gate["physical_execution"] is gate["bie_inference"] is False
        and gate["evidence"] == approval == read(admission)
        and gate["checker_sha256"] == recipe.POLICY
        and gate["worker_sha256"] == sha(generation / "worker.json")
        and gate["launch_sha256"] == sha(generation / "work/launch.json")
        and sha(generation / "config.json") == recipe.base.CONFIG,
        "Unverified precision experiment",
    )
    driver = SimpleNamespace(
        command=recipe.command,
        BIE=recipe.BIE,
        TRAINING=recipe.base.TRAINING,
        GRAPH=recipe.base.GRAPH,
        PLACEMENT=PLACEMENT,
        PARITY=recipe.base.PARITY,
        __file__=str(recipe.SCRIPT),
    )
    files, hashes = verified_artifacts(
        inputs,
        rows,
        recipe.protocol(),
        driver,
        recipe.POLICY,
        recipe.extra(approval, sha(admission)),
    )
    parent, tensors, members, *_ = recipe.v5.training(campaign, root / "shared-step.json")
    require(
        rows == members
        and hashes == gate["provenance"]
        and sha(Path(training.__file__))
        == "f37f972a53ae227afdc3eb5e8d77c87c3dcaf5d0b10852d468cc4689ff004dd8"
        and sha(Path(training.bie.__file__))
        == "aa4f69d840081d4c31a173d0c51595e5e36579a84f5b235dd7ed9e1a051e63e5",
        "Changed calibration, artifact or worker",
    )
    return parent, tensors, rows, files["bie"], hashes


def launch(args):
    require(
        args.authorize_training and not args.output.exists(),
        "Explicit training run in a new folder required",
    )
    parent, inputs, rows, model, hashes = admit(
        args.campaign, args.root, args.follow, args.experiment
    )
    path = args.release / "stardist-fluo/thresholds.json"
    require(sha(path) == STAR_FILES["thresholds.json"], "Changed instance decoder")
    thresholds, limits = read(path), policy()["quantized"]
    session, names = runtime(parent)
    expected = [session.run(names, {"fluorescence": load_tensor(inputs, row)}) for row in rows]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    manifest = out / "training-inputs.json"
    write(
        manifest,
        dict(
            candidate=recipe.ID,
            descriptor_sha256=DESCRIPTOR,
            bie_sha256=hashes["bie_sha256"],
            calibration=rows,
        ),
    )
    cmd = training.command(model, inputs, out, rows)
    start = time.monotonic()
    with (out / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    write(
        out / "launch.json",
        dict(
            command=cmd,
            returncode=code,
            elapsed_seconds=time.monotonic() - start,
            physical_execution=False,
            log_sha256=sha(out / "vendor.log"),
        ),
    )
    require(
        code == 0
        and sha(manifest) == cmd[-1]
        and sha(model) == hashes["bie_sha256"]
        and sha(args.experiment / "decoder-v6/descriptor.json") == DESCRIPTOR,
        "Simulator failed or its bound inputs changed",
    )
    metrics = training.evaluate(out / "raw", cmd[-1], rows, expected, thresholds, limits)
    write(
        out / "training.json",
        dict(
            candidate=recipe.ID,
            phase="training_only_bie",
            reference="Unprojected inputs on the frozen FP32 ancestor",
            parent_sha256=sha(parent),
            thresholds_sha256=sha(path),
            descriptor_sha256=DESCRIPTOR,
            manifest_sha256=cmd[-1],
            launch_sha256=sha(out / "launch.json"),
            script_sha256=sha(Path(__file__)),
            provenance=hashes,
            physical_execution=False,
            qualified=False,
            **metrics,
        ),
    )
    print(metrics["checks"], metrics["pooled"])
    return metrics["training_screen_passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "root", "follow", "experiment", "release", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--authorize-training", action="store_true", required=True)
    raise SystemExit(0 if launch(parser.parse_args()) else 1)
