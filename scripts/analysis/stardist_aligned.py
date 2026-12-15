"""Check a power-of-two aligned StarDist stem with a fixed shared activation step."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import stardist_stem_equalize as stem
from stardist_stem_equalize import require, sha

PROTOCOL = stem.ROOT / "docs/STARDIST_ALIGNED_V5.json"
POLICY = "e7b3cfdcaf45b8db33d8dc84debe37ce6e8625a55fb1d27589d87bf14cafab5b"


def protocol():
    raw = PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == POLICY, "Changed v5 protocol")
    return json.loads(raw)


def training(campaign, sensitivity):
    from stardist_bie import read
    from stardist_shared_step import aligned_grid

    plan = protocol()
    require(sha(sensitivity) == plan["sensitivity_sha256"], "Wrong training sensitivity")
    data = read(sensitivity)
    graph, inputs, rows, peaks, _, desc = stem.training(campaign, plan)
    step, gain = aligned_grid(peaks)
    require(
        data["training_screen_passed"] is True
        and data["unmodified_cut_bitwise"] is True
        and data["graph_sha256"] == sha(graph)
        and data["gain_exponents"] == gain.tolist()
        and data["step"] == step == 2**-7
        and np.array_equal(data["peaks"], peaks)
        and [(r["id"], r["input_sha256"]) for r in rows]
        == [(r["id"], r["input_sha256"]) for r in data["fields"]],
        "Shared-step sensitivity differs from training data",
    )
    return graph, inputs, rows, peaks, -gain, desc


def admission(source, receipt_sha256):
    path = source / "parity.json"
    require(sha(path) == receipt_sha256, "Wrong training receipt")
    evidence = json.loads(path.read_bytes())
    require(
        evidence["physical_execution"] is False
        and evidence["training_only"] is True
        and len(evidence["shift_bits"]) == 32
        and max(evidence["shift_bits"]) == 0
        and min(evidence["shift_bits"]) == -7
        and max(evidence["scaled_training_max"]) <= 127 / 128,
        "Unexpected aligned channels",
    )
    return stem.verified_training(evidence, source, protocol(), {(POLICY, sha(Path(__file__)))})


def compare(args):
    require(args.authorize_readout, "Explicit readout authorization required")
    import onnx
    from stardist_equalize_fp32 import compare_panel, placement

    plan = protocol()
    report = admission(args.source, args.training_sha256)
    digest = report["graph_sha256"]
    placement(args.placement, args.placement_sha256, digest, args.training_sha256, plan)
    parent, inputs, rows, _, shift, _ = training(args.campaign, args.sensitivity)
    model = onnx.load(str(parent))
    changed = stem.transform(model, shift, plan["target"])
    require(
        digest != sha(parent)
        and report["shift_bits"] == shift.tolist()
        and report["changed_constants"] == changed
        and [(r["id"], r["input_sha256"]) for r in report["fields"]]
        == [(r["id"], r["input_sha256"]) for r in rows]
        and model == onnx.load(str(args.source / "optimized.onnx")),
        "Different transformation or training membership",
    )
    return compare_panel(args, digest, inputs, plan, POLICY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    for key in ("campaign", "release", "sensitivity", "output"):
        prep.add_argument(key, type=Path)
    place = actions.add_parser("place")
    place.add_argument("source", type=Path)
    place.add_argument("output", type=Path)
    place.add_argument("receipt_sha256")
    actions.add_parser("worker").add_argument("receipt_sha256")
    fp = actions.add_parser("fp32")
    for key in ("campaign", "release", "sensitivity", "source", "placement", "output"):
        fp.add_argument(key, type=Path)
    fp.add_argument("--training-sha256", required=True)
    fp.add_argument("--placement-sha256", required=True)
    fp.add_argument("--authorize-readout", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        stem.prove_training(
            args.release,
            args.output,
            protocol(),
            POLICY,
            Path(__file__),
            training(args.campaign, args.sensitivity),
        )
    elif args.action == "place":
        stem.screen_graph(
            args.source,
            args.output,
            args.receipt_sha256,
            protocol(),
            PROTOCOL,
            POLICY,
            Path(__file__),
            admission(args.source, args.receipt_sha256),
        )
    elif args.action == "worker":
        from screen_stardist_kl720 import worker

        admission(Path("/source"), args.receipt_sha256)
        sys.exit(worker("place", protocol()["model_id"]))
    else:
        sys.exit(0 if compare(args) else 1)
