"""Require the single shared activation grid and every original descriptor check for v5."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import stardist_aligned as v5
import stardist_aligned_ptq as ptq
from check_stardist_equalize import assess, verified_artifacts
from stardist_bie import read, sha, write
from stardist_stem_equalize import require


def check_grid(result):
    span = result["training_range"]
    result["checks"]["shared_grid_exact"] = span["scale"] == [1] * 32 and span["radix"] == [7] * 32
    result["passed"] = all(result["checks"].values())


def audit(campaign, root):
    plan = v5.protocol()
    details = v5.training(campaign, root / "shared-step.json")
    out = root / "stem-v5-bie"
    args = SimpleNamespace(
        source=root / "stem-v5",
        placement=root / "stem-v5-place",
        parity=root / "stem-v5-fp32/parity.json",
        inputs=details[1],
        output=out,
        training_sha256=ptq.TRAINING,
        placement_sha256=ptq.PLACEMENT,
        parity_sha256=ptq.PARITY,
    )
    rows = ptq.admit(args)
    require(
        rows == details[2]
        and sha(out / "config.json") == ptq.CONFIG
        and read(out / "config.json") == ptq.configuration(),
        "Changed shared-grid configuration or membership",
    )
    files, provenance = verified_artifacts(
        args, rows, plan, ptq, v5.POLICY, {"config_sha256": ptq.CONFIG, "sdk_sha256": ptq.SDK}
    )
    result = assess(campaign, args.source / "optimized.onnx", plan, details, files, provenance)
    result["base_checker_sha256"] = result["checker_sha256"]
    result["checker_sha256"] = sha(Path(__file__))
    check_grid(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "root", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = audit(args.campaign, args.root)
    write(args.output, result)
    print(result["checks"])
    raise SystemExit(0 if result["passed"] else 1)
