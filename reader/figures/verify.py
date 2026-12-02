"""Verify published numerical results, optionally requiring identical graphics bytes."""

import argparse
import hashlib
import json
from pathlib import Path


def normalized(value):
    if isinstance(value, float):
        # A tagged value preserves the distinction between measured numbers and IDs.
        return {"float_10_significant_digits": format(value, ".10g")}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    return value


def numeric_hash(source):
    canonical = json.dumps(normalized(json.loads(source)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf8")).hexdigest()


def verify(out, exact=False):
    expected = json.loads(Path(__file__).with_name("expected.json").read_bytes())
    for fig, reference in expected["figures"].items():
        base = out / fig
        data = base.with_suffix(".json").read_bytes()
        if numeric_hash(data) != reference["scientific_sha256"]:
            raise ValueError(f"{fig}: plotted values, scientific unit or membership differs")
        for ext in (".png", ".pdf", ".json"):
            content = base.with_suffix(ext).read_bytes()
            if not content:
                raise ValueError(f"{fig}{ext} is empty")
            if exact and hashlib.sha256(content).hexdigest() != reference[ext[1:] + "_sha256"]:
                raise ValueError(f"{fig}{ext} differs from the pinned rendering")
    return len(expected["figures"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--exact", action="store_true", help="also check all 18 original file hashes"
    )
    args = parser.parse_args()
    n = verify(args.out, args.exact)
    print(f"{n} figures verified" + (" with exact bytes" if args.exact else " numerically"))
