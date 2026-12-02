"""Authenticate the primary evidence indexed by each public reviewer claim.

With RADEDGE_DATA_ROOT (or --data-root) the full index is required. Use
--public-only for a checkout containing only public material. The printed
measurement pointer locates the evidence within the authenticated file.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MATRIX = REPO / "docs/reviewer_revision/CLAIM_EVIDENCE_MATRIX.csv"


def verify(rows, repo, data, claim=None, public_only=False):
    if not rows or len({r["claim_id"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty index with one row per claim")
    selected = [r for r in rows if claim is None or r["claim_id"] == claim]
    if not selected:
        raise ValueError(f"Unknown claim {claim!r}")
    verified = {}
    count, omitted = 0, 0
    for row in selected:
        anchors = [(row["artifact_root"], row["artifact"], row["sha256"])]
        if row["support_artifact"]:
            anchors.append((row["support_root"], row["support_artifact"], row["support_sha256"]))
        for root, name, expected in anchors:
            if root not in ("repo", "data"):
                raise ValueError(f"Unknown artifact root {root!r}")
            if root == "data" and public_only:
                omitted += 1
                continue
            if root == "data" and data is None:
                raise ValueError("Set RADEDGE_DATA_ROOT or --data-root, or request --public-only")
            base = (repo if root == "repo" else data).resolve(strict=True)
            path = (base / name).resolve(strict=True)
            if base not in path.parents or not path.is_file():
                raise ValueError(f"Evidence path outside its root or missing: {name}")
            if path not in verified:
                verified[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            if verified[path] != expected:
                raise ValueError(f"Digest mismatch for {row['claim_id']} ({name})")
            location = "  " + row["evidence_location"] if name == row["artifact"] else ""
            print(f"{row['claim_id']}  {name}{location}")
            count += 1
    if not count:
        raise ValueError("The selected claims require their external data artifacts")
    print(f"Verified {count} anchors in {len(verified)} distinct files. "
          f"Omitted {omitted} external anchors under public-only selection.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--claim", help="Read one claim ID from the matrix")
    p.add_argument("--data-root", type=Path, default=os.environ.get("RADEDGE_DATA_ROOT"))
    p.add_argument("--public-only", action="store_true", help="Check only repository evidence")
    a = p.parse_args()
    with MATRIX.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    verify(rows, REPO, a.data_root, a.claim, a.public_only)


if __name__ == "__main__":
    main()
