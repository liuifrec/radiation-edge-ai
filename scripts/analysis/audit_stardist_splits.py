"""Audit original, decoded and effective input identity across the StarDist engineering split."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from stardist_bie import ORIGINAL_PARITY, SOURCES, expect, read, sha, write


def pixels(x):
    d = hashlib.sha256()
    d.update(str((x.dtype.str, tuple(x.shape))).encode("ascii"))
    d.update(b"\x00")
    d.update(np.ascontiguousarray(x).tobytes())
    return d.hexdigest()


def audit(root, training, parent, prior, folder):
    from csbdeep.utils import normalize
    from tifffile import imread

    expect(
        sha(training / "source.json") == SOURCES and sha(parent / "parity.json") == ORIGINAL_PARITY,
        "Wrong source inventory or readout",
    )
    sources = read(training / "source.json")["members"]
    originals = read(parent / "parity.json")["fields"]
    gate = read(prior / "inputs.json")
    rows = []
    for role, members, inputs in (
        ("calibration", sources, gate["calibration"]),
        ("readout", originals, gate["readout"]),
    ):
        expect(
            len(members) == len(inputs) == (14 if role == "calibration" else 16), "Incomplete split"
        )
        for m, item in zip(members, inputs):
            if role == "calibration":
                key = m["file"]
                raw = training / key
                source = m["sha256"]
                group = m["source_group"]
            else:
                key = m["field"]
                raw = root / "release/src/mnfinder/test-data" / key
                source = m["source_sha256"]
                group = m["source_group"]
            expect(
                key == item["id"] and source == item["source_sha256"] and sha(raw) == source,
                "Source/manifest identity mismatch",
            )
            img = imread(raw)
            expect(img.ndim == 2 and min(img.shape) >= 320, "Invalid original image geometry")
            y, x = ((s - 320) // 2 for s in img.shape)
            crop = img[y : y + 320, x : x + 320]
            tensor = normalize(crop, 1, 99.8)[None, None]
            staged = prior / item["input"]
            expect(
                sha(staged) == item["input_sha256"]
                and np.array_equal(np.load(staged, allow_pickle=False), tensor),
                "Earlier staged tensor differs from original decoded pixels",
            )
            rows.append(
                {
                    "role": role,
                    "id": key,
                    "source_group": group,
                    "source_sha256": source,
                    "full_shape": list(img.shape),
                    "origin_yx": [y, x],
                    "full_pixels_sha256": pixels(img),
                    "crop_pixels_sha256": pixels(crop),
                    "normalized_sha256": pixels(tensor),
                    "staged_npy_sha256": sha(staged),
                }
            )
    collisions = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            shared = [
                k
                for k in (
                    "source_sha256",
                    "full_pixels_sha256",
                    "crop_pixels_sha256",
                    "normalized_sha256",
                    "staged_npy_sha256",
                )
                if a[k] == b[k]
            ]
            if shared:
                collisions.append(
                    {
                        "left": a["id"],
                        "right": b["id"],
                        "left_role": a["role"],
                        "right_role": b["role"],
                        "left_group": a["source_group"],
                        "right_group": b["source_group"],
                        "equal": shared,
                    }
                )
    excluded = set()
    for c in collisions:
        if {c["left_role"], c["right_role"]} == {"calibration", "readout"}:
            excluded.add(c["left_group"] if c["left_role"] == "calibration" else c["right_group"])
    clean = [r for r in rows if r["role"] == "calibration" and r["source_group"] not in excluded]
    held = [r for r in rows if r["role"] == "readout"]
    for k in (
        "source_sha256",
        "full_pixels_sha256",
        "crop_pixels_sha256",
        "normalized_sha256",
        "staged_npy_sha256",
    ):
        identities = [r[k] for r in clean + held]
        expect(
            len(set(identities)) == len(identities),
            "Duplicate remains after source-group exclusion",
        )
    write(
        folder,
        {
            "source_inventory_sha256": SOURCES,
            "parent_parity_sha256": ORIGINAL_PARITY,
            "prior_inputs_sha256": sha(prior / "inputs.json"),
            "hash_recipe": "SHA256(dtype.str, shape tuple representation, NUL, C-order decoded bytes); original file and NPY digests separately",
            "rows": rows,
            "collisions": collisions,
            "excluded_calibration_groups": sorted(excluded),
            "clean_training_ids": [r["id"] for r in clean],
            "unchanged_test_ids": [r["id"] for r in held],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("root", "training", "parent", "prior", "output"):
        parser.add_argument(p, type=Path)
    a = parser.parse_args()
    audit(a.root, a.training, a.parent, a.prior, a.output)
