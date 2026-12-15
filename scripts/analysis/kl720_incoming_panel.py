"""Freeze two finite KL720 panels without running a model or using any timing outcomes."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file as sha
from radiation_edge_ai.efficiency_reference import (
    channels,
    checked,
    endpoint,
    load_reference,
    verify_case,
)
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, SPOT
from radiation_edge_ai.hardware.pretrained_models import model_record, verified_artifact

INDEX = "d6e70003cabecb0a89220aded37e5ae7476230d56957f560b7dc2b7afc8b8e97"
SOURCE = "988b65b8c3d9471e6ecdc33a6152c0a5c655ccde225516470b92f6ed46ed1c09"
MEMBERS = "af2eb73fef3347ef6b0cc4cba1b66e7cdc32f58985b01bdfd45a485680aa508a"
DEVELOPMENT = "029d156250f1b73a6cc2b556b88a8e3b6900366a6a2b36244b699d2d9c43ab01"
LOCATOR = "8aa0047d3f70547d077d3f9d4053cb5ec598b19b9056ff1588337e2b403ab8df"
TRAIN_IDS = ("1135", "0000", "0001", "0002", "0003", "0004", "0005")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def decoded(path):
    """Canonical C-order samples, with shape and little-endian element type recorded separately."""
    from PIL import Image

    with Image.open(path) as image:
        pixels = np.asarray(image)
    pixels = np.ascontiguousarray(pixels, dtype=pixels.dtype.newbyteorder("<"))
    return {
        "shape": list(pixels.shape),
        "dtype": pixels.dtype.str,
        "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
    }, pixels


def references(root, folder, info, key, model):
    path, journal = folder / f"{key}.csv", folder / f"{key}_kl720.json"
    source = root / info["source"]
    checked(
        info["model"] == model
        and sha(path) == info["panel_sha256"]
        and sha(source) == info["source_sha256"],
        "Changed original acquisition manifest",
    )
    deployed = load_reference(journal, info["kl720"], model, "kl720")
    data = read(journal)
    receipt = root / data["source_receipt"]
    checked(sha(receipt) == data["source_receipt_sha256"], "Changed deployed receipt")
    result = read(receipt)
    original = rows(path)
    checked(
        result["model"] == model
        and result["physical_execution"] is True
        and result["backend"] == "kl720"
        and result["status"] == "complete"
        and list(deployed) == info["ids"] == [r["item_id"] for r in original]
        and original == rows(source)[: len(original)],
        "Wrong reference panel",
    )
    return original, deployed


def training(root, anchor):
    base = root / "data/dnai_public_v2"
    checked(sha(base / "SOURCE.txt") == SOURCE, "Changed Zenodo provenance")
    captures = []
    # The original 2.1 GB archive was checked against the published MD5. Bind only
    # these fourteen ordered image and annotation members for fast re-verification.
    joint = hashlib.sha256()
    with zipfile.ZipFile(root / "data/downloads/DNAI_Data_V2.zip") as archive:
        for i, key in enumerate(TRAIN_IDS):
            for role in ("images", "annotations"):
                name = f"zenodo/train/{role}/V0/{key}.png"
                digest = hashlib.sha256(archive.read(name))
                joint.update(digest.digest())
                path = base / "extracted" / name
                checked(sha(path) == digest.hexdigest(), "Changed extracted training PNG")
            image = base / "extracted/zenodo/train/images/V0" / f"{key}.png"
            item = f"train_V0_{key}"
            row = dict(
                anchor,
                item_id=item,
                sample_id=item,
                acquisition_id=key,
                image=str(image),
                image_sha256=sha(image),
            )
            checked(i or row == anchor, "Changed registered training field")
            label, pixels = decoded(path)
            captures.append(
                (
                    row,
                    {
                        "cohort": "train",
                        "annotation": str(path),
                        "annotation_sha256": sha(path),
                        "decoded_annotation": label,
                        "annotated_pixels": int(np.count_nonzero(np.any(pixels != 0, axis=-1))),
                    },
                )
            )
    checked(joint.hexdigest() == MEMBERS, "Different training archive members")
    return captures


def development(root, selected):
    folder = root / "data/nasa_bps_microscopy"
    cohort = folder / "metadata/r1_v2_freeze/r1_v2_development_manifest_100.csv"
    locator = Path(__file__).resolve().parents[2] / "docs/public_demos/nasa_spotiflow_47.csv"
    checked(
        sha(cohort) == DEVELOPMENT
        and hashlib.sha256(locator.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == LOCATOR,
        "Changed NASA development cohort or spot locator",
    )
    members = {r["sample_id"]: r for r in rows(cohort)}
    public = {r["item_id"]: r for r in rows(locator)}
    for item in selected[:7]:
        key = item["item_id"]
        entry, ref = members[key], public[key]
        checked(
            entry["cohort"] == "development"
            and entry["fold_female_role"] == "train"
            and entry["source_name"] == item["source_id"]
            and item["channel"] == "FITC_53BP1"
            and all(item[k] == v for k, v in ref.items() if k not in {"fitc", "mask"}),
            "Unexpected development membership or metadata",
        )
        for channel, role in (("fitc", "image"), ("mask", "mask")):
            filename = entry[channel + "_filename"]
            checked(
                filename == ref[channel]
                and Path(item[role]) == folder / "r1_v2_development/images" / channel / filename,
                "Wrong registered development input",
            )
        yield (
            item,
            {
                k: entry[k]
                for k in (
                    "cohort",
                    "sample_id",
                    "sample_name",
                    "nucleus_key",
                    "plate",
                    "well",
                    "acquisition",
                    "fold_female_role",
                )
            },
        )


def csv_bytes(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf8")


def distinct(members):
    checked(
        len(members)
        == len({m["item_id"] for m in members})
        == len({m["decoded"]["image"]["sha256"] for m in members})
        == 7,
        "Need seven distinct decoded images per route",
    )


def build(root):
    refs = root / "scratch/efficiency_lssr_20261202/refs01"
    checked(sha(refs / "index.json") == INDEX, "Different frozen reference index")
    index = read(refs / "index.json")
    rec = model_record("spotiflow/general", variant="full_int16_transport")
    threshold = verified_artifact(rec, "thresholds.yaml", root)
    values = dict(line.split(":", 1) for line in threshold.read_text().splitlines() if line.strip())
    checked(float(values["prob_thresh_best"]) == rec["threshold"], "Changed released threshold")
    report = {
        "schema": "kl720_incoming_v1",
        "provenance": {
            "reference_index_sha256": INDEX,
            "references": {k: index[k] for k in ("dnai", "spot")},
            "dna_doi": "10.5281/zenodo.18868353",
            "dna_source_sha256": SOURCE,
            "dna_train_members_sha256": MEMBERS,
            "dna_scale": "Registered training resolution 0.26 um/px",
            "nasa_development_sha256": DEVELOPMENT,
            "nasa_spot_locator_sha256": LOCATOR,
            "threshold": rec["threshold"],
            "threshold_sha256": sha(threshold),
            "selection": "Registered anchor, then first six other IDs in V0 numeric order or registered Spotiflow order. No outcome selection.",
            "decoded": "C-order little-endian pixel bytes. Shapes and types are recorded separately.",
        },
    }
    files = {}
    for key, model in (("dnai", DNAI), ("spot", SPOT)):
        original, deployed = references(root, refs, index[key], key, model)
        chosen = training(root, original[0]) if model == DNAI else development(root, original)
        members = []
        for i, (item, source) in enumerate(chosen):
            name = f"{key}-{i:02d}.csv"
            files[name] = csv_bytes([item])
            data = {}
            for role in channels(model):
                path = Path(item[role])
                checked(sha(path) == item[role + "_sha256"], "Source raster changed")
                data[role], pixels = decoded(path)
            if model == DNAI:
                checked(
                    pixels.shape == (1024, 1024, 3)
                    and pixels.dtype == np.uint8
                    and item["pixel_size_um"] == "0.26",
                    "Different DNAi geometry or scale",
                )
            else:
                checked(
                    data["image"]["shape"] == data["mask"]["shape"]
                    and np.any(pixels == int(item["target_label"])),
                    "Target mask mismatch",
                )
            reference = deployed.get(item["item_id"])
            if i == 0 or model == SPOT:
                checked(
                    reference
                    and reference["source_sha256"]
                    == {role: item[role + "_sha256"] for role in channels(model)},
                    "Wrong reference source",
                )
            members.append(
                {
                    "item_id": item["item_id"],
                    "csv": name,
                    "input": item,
                    "decoded": data,
                    "source": source,
                    "reference": reference,
                }
            )
        distinct(members)
        report[key] = members
        files[key + ".csv"] = csv_bytes([m["input"] for m in members])
    report["files"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    return report, files


def verify(root, panel):
    expected, _ = build(Path(root).resolve())
    panel = Path(panel)
    checked(
        read(panel / "manifest.json") == expected
        and all(sha(panel / name) == code for name, code in expected["files"].items()),
        "Manifest or acquisition CSV changed",
    )
    return expected


def prepare(root, panel):
    manifest, files = build(root.resolve())
    panel.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (panel / name).open("xb") as stream:
            stream.write(data)
    with (panel / "manifest.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return verify(root, panel)


def witness(model, item, case, folder, *, packed_sha256):
    """Build the exact verify_case reference schema from one matched physical field."""
    checked(model in (DNAI, SPOT) and item["item_id"] == case["item_id"], "Case identity differs")
    folder = Path(folder)
    required, measurements = endpoint(model)
    if model == DNAI:
        required = required | {"probabilities.npy"}
        windows = read(folder / "windows.json")
        tensors = [row["tensor_bytes_sha256"] for row in windows]
        checked(
            len(windows) == case["windows"] == 9
            and all(
                row["logits_file"] == f"logits/00_{i:02d}_field.npy"
                and row["logits_sha256"] == sha(folder / row["logits_file"])
                for i, row in enumerate(windows)
            ),
            "Different DNAi logits",
        )
    else:
        tensors = [case["tensor_bytes_sha256"]]
    checked(
        len(packed_sha256) == len(tensors)
        and all(
            len(code) == 64 and bytes.fromhex(code).hex() == code
            for code in [*packed_sha256, *tensors]
        ),
        "Invalid tensor or packet hashes",
    )
    reference = {
        "source_sha256": {k: item[k + "_sha256"] for k in channels(model)},
        "tensor_bytes_sha256": tensors,
        "packed_sha256": list(packed_sha256),
        "files": {k: sha(folder / k) for k in sorted(required)},
        "measurements": {k: case[k] for k in sorted(measurements)},
    }
    return verify_case(
        model, "kl720", item, case, folder, reference, packed_sha256=list(packed_sha256)
    )


def check_case(model, item, folder, *, reference=None):
    """Check one complete physical job. New fields without a comparator seed a paired witness."""
    checked(model in ("dnai", "spot"), "Expected dnai or spot")
    route = DNAI if model == "dnai" else SPOT
    count = 9 if route == DNAI else 1
    folder = Path(folder)
    job = read(folder / "receipt.json")
    plan_file = folder / "inputs/plan.json"
    worker_file = folder / "transport/receipt.json"
    plan, worker = read(plan_file), read(worker_file)
    checked(
        job["backend"] == "kl720"
        and job["model"] == plan["model"] == worker["model"] == route
        and job["status"] == worker["status"] == "complete"
        and job["physical_execution"] is True
        and worker["physical_execution"] is True
        and job["total"] == job["completed"] == len(job["items"]) == 1
        and job["submitted"]
        == worker["submitted"]
        == len(worker["rows"])
        == len(plan["rows"])
        == count
        and job["plan_sha256"] == worker["plan_sha256"] == sha(plan_file)
        and job["transport_receipt_sha256"] == sha(worker_file)
        and job["nef_sha256"] == plan["nef_sha256"] == worker["nef_sha256"],
        "Expected one complete KL720 job with matching receipts",
    )
    (source,) = plan["fields"] if route == DNAI else plan["rows"]
    (case,) = job["items"]
    selected = source["input"]
    checked(
        selected["item_id"] == item["item_id"] == case["item_id"]
        and all(str(selected[k]) == str(v) for k, v in item["input"].items()),
        "Manifest metadata or sample changed",
    )
    packets = [reply["packed_sha256"] for reply in worker["rows"]]
    actual = witness(route, selected, case, folder / "case-00000", packed_sha256=packets)
    for i, (row, reply) in enumerate(zip(plan["rows"], worker["rows"])):
        output = "heads.npy" if route == SPOT else f"logits/00_{i:02d}_field.npy"
        checked(
            row["item_id"] == reply["item_id"]
            and row["tensor_sha256"] == reply["tensor_sha256"]
            and row["tensor_bytes_sha256"] == actual["tensor_bytes_sha256"][i]
            and reply["output_sha256"] == actual["files"][output],
            "Plan, reply or exported neural output changed",
        )
    for expected in (item["reference"], reference):
        if expected is not None:
            checked(
                actual == expected,
                "Scientific witness differs from the registered or paired KL720 reference",
            )
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else prepare)(args.root, args.panel)
    print("Verified manifest", sha(args.panel / "manifest.json"))
