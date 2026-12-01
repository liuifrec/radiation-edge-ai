"""Verify fresh Spotiflow research results against the original physical NASA witnesses offline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware.deployment_catalogue import SPOT, catalogue
from radiation_edge_ai.hardware.spotiflow_plus import DLL_SHA, raw_frame
from radiation_edge_ai.hardware.spotiflow_replay_io import compare_points
from radiation_edge_ai.research_usb_worker import checked


def authenticated(folder, name, digest):
    path = (folder / name).resolve(strict=True)
    checked(
        folder.resolve() in path.parents and sha256_file(path) == digest, f"File identity differs: {name}"
    )
    return path


def load(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(root, run, stage):
    import kp

    checked(
        kp.core.get_version() == "3.2.0"
        and sha256_file(Path(kp.__file__).parent / "lib/libkplus.dll") == DLL_SHA,
        "Use the registered PLUS environment for offline raw-buffer decoding",
    )
    relative, digest = catalogue()[SPOT]["artifacts"]["physical_panel"]
    archive = authenticated(root, relative, digest)
    original = load(archive)
    witnesses = [r for r in original["rows"] if r["target_label"] is not None]
    checked(
        original["passed"] and len(witnesses) == 47 and all(r["passed"] for r in witnesses),
        "Original physical panel differs",
    )
    if stage == "smoke":
        witnesses = witnesses[:1]
    count = len(witnesses)
    receipt = load(run / "receipt.json")
    physical = load(authenticated(run, "transport/receipt.json", receipt["transport_receipt_sha256"]))
    plan = load(authenticated(run, "inputs/plan.json", receipt["plan_sha256"]))
    measured = table(authenticated(run, "measurements.csv", receipt["outputs"]["measurements.csv"]))
    expected_descriptors = {"input": original["input_descriptor"], "outputs": original["output_descriptors"]}
    checked(
        receipt["status"] == physical["status"] == "complete"
        and receipt["physical_execution"]
        and physical["physical_execution"]
        and receipt["model"] == physical["model"] == plan["model"] == SPOT
        and physical["plan_sha256"] == receipt["plan_sha256"]
        and physical["nef_sha256"] == original["nef_sha256"]
        and physical["model_uploads"] == receipt["model_uploads"] == 1
        and physical["dll_sha256"] == original["plus_dll_sha256"] == DLL_SHA
        and physical["runtime"] == original["plus_version"]
        and physical["model_id"] == original["model_id"]
        and physical["version"] == int(original["model_version"])
        and physical["device"]["kn_number"] == original["device"]["kn_number"]
        and physical["system"]["firmware_version"] == original["system_info"]["firmware_version"]
        and json.dumps(physical["descriptors"], sort_keys=True)
        == json.dumps(expected_descriptors, sort_keys=True),
        "Different deployment, descriptors, or physical execution identity",
    )
    checked(
        all(
            n == count
            for n in (
                len(plan["rows"]),
                len(physical["rows"]),
                len(receipt["items"]),
                len(measured),
                physical["submitted"],
                receipt["completed"],
            )
        ),
        "Incomplete run",
    )
    results = []
    for i, (ref, prepared, packet, case, exported) in enumerate(
        zip(witnesses, plan["rows"], physical["rows"], receipt["items"], measured)
    ):
        key = ref["case_id"]
        checked(
            all(r["item_id"] == key for r in (prepared, packet, case, exported))
            and prepared["input"]["target_label"] == ref["target_label"]
            and prepared["input"]["source_id"] == ref["source_id"]
            and prepared["tensor_sha256"] == ref["tensor_sha256"] == packet["tensor_sha256"]
            and packet["packed_sha256"] == ref["packed_input_sha256"],
            f"Different input for {key}",
        )
        authenticated(run / "inputs", prepared["tensor"], prepared["tensor_sha256"])
        for channel in ("image", "mask"):
            source = prepared["input"][channel]
            authenticated(root, source, prepared["input"][channel + "_sha256"])
        raw = packet["raw"]
        checked(
            raw["header"]
            == {"inference_number": i, "crop_number": 0, "num_output_node": 2, "product_id": 0x720},
            f"Unexpected response sequence for {key}",
        )
        path = authenticated(run / "transport", f"{i:05d}.bin", raw["allocation"]["sha256"])
        checked(
            path.stat().st_size == ref["raw_receive"]["allocation"]["size_bytes"], "Unexpected packet size"
        )
        frame = raw_frame(kp, path.read_bytes())
        words = 0
        for head in ref["signed_transport_outputs"]:
            fixed = kp.inference.generic_inference_retrieve_fixed_node(
                head["device_index"], frame, kp.ChannelOrdering.KP_CHANNEL_ORDERING_CHW
            ).ndarray
            reference = np.load(
                authenticated(archive.parent, head["path"], head["sha256"]), allow_pickle=False
            )
            checked(
                fixed.dtype == reference.dtype == np.int16 and np.array_equal(fixed, reference),
                f"Signed words differ: {key} head {head['device_index']}",
            )
            words += fixed.size
        out = run / f"case-{i:05d}"
        archived_heads = np.load(
            authenticated(archive.parent, ref["raw_heads_path"], ref["raw_heads_sha256"]), allow_pickle=False
        )
        saved = np.load(authenticated(out, "heads.npy", case["files"]["heads.npy"]), allow_pickle=False)
        checked(
            case["files"]["heads.npy"] == packet["output_sha256"]
            and saved.dtype == archived_heads.dtype == np.float32
            and np.array_equal(saved.view(np.uint32), archived_heads.view(np.uint32)),
            f"Different decoded heads: {key}",
        )
        checked(case["overlay"] == f"case-{i:05d}/overlay.png", f"Wrong overlay for {key}")
        authenticated(out, "overlay.png", case["files"]["overlay.png"])
        points = table(authenticated(out, "points.csv", case["files"]["points.csv"]))
        coords = np.array([[float(p["y"]), float(p["x"])] for p in points]).reshape(-1, 2)
        distances = compare_points(coords, np.array(ref["points_yx"]).reshape(-1, 2))
        counts = ref["physical_counts"]
        checked(
            distances["equal_count"]
            and distances["max_coordinate_abs_px"] <= 0.001
            and len(points) == case["crop_count"] == counts["crop"] == int(exported["crop_count"])
            and sum(p["in_target"] == "True" for p in points)
            == case["target_count"]
            == counts["target"]
            == int(exported["target_count"]),
            f"Different exported endpoint: {key}",
        )
        results.append(
            dict(
                item_id=key,
                signed_words=words,
                max_coordinate_abs_px=distances["max_coordinate_abs_px"],
                crop_count=counts["crop"],
                target_count=counts["target"],
            )
        )
    return dict(
        passed=True,
        stage=stage,
        model=SPOT,
        reference_sha256=digest,
        receipt_sha256=sha256_file(run / "receipt.json"),
        model_uploads=1,
        inferences=count,
        rows=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["smoke", "panel"], required=True)
    for name in ("data-root", "run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.data_root, args.run, args.stage)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(f"Passed {result['inferences']} ordered research inputs and endpoints")
