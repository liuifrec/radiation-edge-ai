"""Verify a DNAi acquisition from saved raw KL720 packets, field exports and registered references."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.dna_fiber.research_reference_cpu import EVIDENCE, IDENTITIES, PANEL, SHAPE, table
from radiation_edge_ai.dnai_window_origin import REPLAY_ATOL
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, catalogue
from radiation_edge_ai.hardware.spotiflow_plus import CNN_OFFSET, DATA_OFFSET, DLL_SHA, NODE, PRODUCT, PRODUCT_OFFSET
from radiation_edge_ai.hardware.spotiflow_transport import check_device
from radiation_edge_ai.research_assay_batch import GRAPHS, field_preview
from radiation_edge_ai.research_compare import load, member
from radiation_edge_ai.research_manifest import load_acquisitions
from radiation_edge_ai.research_usb_worker import FIELD_OFFSETS, checked, tensor


def decode(raw, sequence):
    """Verify the v3 raw-result ABI against the frozen replay and decode signed CHW logits."""
    size = 3 * 512 * 512
    checked(len(raw) == DATA_OFFSET + size and struct.unpack_from("<2I", raw) == (301933226, len(raw)),
            "Unexpected DNAi packet size or stamp")
    checked(PRODUCT.unpack_from(raw, PRODUCT_OFFSET) == (0x720, sequence, 0, 1)
            and struct.unpack_from("<2I", raw, CNN_OFFSET) == (size, 1), "Wrong DNAi packet sequence or head count")
    node = NODE.unpack_from(raw, CNN_OFFSET + 8)
    checked(node == (0, size, 0, 0, 5, 0, 0, 0, 512, 512, 3, 0, 0, 1065533276),
            "DNAi packet layout, dimensions, radix or scale changed")
    scale = struct.unpack("<f", struct.pack("<I", node[-1]))[0]
    return np.frombuffer(raw, dtype=np.int8, offset=DATA_OFFSET).reshape(SHAPE).astype(np.float32) / np.float32(scale)


def registered(root):
    location, digest = catalogue()[DNAI]["artifacts"]["physical_replay"]
    archive = member(root, location, digest)
    baseline = load(archive)
    directory = archive.parent/"panel"
    compare = load(member(directory, "comparison/comparison.json", baseline["comparison_sha256"]))
    windows = table(member(directory, "per_window.csv", compare["per_window_csv_sha256"]))
    sources = load(member(root, PANEL, IDENTITIES[PANEL]))["records"]
    checked(baseline["status"] == "REPRODUCED" and compare["passed"] and len(windows) == 27,
            "Incomplete registered v3 replay")
    return (baseline["hardware_summary"], {f["sample_id"]: f for f in compare["fields"]},
            {(w["sample_id"], int(w["window_index"])): w for w in windows},
            {r["sample_id"]: r["source_sha256"] for r in sources})


def check_window(run, case_dir, field_index, index, key, window, selected, transport, historical):
    n = len(FIELD_OFFSETS) * field_index + index
    y, x = FIELD_OFFSETS[index]
    checked((selected["field_index"], selected["window_index"], selected["field_id"], selected["y"], selected["x"])
            == (field_index, index, key, y, x) and (window["index"], window["y"], window["x"]) == (index, y, x)
            and selected["item_id"] == transport["item_id"] == f"field-{field_index:05d}-window-{index:02d}"
            and window["inference_number"] == n, "Different DNAi field, window or origin")
    checked(selected["tensor"] == f"input-{n:05d}.npy" and selected["tensor_sha256"] == transport["tensor_sha256"],
            "Different staged and submitted DNAi input")
    array = tensor(run/"inputs"/selected["tensor"], selected["tensor_sha256"], DNAI)
    checked(hashlib.sha256(array.tobytes()).hexdigest() == selected["tensor_bytes_sha256"] == window["tensor_bytes_sha256"],
            "DNAi window tensor values changed")
    # The registered 4W4C8B tile aligns to four channels, with one trailing zero lane.
    packed = np.zeros((512, 512, 4), dtype=np.int8)
    packed[..., :3] = np.clip(np.rint(array[0].transpose(1, 2, 0) * 32), -128, 127)
    checked(hashlib.sha256(packed.tobytes()).hexdigest() == transport["packed_sha256"], "DNAi packed bytes changed")
    raw_hash = transport["raw"]["allocation"]["sha256"]
    checked(raw_hash == window["raw_sha256"] and transport["raw"]["header"] ==
            {"product_id": 0x720, "inference_number": n, "crop_number": 0, "num_output_node": 1}, "Different received packet")
    decoded = decode(member(run/"transport", f"{n:05d}.bin", raw_hash).read_bytes(), n)
    checked(transport["output"] == f"output-{n:05d}.npy" and window["logits_file"] == f"logits/00_{index:02d}_field.npy",
            "Unexpected device or field logit filename")
    received = member(run/"transport", transport["output"], transport["output_sha256"])
    member(case_dir, window["logits_file"], window["logits_sha256"])
    values = np.load(received, allow_pickle=False)
    checked(transport["output_sha256"] == window["logits_sha256"] and values.dtype == np.float32
            and np.array_equal(decoded.view(np.uint32), values.view(np.uint32)), "Exported logits differ from signed packet")
    if historical:
        checked((selected["tensor_sha256"], transport["packed_sha256"], window["logits_sha256"]) ==
                (historical["input_sha256"], historical["packed_sha256"], historical["output_sha256"]),
                "Registered input, packing or physical logits changed")
    return decoded


def field_products(case_dir, preview, decoded_windows):
    """Reapply softmax and Gaussian overlap weighting directly to independently decoded packets."""
    axis = np.arange(512, dtype=np.float64) - 255.5
    gaussian = np.exp(-0.5 * (axis / 64) ** 2)
    weight = np.maximum(1e-3, gaussian[:, None] * gaussian[None, :])
    scores = np.zeros((3, 1024, 1024), dtype=np.float64)
    mass = np.zeros((1024, 1024), dtype=np.float64)
    for (y, x), logits in zip(FIELD_OFFSETS, decoded_windows):
        values = logits[0].astype(np.float64)
        softmax = np.exp(values - values.max(axis=0))
        scores[:, y:y+512, x:x+512] += softmax / softmax.sum(axis=0) * weight
        mass[y:y+512, x:x+512] += weight
    saved = np.load(case_dir/"probabilities.npy", allow_pickle=False)
    checked(saved.shape == (1, 3, 1024, 1024) and saved.dtype == np.float32, "Invalid stitched probabilities")
    error = float(np.max(np.abs((scores/mass).astype(np.float32) - saved[0])))
    checked(error <= REPLAY_ATOL, "Saved probabilities differ from independently stitched signed logits")
    padded = np.pad(np.argmax(saved[0], axis=0).astype(np.uint8), 1)
    mask = np.maximum.reduce([padded[y:y+1024, x:x+1024] for y in range(3) for x in range(3)])
    checked(np.array_equal(mask, np.asarray(Image.open(case_dir/"classes.png"))), "Exported class map changed")
    rgb = np.array(preview)
    foreground = mask > 0
    colors = np.array([[0,0,0], [255,158,63], [64,209,204]], dtype=np.uint8)
    rgb[foreground] = np.rint(.35 * rgb[foreground] + .65 * colors[mask[foreground]]).astype(np.uint8)
    checked(np.array_equal(rgb, np.asarray(Image.open(case_dir/"overlay.png"))), "Exported field overlay changed")
    return error


def registered_field(root, case_dir, key, reference):
    folder = root/EVIDENCE/key
    mask = np.array(Image.open(case_dir/"classes.png"))
    original = member(folder, "physical_kl720_segmentation_class_ids.png", reference["frozen_mask_hashes"]["physical_kl720"])
    checked(np.array_equal(mask, np.asarray(Image.open(original))), "Registered field class map changed")
    probs = np.load(case_dir/"probabilities.npy", allow_pickle=False)
    checked(probs.shape == (1, 3, 1024, 1024) and probs.dtype == np.float32, "Invalid stitched probabilities")
    with np.load(member(folder, "physical_kl720_stitched_probabilities.npz", reference["frozen_physical_probability_sha256"])) as old:
        shift = float(np.max(np.abs(probs[0] - old["probabilities"])))
    checked(shift <= reference["physical_probability_replay_limit"], "Stitched probabilities exceeded replay limit")
    actual = table(case_dir/"fibers.csv")
    valid = [f for f in reference["physical_instances"] if f["valid_index"] is not None]
    checked(len(actual) == len(valid) and all(f["Valid"] == "True" for f in actual), "Registered fiber count changed")
    for exported, frozen in zip(actual, valid):
        np.testing.assert_allclose([float(exported[k]) for k in ("First analog (µm)", "Second analog (µm)", "Ratio")],
                                   [frozen[k] for k in ("red_length_um", "green_length_um", "green_red_ratio")],
                                   rtol=1e-13, atol=1e-13)
    return {"registered_logits_bit_exact": 9, "max_abs_probability_shift": shift,
            "class_pixels_changed": 0, "matched_fiber_measurements": len(valid)}


def compare_cpu(cpu_dir, receipt, index, case_dir, row, windows):
    item = receipt["items"][index]
    folder = cpu_dir/f"case-{index:05d}"
    case = load(member(folder, "case.json", item["case_sha256"]))
    checked(case["input"] == row and case["model_sha256"] == GRAPHS[DNAI][1]
            and case["valid_fibers"] == item["valid_fibers"], "FP512 graph, acquisition or fiber count changed")
    original = load(member(folder, "windows.json", case["files"]["windows.json"]))
    checked([w["tensor_bytes_sha256"] for w in original] == [w["tensor_bytes_sha256"] for w in windows],
            "CPU and KL720 received different normalized inputs")
    left = np.asarray(Image.open(member(folder, "classes.png", case["files"]["classes.png"])))
    right = np.asarray(Image.open(case_dir/"classes.png"))
    checked(left.shape == right.shape == (1024, 1024), "Different comparator field geometry")
    return {"fp512_valid_fibers": case["valid_fibers"], "different_fp512_class_pixels": int(np.count_nonzero(left != right))}


def verify(root, run, source, stage, cpu_dir=None):
    original, refs, frozen, source_hashes = registered(root)
    acquisitions = load_acquisitions(source, DNAI)
    keys = [r["item_id"] for r in acquisitions]
    if stage in ("smoke", "panel"):
        checked(keys == (list(refs)[:1] if stage == "smoke" else list(refs)), "Different registered field membership/order")
    host = load(run/"receipt.json")
    worker = load(member(run, "transport/receipt.json", host["transport_receipt_sha256"]))
    plan = load(member(run, "inputs/plan.json", host["plan_sha256"]))
    measures = table(member(run, "measurements.csv", host["outputs"]["measurements.csv"]))
    count = len(keys) * len(FIELD_OFFSETS)
    checked(host["status"] == worker["status"] == "complete" and host["physical_execution"] and worker["physical_execution"]
            and host["model"] == worker["model"] == plan["model"] == DNAI and worker["plan_sha256"] == host["plan_sha256"]
            and host["nef_sha256"] == worker["nef_sha256"] == plan["nef_sha256"] == original["nef_sha256"]
            and (worker["model_id"], worker["version"]) == (original["model_id"], original["model_version"])
            and worker["runtime"] == original["runtime"]["plus_version"] and worker["dll_sha256"] == DLL_SHA,
            "Different DNAi deployment or incomplete execution")
    check_device(worker["device"], worker["system"], original["system_info"]["firmware_version"],
                 expected_kn=int(original["device"]["kn_number"], 0))
    checked(host["model_uploads"] == worker["model_uploads"] == 1
            and host["total"] == host["completed"] == len(host["items"]) == len(plan["fields"]) == len(measures) == len(keys)
            and host["submitted"] == worker["submitted"] == len(worker["rows"]) == len(plan["rows"]) == count,
            "Incomplete field, upload or submission counts")
    cpu = load(cpu_dir/"receipt.json") if cpu_dir else None
    if cpu_dir:
        checked(cpu["status"] == "complete" and cpu["model"] == DNAI and cpu["backend"] == "cpu_onnx"
                and cpu["physical_execution"] is False and cpu["runtime"]["graph_sha256"] == GRAPHS[DNAI][1]
                and len(cpu["items"]) == len(keys), "Expected matching completed FP512 research batch")
    results = []
    for i, (row, item) in enumerate(zip(acquisitions, host["items"])):
        key, case_dir = row["item_id"], run/f"case-{i:05d}"
        case = load(member(case_dir, "case.json", item["case_sha256"]))
        checked(case == {k:v for k,v in item.items() if k != "case_sha256"} and
                case["input"] == plan["fields"][i]["input"] == row and case["item_id"] == measures[i]["item_id"] == key,
                "Different acquisition or case record")
        if stage != "field":
            checked(row["image_sha256"] == source_hashes[key], "Registered original image changed")
        for name in ("windows.json", "fibers.csv", "classes.png", "overlay.png", "probabilities.npy"):
            member(case_dir, name, case["files"][name])
        windows = load(case_dir/"windows.json")
        checked(len(windows) == case["windows"] == len(FIELD_OFFSETS)
                and len(table(case_dir/"fibers.csv")) == int(measures[i]["valid_fibers"]) == case["valid_fibers"],
                "Exported field count differs from case record")
        preview = field_preview(row)
        decoded = []
        for j, window in enumerate(windows):
            n = i * len(FIELD_OFFSETS) + j
            historical = frozen[key, j] if stage != "field" else None
            decoded.append(check_window(run, case_dir, i, j, key, window, plan["rows"][n], worker["rows"][n], historical))
        result = {"item_id": key, "image_sha256": row["image_sha256"], "valid_fibers": case["valid_fibers"],
                  "raw_windows_decoded_bit_exact": len(windows),
                  "restitch_max_abs_probability_shift": field_products(case_dir, preview, decoded)}
        if stage != "field":
            result.update(registered_field(root, case_dir, key, refs[key]))
        if cpu_dir:
            result.update(compare_cpu(cpu_dir, cpu, i, case_dir, row, windows))
        results.append(result)
    return {"passed": True, "stage": stage, "receipt_sha256": sha256_file(run/"receipt.json"),
            "registered_receipt_sha256": catalogue()[DNAI]["artifacts"]["physical_replay"][1],
            "cpu_receipt_sha256": sha256_file(cpu_dir/"receipt.json") if cpu_dir else None,
            "model_uploads": 1, "inferences": count, "fields": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-root", "run", "input", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "panel", "field"), required=True)
    parser.add_argument("--cpu-run", type=Path, help="Matched original FP512 acquisition for a descriptive comparison")
    args = parser.parse_args()
    report = verify(args.data_root, args.run, args.input, args.stage, args.cpu_run)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Verified {report['inferences']} DNAi windows across {len(report['fields'])} fields")
