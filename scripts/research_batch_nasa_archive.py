"""Audit research counts against the original physical panel using the exact raw CPU inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware.pretrained_infer import read_plane
from radiation_edge_ai.hardware.pretrained_models import model_record, verified_artifact


def audit(cpu, root, out):
    registered = model_record("spotiflow/general", variant="full_int16_transport")
    panel_path = verified_artifact(registered, "panel", root)
    physical_path = verified_artifact(registered, "physical_panel", root)
    panel = json.loads(panel_path.read_bytes())
    physical = json.loads(physical_path.read_bytes())
    cpu_path = cpu / "receipt.json"
    measured = json.loads(cpu_path.read_bytes())
    if (measured["status"] != "complete" or measured["backend"] != "pytorch"
            or measured["model"] != "spotiflow/general@full_int16_transport"
            or measured["runtime"]["artifacts"]["best.pt"] != physical["checkpoint_sha256"]
            or physical["panel_sha256"] != sha256_file(panel_path) or not physical["passed"]
            or physical["nef_sha256"] != registered["artifacts"]["nef"]["sha256"]):
        raise ValueError("Registered model, engineering panel or completed run identity differed")
    archived = {r["case_id"]: r for r in physical["rows"]}
    selected = [r for r in panel["rows"] if r["role"] == "readout" and r["domain"] == "NASA_53BP1"]
    if [r["item_id"] for r in measured["items"]] != [r["case_id"] for r in selected] or len(selected) != 47:
        raise ValueError("CPU research run is not the pinned 47-case NASA subset")
    rows = []
    for case, selection in zip(measured["items"], selected):
        item_id = case["item_id"]
        usb = archived[item_id]
        tensor_path = panel_path.parent / selection["tensor_path"]
        if (case["image_sha256"] != selection["tiff_sha256"] or case["target_label"] != usb["target_label"]
                or sha256_file(tensor_path) != usb["tensor_sha256"] or usb["tensor_sha256"] != selection["tensor_sha256"]
                or not usb["passed"]):
            raise ValueError(f"Archive tensor, TIFF or target differs for {item_id}")
        tensor = np.load(tensor_path, allow_pickle=False)
        if hashlib.sha256(tensor.tobytes()).hexdigest() != case["tensor_bytes_sha256"]:
            raise ValueError(f"Actual normalized tensor bytes differ for {item_id}")
        mask, mask_sha = read_plane(Path(case["mask"]))
        previous_mask = panel_path.parent / selection["target_mask_path"]
        if (sha256_file(previous_mask) != usb["target_mask_sha256"] or case["mask_sha256"] != mask_sha
                or not np.array_equal(mask, np.load(previous_mask, allow_pickle=False))):
            raise ValueError(f"Target mask differs for {item_id}")
        rows.append({"item_id": item_id, "source_id": case["source_id"], "native_crop": case["crop_count"],
                     "native_target": case["target_count"], "archived_device_crop": usb["physical_counts"]["crop"],
                     "archived_device_target": usb["physical_counts"]["target"],
                     "archived_simulator_crop": usb["reference_counts"]["crop"],
                     "archived_simulator_target": usb["reference_counts"]["target"]})
    out.mkdir(parents=True, exist_ok=False)
    with (out / "counts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "scope": "Read-only comparison to prior KL720 execution", "cases": len(rows),
        "matching_input_tensors_and_masks": len(rows),
        "cpu_receipt_sha256": sha256_file(cpu_path), "physical_receipt_sha256": sha256_file(physical_path),
        "original_utc": physical["started_utc"], "nef_sha256": physical["nef_sha256"],
        "audit_sha256": sha256_file(Path(__file__)), "counts_sha256": sha256_file(out / "counts.csv"),
    }
    for prefix in ("native", "archived_simulator"):
        for endpoint in ("crop", "target"):
            errors = [r["archived_device_"+endpoint] - r[prefix+"_"+endpoint] for r in rows]
            result[prefix+"_vs_archived_device_"+endpoint] = {
                "exact_counts": errors.count(0), "sum_device_minus_reference": sum(errors),
                "maximum_absolute_difference": max(map(abs, errors)),
            }
    (out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "data-root", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(audit(options.native, options.data_root, options.out), indent=2))
