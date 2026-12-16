"""Compare two completed research acquisitions case by case and preserve both source receipts."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from .audit_utils import sha256_file
from .hardware.deployment_catalogue import NASA, RESNET16, SPOT, catalogue
from .hardware.pretrained_models import model_record, verified_artifact
from .hardware.spotiflow_plus import DLL_SHA
from .hardware.spotiflow_transport import check_device
from .research_assay_batch import GRAPHS
from .research_session_proof import verified_start
from .research_batch import _json, _table
from .research_manifest import META
from .research_usb_worker import MODEL_IDS, checked, neural16, tensor


def member(folder, name, digest):
    path = (folder / name).resolve(strict=True)
    checked(
        folder.resolve() in path.parents and sha256_file(path) == digest,
        f"Changed or escaping result file: {name}",
    )
    return path


def load(path):
    return json.loads(path.read_bytes())


def records(folder, data_root):
    receipt = load(folder / "receipt.json")
    model, backend = receipt["model"], receipt["backend"]
    checked(
        receipt.get("status") == "complete"
        and model in (NASA, RESNET16, SPOT)
        and receipt["completed"] == receipt["total"] == len(receipt["items"]) > 0,
        "Expected a complete research batch",
    )
    is_usb = backend == "kl720"
    plan_file = "inputs/plan.json" if is_usb else "plan.json"
    plan = load(member(folder, plan_file, receipt["plan_sha256"]))
    checked(plan["model"] == model, "Receipt and plan select different models")
    transport = []
    if is_usb:
        checked(receipt.get("transport_receipt_sha256"), "Missing KL720 transport receipt hash")
        registered = catalogue()[model]["artifacts"]["nef"][1]
        device = load(member(folder, "transport/receipt.json", receipt["transport_receipt_sha256"]))
        start = verified_start(device, receipt)
        checked(
            receipt["schema"] == "research_usb_measurements_v1"
            and plan["schema"] == "research_usb_inputs_v1"
            and receipt["physical_execution"] is True
            and device["physical_execution"] is True
            and device.get("schema", "research_usb_batch_v1") == "research_usb_batch_v1"
            and device["status"] == "complete"
            and start is not None
            and device["runtime"] == "3.2.0"
            and device["dll_sha256"] == DLL_SHA
            and device["model"] == model
            and device["model_id"] == MODEL_IDS[model]
            and device["plan_sha256"] == receipt["plan_sha256"]
            and device["nef_sha256"] == receipt["nef_sha256"] == plan["nef_sha256"] == registered,
            "Missing or mismatched physical model and transport provenance",
        )
        spot = model_record("spotiflow/general", variant="full_int16_transport")
        witness = load(verified_artifact(spot, "physical_smoke", data_root))
        check_device(
            device["device"],
            device["system"],
            witness["system_info"]["firmware_version"],
            expected_kn=int(str(witness["device"]["kn_number"]), 0),
        )
        inputs = [r["input"] for r in plan["rows"]]
        transport = device["rows"]
        checked(len(transport) == len(inputs), "Incomplete physical transport membership")
        identity = {
            "nef_sha256": registered,
            "model_id": device["model_id"],
            "runtime": device["runtime"],
            "physical_receipt_sha256": receipt["transport_receipt_sha256"],
        }
    elif model == SPOT:
        checked(
            receipt["schema"] == plan["schema"] == 1
            and backend == plan["backend"]
            and backend in ("onnx", "pytorch"),
            "Unrecognized Spotiflow CPU batch",
        )
        released = model_record("spotiflow/general", variant="full_int16_transport")
        runtime = receipt["runtime"]
        checked(
            runtime["weights_sha256"] == released["artifacts"]["best.pt"]["sha256"]
            and runtime["threshold"] == released["threshold"]
            and runtime["artifacts"]["thresholds.yaml"] == released["artifacts"]["thresholds.yaml"]["sha256"]
            and (
                backend != "onnx" or runtime["artifacts"]["onnx"] == released["artifacts"]["onnx"]["sha256"]
            ),
            "Different Spotiflow release",
        )
        identity = runtime
        inputs = plan["items"]
    else:
        digest = GRAPHS[model][1]
        checked(
            receipt["schema"] == "research_acquisition_measurements_v2"
            and backend == plan["backend"] == "cpu_onnx"
            and plan["schema"] == "research_acquisitions_v2"
            and plan["model_sha256"] == digest
            and receipt["physical_execution"] is False,
            "Different registered burden model or mode",
        )
        sessions = [a["runtime"] for a in receipt["attempts"] if a["model_loads"]]
        checked(
            sessions
            and all(
                s["graph_sha256"] == digest and s["provider"] == ["CPUExecutionProvider"] for s in sessions
            ),
            "Unverified CPU graph identity",
        )
        identity = {"graph_sha256": digest, "sessions": sessions}
        inputs = plan["rows"]
    exports = receipt.get("exports", receipt.get("outputs", {}))
    member(folder, "measurements.csv", exports["measurements.csv"])
    checked(len(inputs) == len(receipt["items"]), "Different plan and receipt membership")
    data = {}
    for i, (row, item) in enumerate(zip(inputs, receipt["items"])):
        key = row["item_id"]
        checked(key == item["item_id"] and key not in data, "Duplicate or reordered result")
        name = f"items/{i:05d}" if model == SPOT and not is_usb else f"case-{i:05d}"
        directory = (folder / name).resolve(strict=True)
        checked(folder in directory.parents, "Case directory escapes run")
        overlay = member(directory, "overlay.png", item["files"]["overlay.png"])
        array_name = "heads.npy" if model == SPOT else "burden.npy"
        array = member(directory, array_name, item["files"][array_name])
        if not is_usb:
            case = (
                load(member(directory, "case.json", item["case_sha256"]))
                if item.get("case_sha256")
                else load(directory / "case.json")
            )
            checked(all(item.get(k) == v for k, v in case.items()), "Case record differs from batch receipt")
        if is_usb:
            sealed, measured = plan["rows"][i], transport[i]
            checked(
                sealed["item_id"] == measured["item_id"] == key
                and sealed["tensor"] == f"input-{i:05d}.npy"
                and sealed["tensor_sha256"] == measured["tensor_sha256"],
                "Different physical input",
            )
            prepared = tensor(
                member(folder / "inputs", sealed["tensor"], sealed["tensor_sha256"]),
                sealed["tensor_sha256"],
                model,
            )
            checked(
                hashlib.sha256(prepared.tobytes()).hexdigest() == sealed["tensor_bytes_sha256"],
                "Sealed tensor values differ from the recorded input",
            )
            if model == RESNET16:
                checked(
                    hashlib.sha256(neural16.input_buffer(prepared)).hexdigest() == measured["packed_sha256"],
                    "Packed ResNet input differs from the physical batch",
                )
            raw = measured["raw"]
            header = raw["header"]
            checked(
                header
                == {
                    "product_id": 0x720,
                    "inference_number": start + i,
                    "crop_number": 0,
                    "num_output_node": 2 if model == SPOT else 1,
                },
                "Different physical response sequence or heads",
            )
            member(folder / "transport", f"{i:05d}.bin", raw["allocation"]["sha256"])
            checked(
                measured["output"] == f"output-{i:05d}.npy"
                and measured["output_sha256"] == item["files"][array_name],
                "Exported result differs from received device tensor",
            )
            member(folder / "transport", measured["output"], measured["output_sha256"])
        tensor_hash = item["tensor_bytes_sha256" if model == SPOT else "input_bytes_sha256"]
        if is_usb:
            checked(sealed["tensor_bytes_sha256"] == tensor_hash, "Host-to-device tensor binding changed")
        metadata = (
            ("image_sha256", "mask_sha256", "target_label", "source_id", "condition", "channel")
            if model == SPOT
            else ("fitc_sha256", "dapi_sha256", *META)
        )
        if model == SPOT:
            checked(all(item[k] == row[k] for k in metadata), "Spot point results refer to different inputs")
            points = member(directory, "points.csv", item["files"]["points.csv"])
            with points.open(encoding="utf-8", newline="") as stream:
                point_rows = list(csv.DictReader(stream))
            target = (
                None if row["target_label"] is None else sum(p["in_target"] == "True" for p in point_rows)
            )
            checked(
                all(p["item_id"] == key for p in point_rows)
                and len(point_rows) == item["crop_count"]
                and target == item["target_count"],
                "Point table differs from reported counts",
            )
        elif not is_usb:
            checked(item["input"] == row, "Burden measurements refer to different inputs")
        data[key] = {
            "signature": {k: row[k] for k in metadata},
            "tensor": tensor_hash,
            "array": array,
            "item": item,
            "overlay": overlay,
        }
        if model == SPOT:
            positions = np.array([[float(p["y"]), float(p["x"])] for p in point_rows]).reshape(-1, 2)
            checked(np.isfinite(positions).all(), "Nonfinite point coordinates")
            data[key]["positions"] = positions
    return model, backend, identity, data


def nearest_distances(left, right):
    """Symmetric nearest-point distances in raw image pixels, with no decision threshold."""
    if not len(left) or not len(right):
        return (0.0, 0.0) if not len(left) and not len(right) else (None, None)
    distances = []
    for source, target in ((left, right), (right, left)):
        for start in range(0, len(source), 32):
            deltas = source[start : start + 32, None, :] - target[None, :, :]
            distances.extend(np.sqrt(np.min(np.sum(deltas * deltas, axis=2), axis=1)))
    return float(np.mean(distances)), float(np.max(distances))


def paired_figure(left, right, path, labels):
    frames = []
    for file in (left, right):
        with Image.open(file) as image:
            frame = image.convert("RGB")
        frame.thumbnail((768, 768))
        frames.append(frame)
    width = max(f.width for f in frames)
    height = max(f.height for f in frames)
    panel = Image.new("RGB", (2 * width + 8, height + 28), "white")
    draw = ImageDraw.Draw(panel)
    for i, frame in enumerate(frames):
        x = i * (width + 8)
        draw.text((x + 4, 5), labels[i], fill="black")
        panel.paste(frame, (x, 28))
    panel.save(path)


def compare(left, right, out, data_root, left_sha256=None, right_sha256=None):
    started = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    root = Path(data_root).resolve(strict=True)
    left, right = (Path(p).resolve(strict=True) for p in (left, right))
    out = Path(out).resolve()
    checked(
        left != right
        and root in left.parents
        and root in right.parents
        and root in out.parents
        and out not in (left, right)
        and left not in out.parents
        and right not in out.parents,
        "Choose two research runs and a fresh external comparison directory",
    )
    for folder, expected in ((left, left_sha256), (right, right_sha256)):
        if expected:
            checked(
                sha256_file(folder / "receipt.json") == expected, "Selected research receipt SHA256 differs"
            )
    A, B = records(left, root), records(right, root)
    model, back_a, identity_a, first = A
    _, back_b, identity_b, second = B
    checked(model == B[0] and back_a != back_b, "Choose different backends of the same model")
    checked(first.keys() == second.keys(), "Runs have different case membership")
    for key, a in first.items():
        checked(
            a["signature"] == second[key]["signature"] and a["tensor"] == second[key]["tensor"],
            "Inputs, normalized tensors, sample membership or channel metadata differ: " + key,
        )
    out.mkdir(parents=True, exist_ok=False)
    state = {
        "schema": "research_side_by_side_v1",
        "model": model,
        "status": "started",
        "items": [],
        "outputs": {},
        "scope": "descriptive same-acquisition comparison",
        "model_advancement_decision": False,
        "started_utc": started_utc,
        "comparison_code_sha256_lf": hashlib.sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "delta_definition": "right minus left",
        "endpoint_units": "spots per crop or labeled target" if model == SPOT else "foci/nucleus",
        "left": {
            "backend": back_a,
            "path": str(left),
            "receipt_sha256": sha256_file(left / "receipt.json"),
            "identity": identity_a,
        },
        "right": {
            "backend": back_b,
            "path": str(right),
            "receipt_sha256": sha256_file(right / "receipt.json"),
            "identity": identity_b,
        },
    }
    rows = []
    try:
        for index, (key, a) in enumerate(first.items()):
            b = second[key]
            arrays = [np.load(side["array"], allow_pickle=False) for side in (a, b)]
            expected = (1, 4, 128, 128) if model == SPOT else (1, 1)
            checked(
                all(
                    v.dtype == np.float32
                    and np.isfinite(v).all()
                    and (v.shape == expected if model == SPOT else v.size == 1)
                    for v in arrays
                ),
                "Invalid comparison output",
            )
            result = {
                "item_id": key,
                "source_id": a["signature"]["source_id"],
                "left_backend": back_a,
                "right_backend": back_b,
                "tensor_sha256": a["tensor"],
            }
            for side, backend, label in ((a, back_a, "left"), (b, back_b, "right")):
                timing = (
                    "send_receive_ms"
                    if backend == "kl720"
                    else ("backend_ms" if model == SPOT else "neural_ms")
                )
                result[label + "_" + ("usb_round_trip_ms" if backend == "kl720" else "cpu_forward_ms")] = (
                    side["item"][timing]
                )
            if model == SPOT:
                diff = np.abs(arrays[1].astype(np.float64) - arrays[0])
                mean_px, max_px = nearest_distances(a["positions"], b["positions"])
                result.update(
                    crop_count_left=a["item"]["crop_count"],
                    crop_count_right=b["item"]["crop_count"],
                    crop_count_delta=b["item"]["crop_count"] - a["item"]["crop_count"],
                    target_count_left=a["item"]["target_count"],
                    target_count_right=b["item"]["target_count"],
                    target_count_delta=None
                    if a["item"]["target_count"] is None
                    else b["item"]["target_count"] - a["item"]["target_count"],
                    raw_head_mean_abs=diff.mean().item(),
                    symmetric_nearest_mean_px=mean_px,
                    symmetric_nearest_max_px=max_px,
                    raw_head_max_abs=diff.max().item(),
                )
            else:
                va, vb = (float(v.item()) for v in arrays)
                checked(
                    va == a["item"]["latent_burden"] and vb == b["item"]["latent_burden"],
                    "Exported scalar differs from original result",
                )
                result.update(
                    sample_id=a["signature"]["sample_id"],
                    foci_per_nucleus_left=va,
                    foci_per_nucleus_right=vb,
                    foci_per_nucleus_delta=vb - va,
                )
            filename = f"paired-{index:05d}.png"
            paired_figure(a["overlay"], b["overlay"], out / filename, (back_a, back_b))
            state["outputs"][filename] = sha256_file(out / filename)
            state["items"].append({"item_id": key, "overlay": filename})
            rows.append(result)
        _table(out / "measurements.csv", list(rows[0]), rows)
        state["outputs"]["measurements.csv"] = sha256_file(out / "measurements.csv")
        if model != SPOT:
            grouped = {}
            for row in rows:
                grouped.setdefault(row["sample_id"], []).append(row)
            summary = []
            for group, items in grouped.items():
                summary.append(
                    {
                        "sample_id": group,
                        "source_id": items[0]["source_id"],
                        "nuclei": len(items),
                        **{
                            k: sum(r[k] for r in items) / len(items)
                            for k in (
                                "foci_per_nucleus_left",
                                "foci_per_nucleus_right",
                                "foci_per_nucleus_delta",
                            )
                        },
                    }
                )
            _table(out / "sample_means.csv", list(summary[0]), summary)
            state["outputs"]["sample_means.csv"] = sha256_file(out / "sample_means.csv")
        state.update(status="complete", completed=len(rows))
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        state["elapsed_ms"] = (perf_counter() - started) * 1000
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _json(out / "receipt.json", state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "out", "data-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("left-sha256", "right-sha256"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    compare(args.left, args.right, args.out, args.data_root, args.left_sha256, args.right_sha256)
