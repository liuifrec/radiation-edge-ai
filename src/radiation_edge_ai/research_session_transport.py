"""Offline consistency checks for evidence emitted by research_usb_worker."""

import hashlib
import json
import math
import re

from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT
from .nasa_bps.neural16_transport import SCALE
from .research_usb_worker import DNAI_OUTPUT_QUANTIZATION, INPUT_SHAPES, SINGLE


def _require(ok, field):
    if not ok:
        error = ValueError(f"Inconsistent KL720 transport evidence for {field}")
        error.field = field
        raise error


def _canonical(value):
    # JSON distinguishes booleans from integers and integers from floats.
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _node(node, shape, layout, index, quantization, counts=(1,)):
    field = "descriptors"
    _require(isinstance(node, dict) and type(node.get("index")) is int and node["index"] == index
             and isinstance(node.get("name"), str) and node["name"]
             and node.get("data_layout") == "ModelTensorDataLayout.KP_MODEL_TENSOR_DATA_LAYOUT_" + layout, field)
    actual = node["tensor_shape_info"]["data"]["shape_npu"]
    _require(_canonical(actual) == _canonical(shape), field)
    entries = node["quantization_parameters"]["data"]["quantized_fixed_point_descriptor_list"]
    _require(isinstance(entries, dict) and len(entries) in counts
             and set(entries) == {str(i) for i in range(len(entries))}, field)
    for entry in entries.values():
        radix, scale = entry["radix"], entry["scale"]["value"]
        _require(type(radix) is int and type(scale) in (int, float) and math.isfinite(scale) and scale > 0
                 and (quantization is None or (radix, scale) == quantization), field)


def _descriptor_digest(record, model):
    """Mirror public loaded_contract facts, bind the full reported SDK structure across jobs."""
    shape = INPUT_SHAPES[model]
    int16 = model in (RESNET16, SPOT)
    radix = {NASA: 7, RESNET16: 15, SPOT: 14, DNAI: 5}[model]
    _node(record["input"], shape, "1W16C8BHL" if int16 else "4W4C8B", 0, (radix, 1),
          (1, 3) if model == RESNET16 else (1,))
    outputs = record["outputs"]
    shapes = {NASA: [SINGLE], RESNET16: [SINGLE], DNAI: [shape], SPOT: [shape, (1, 3, 128, 128)]}[model]
    _require(isinstance(outputs, list) and len(outputs) == len(shapes), "descriptors.outputs")
    quantization = {RESNET16: (13, SCALE), DNAI: DNAI_OUTPUT_QUANTIZATION}.get(model)
    for i, expected in enumerate(shapes):
        _node(outputs[i], expected, "8W1C16B" if int16 else "16W1C8B", i, quantization)
    return hashlib.sha256(_canonical(record).encode()).hexdigest()


def check_transport(worker, model):
    """Check a completed batch. Packed buffers are not retained, so only their digest syntax is checked."""
    version = {NASA: 0x8B29, RESNET16: 1, SPOT: 1, DNAI: 0x8B28}.get(model)
    _require(type(worker.get("version")) is int and worker["version"] == version, "version")
    kn = int(str(worker["device"]["kn_number"]), 0)
    _require(kn >= 0 and int(str(worker["system"]["kn_number"]), 0) == kn, "kn_number")
    rows = worker.get("rows")
    _require(isinstance(rows, list) and rows, "rows")
    fresh = int(worker.get("inference_start", 0) == 0)
    for key, expected in (("send_attempts", len(rows)), ("connection_attempts", fresh),
                          ("model_upload_attempts", fresh)):
        # Early one-shot workers did not emit these. Resident workers always do.
        if "session_id" in worker or key in worker:
            _require(type(worker.get(key)) is int and worker[key] == expected, key)
    for i, row in enumerate(rows):
        digest = row.get("packed_sha256")
        _require(isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest), f"rows[{i}].packed_sha256")
    last = worker.get("last_received")
    _require(isinstance(last, dict), "last_received")
    for key, expected in (("index", len(rows)-1), ("item_id", rows[-1]["item_id"]), ("raw", rows[-1]["raw"])):
        _require(_canonical(last.get(key)) == _canonical(expected), "last_received." + key)
    try:
        digest = _descriptor_digest(worker["descriptors"], model)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed KL720 descriptors") from exc
    return {"descriptors_sha256": digest}
