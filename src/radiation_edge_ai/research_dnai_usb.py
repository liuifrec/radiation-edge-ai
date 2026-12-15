"""Stage ordinary DNAi fields for a resident USB run and reconstruct its received logits."""
import hashlib
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit_utils import sha256_file
from .hardware.deployment_catalogue import DNAI
from .research_assay_batch import field_preview, prepared_field, processing_identity, reconstruct_field
from .research_batch import _json, _table
from .research_manifest import META
from .research_usb_worker import FIELD_OFFSETS, INPUT_SHAPES, checked


def prepare_fields(items, base, digest):
    fields, rows = [], []
    for field_index, item in enumerate(items):
        tic = perf_counter()
        _, windows = prepared_field(item)
        checked([(y, x) for y, x, _ in windows] == FIELD_OFFSETS, "Unexpected DNAi overlap geometry")
        for window_index, (y, x, tensor) in enumerate(windows):
            filename = f"input-{len(rows):05d}.npy"
            np.save(base/filename, tensor, allow_pickle=False)
            rows.append({"item_id": f"field-{field_index:05d}-window-{window_index:02d}",
                         "field_index": field_index, "field_id": item["item_id"],
                         "window_index": window_index, "y": y, "x": x, "tensor": filename,
                         "tensor_sha256": sha256_file(base/filename),
                         "tensor_bytes_sha256": hashlib.sha256(tensor.tobytes()).hexdigest()})
        fields.append({"input": item, "preparation_and_stage_ms": (perf_counter()-tic)*1000})
    plan = {"schema": "research_usb_inputs_v1", "model": DNAI, "nef_sha256": digest,
            "processing": processing_identity(DNAI), "fields": fields, "rows": rows}
    plan["source_sha256"] = {name: sha256_file(Path(__file__).with_name(name)) for name in (
        "research_dnai_usb.py", "research_dnai_cache.py", "research_assay_batch.py", "research_usb_batch.py", "research_usb_worker.py", "_kl720_worker.py")}
    _json(base/"plan.json", plan)
    return plan


def _copy_received_logits(source, destination, expected):
    """Decode the same bytes we authenticate and preserve an independent case file."""
    blob = source.read_bytes()
    checked(hashlib.sha256(blob).hexdigest() == expected, "Saved DNAi device output changed")
    array = np.load(BytesIO(blob), allow_pickle=False)
    checked(isinstance(array, np.ndarray) and array.shape == INPUT_SHAPES[DNAI]
            and array.dtype == np.float32 and np.isfinite(array).all(),
            "Expected finite DNAi FP32 logits from PLUS")
    with destination.open("xb") as handle:
        handle.write(blob)
    digest = sha256_file(destination)
    checked(digest == expected, "Exported DNAi logits differ from the received output")
    return digest


def export_fields(out, plan, physical, *, diagnostics=None):
    from .research_dnai_cache import compilation_cache

    checked(processing_identity(DNAI) == plan["processing"], "DNAi processing changed after staging")
    started = perf_counter()
    cache = None
    try:
        with compilation_cache(plan["processing"]) as cache:
            return _export_verified_fields(out, plan, physical, started)
    finally:
        if diagnostics is not None and cache is not None:
            diagnostics.update(dnai_compilation_cache=cache,
                               dnai_export_ms=(perf_counter()-started)*1000)


def _export_verified_fields(out, plan, physical, started):
    items, table = [], []
    for f, field in enumerate(plan["fields"]):
        # Charge one-time postprocessor setup to the first field as before.
        tic = started if f == 0 else perf_counter()
        row = field["input"]
        preview = field_preview(row)
        case_dir = out/f"case-{f:05d}"
        logits = case_dir/"logits"
        logits.mkdir(parents=True)
        windows = []
        for w, (y, x) in enumerate(FIELD_OFFSETS):
            i = f * len(FIELD_OFFSETS) + w
            selected, captured = plan["rows"][i], physical["rows"][i]
            checked(selected["field_id"] == row["item_id"] and selected["field_index"] == f
                    and (selected["window_index"], selected["y"], selected["x"]) == (w, y, x)
                    and selected["item_id"] == captured["item_id"]
                    and selected["tensor_sha256"] == captured["tensor_sha256"]
                    and captured["output"] == f"output-{i:05d}.npy", "Received a different DNAi field or window")
            output = out/"transport"/captured["output"]
            raw = out/"transport"/f"{i:05d}.bin"
            checked(sha256_file(raw) == captured["raw"]["allocation"]["sha256"], "Saved DNAi device output changed")
            name = f"00_{w:02d}_field.npy"
            digest = _copy_received_logits(output, logits/name, captured["output_sha256"])
            windows.append({"index": w, "y": y, "x": x, "tensor_bytes_sha256": selected["tensor_bytes_sha256"],
                            "logits_file": "logits/"+name, "logits_sha256": digest,
                            "inference_number": physical.get("inference_start", 0) + i,
                            "raw_sha256": captured["raw"]["allocation"]["sha256"],
                            **{k: captured[k] for k in ("send_receive_ms", "pack_and_stage_ms", "worker_host_ms")}})
        case = reconstruct_field(row, preview, case_dir, windows, save_probabilities=True)
        case.update(input=row, item_id=row["item_id"], overlay=case_dir.name+"/overlay.png",
                    preparation_and_stage_ms=field["preparation_and_stage_ms"],
                    host_postprocess_and_export_ms=(perf_counter()-tic)*1000,
                    **{k: sum(w[k] for w in windows) for k in ("send_receive_ms", "pack_and_stage_ms", "worker_host_ms")})
        _json(case_dir/"case.json", case)
        items.append(dict(case, case_sha256=sha256_file(case_dir/"case.json")))
        table.append({**row, **case})
    _table(out/"measurements.csv", ["item_id", *META, "valid_fibers", "windows", "preparation_and_stage_ms",
                                   "pack_and_stage_ms", "send_receive_ms", "worker_host_ms",
                                   "postprocessing_ms", "host_postprocess_and_export_ms"], table)
    groups = {}
    for row in table:
        groups.setdefault(row["sample_id"], []).append(row)
    _table(out/"sample_measurements.csv", ["sample_id", "source_id", "images", "mean_valid_fibers"],
           [{"sample_id": sample, "source_id": group[0]["source_id"], "images": len(group),
             "mean_valid_fibers": sum(r["valid_fibers"] for r in group)/len(group)} for sample, group in groups.items()])
    return items, {f: sha256_file(out/f) for f in ("measurements.csv", "sample_measurements.csv")}
