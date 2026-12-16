"""Review KL720 input checks and compare named examples with recorded physical runs."""
import hashlib
import json
from pathlib import Path

from .research_session_proof import verified_start
from .efficiency_reference import channels, checked, endpoint, verify_case
from .hardware.deployment_catalogue import DNAI, RESEARCH_EXAMPLES, catalogue


def _record(folder, name, digest):
    path = (folder / name).resolve(strict=True)
    checked(folder.resolve() in path.parents, "KL720 record escapes its result folder")
    blob = path.read_bytes()
    checked(hashlib.sha256(blob).hexdigest() == digest, f"KL720 record changed: {name}")
    record = json.loads(blob)
    checked(isinstance(record, dict), f"Invalid KL720 record: {name}")
    return record


def _batch(folder, receipt, model, status):
    checked(receipt.get("transport_receipt_sha256"), "Missing KL720 transport receipt hash")
    checked(receipt.get("plan_sha256"), "Missing KL720 plan hash")
    checked(model in RESEARCH_EXAMPLES, "Unknown registered KL720 model")
    plan = _record(folder, "inputs/plan.json", receipt["plan_sha256"])
    worker = _record(folder, "transport/receipt.json", receipt["transport_receipt_sha256"])
    nef = catalogue()[model]["artifacts"]["nef"][1]
    checked(receipt["schema"] == "research_usb_measurements_v1" and receipt["backend"] == "kl720"
            and worker["schema"] == "research_usb_batch_v1" and plan["schema"] == "research_usb_inputs_v1"
            and receipt["model"] == worker["model"] == plan["model"] == model
            and receipt["nef_sha256"] == worker["nef_sha256"] == plan["nef_sha256"] == nef
            and receipt["plan_sha256"] == worker["plan_sha256"]
            and receipt["status"] == worker["status"] == status, "KL720 model or batch identity differs")
    return plan, worker


def _completed_batch(folder, receipt, model):
    """Authenticate the saved plan and the actual owner of each reply."""
    from .research_usb_worker import FIELD_OFFSETS, MODEL_IDS

    plan, worker = _batch(folder, receipt, model, "complete")
    rows = plan["rows"]
    items = receipt["items"]
    fields = plan["fields"] if model == DNAI else rows
    per_image = len(FIELD_OFFSETS) if model == DNAI else 1
    checked(receipt["physical_execution"] is worker["physical_execution"] is True
            and isinstance(fields, list) and isinstance(rows, list)
            and len(fields) == len(items)
            and len(rows) == len(worker["rows"]) == len(items) * per_image
            and all(record.get("submitted") == len(rows)
                    and record.get("model_id", MODEL_IDS[model]) == MODEL_IDS[model]
                    for record in (worker, receipt))
            and verified_start(worker, receipt) is not None,
            "Incomplete physical KL720 reply sequence or upload evidence")
    for index, (staged, reply) in enumerate(zip(rows, worker["rows"])):
        field, window = divmod(index, per_image)
        item_id = items[field]["item_id"]
        checked(staged["item_id"] == reply["item_id"]
                and staged.get("tensor_sha256") == reply.get("tensor_sha256"),
                "KL720 reply differs from the staged input")
        if model == DNAI:
            checked(items[field].get("windows", per_image) == per_image
                    and staged["field_id"] == fields[field]["input"]["item_id"] == item_id
                    and (staged["field_index"], staged["window_index"]) == (field, window)
                    and (staged["y"], staged["x"]) == FIELD_OFFSETS[window],
                    "KL720 DNAi reply belongs to a different field or window")
        else:
            checked(staged["item_id"] == item_id
                    and ("input" not in staged or staged["input"]["item_id"] == item_id),
                    "KL720 export differs from the staged acquisition")
    return plan, worker


def completed_transport(folder, receipt):
    """Authenticate a completed export before displaying verified reply counts."""
    return _completed_batch(folder, receipt, receipt["model"])[1]


def preflight_summary(folder, receipt):
    """Only describe a no-upload check when the plan and both receipts agree."""
    model = receipt["model"]
    plan, worker = _batch(folder, receipt, model, "offline_preflight")
    count = len(plan["rows"])
    images = len(plan["fields"]) if model == DNAI else count
    checked(count == images * (9 if model == DNAI else 1) and images == receipt["total"] > 0
            and count == receipt["inputs_verified"] == worker["inputs_verified"]
            and receipt["model_uploads"] == worker["model_uploads"] == 0
            and receipt["physical_execution"] is worker["physical_execution"] is False
            and worker.get("submitted", 0) == receipt.get("submitted", 0) == receipt["completed"] == 0
            and not worker["rows"], "Inconsistent KL720 input check")
    return (f"Offline KL720 check passed. Images {images} · Tensors {count} · NEF and PLUS checked. "
            "No device connection, upload or inference.")


def _example(folder, receipt, model):
    plan, worker = _completed_batch(folder, receipt, model)
    rows = worker["rows"]
    count = 9 if model == DNAI else 1
    checked(len(rows) == count and len(receipt["items"]) == 1
            and all(row.get("tensor_sha256") for row in plan["rows"]),
            "Incomplete physical KL720 example")
    item, = plan["fields"] if model == DNAI else plan["rows"]
    checked(item["input"]["item_id"] == RESEARCH_EXAMPLES[model]["item_id"], "KL720 example identity differs")
    return item["input"], plan["rows"], rows


def compare_example(folder, receipt, data_root):
    """Return a match only for a single registered acquisition with matching outputs."""
    model = receipt["model"]
    cases = receipt["items"]
    if len(cases) != 1 or cases[0]["item_id"] != RESEARCH_EXAMPLES[model]["item_id"]:
        return ""
    profile = catalogue()[model]["installed_research_smoke"]
    root = Path(data_root).resolve()
    ref_path = root / profile["receipt"]
    if not ref_path.is_file():
        return "Registered KL720 reference unavailable. No comparison performed."
    ref = _record(root, profile["receipt"], profile["receipt_sha256"])
    if ref_path.parent.resolve() == folder.resolve():
        return "Archived KL720 reference run."
    previous, tensors, replies = _example(ref_path.parent, ref, model)
    current, staged, captured = _example(folder, receipt, model)
    names = channels(model)
    if any(current.get(k + "_sha256") != previous[k + "_sha256"] for k in names):
        return "Different source images. No registered example comparison performed."
    checked([r["tensor_bytes_sha256"] for r in staged] == [r["tensor_bytes_sha256"] for r in tensors],
            "Registered input tensors differ")
    checked([r["output_sha256"] for r in captured] == [r["output_sha256"] for r in replies],
            "KL720 neural outputs differ from the registered example")
    old = ref["items"][0]
    _, metrics = endpoint(model)
    files = {k: v for k, v in old["files"].items() if k != "windows.json"}
    if model == DNAI:
        files.update({f"logits/00_{i:02d}_field.npy": r["output_sha256"] for i, r in enumerate(replies)})
    expected = {"source_sha256": {k: previous[k + "_sha256"] for k in names},
                "tensor_bytes_sha256": [r["tensor_bytes_sha256"] for r in tensors],
                "packed_sha256": [r["packed_sha256"] for r in replies],
                "measurements": {k: old[k] for k in metrics}, "files": files}
    case_dir = (folder / "case-00000").resolve(strict=True)
    checked(folder.resolve() in case_dir.parents, "KL720 case escapes its result folder")
    verify_case(model, "kl720", current, cases[0], case_dir, expected,
                packed_sha256=[r["packed_sha256"] for r in captured])
    return "Registered KL720 example matched the saved neural outputs and measurements."
