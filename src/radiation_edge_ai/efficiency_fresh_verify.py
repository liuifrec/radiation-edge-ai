"""Apply the resident scientific contract to outputs from the released batch entry points."""

import csv
import json
from pathlib import Path

from .audit_utils import sha256_file
from .efficiency_reference import checked, load_reference, verify_case
from .hardware.deployment_catalogue import DNAI, SPOT


def authenticated_json(path, expected):
    checked(sha256_file(path) == expected, f"Changed acquisition record {path.name}")
    return json.loads(path.read_bytes())


def verify(args, record):
    """Return all witnesses only after the full acquisition order and scientific files pass."""
    folder = Path(record["product"])
    model, backend = args.model, args.backend
    refs = load_reference(args.references, args.reference_sha256, model, backend)
    receipt = authenticated_json(folder / "receipt.json", record["product_receipt_sha256"])
    usb = backend == "kl720"
    plan_file = folder / ("inputs/plan.json" if usb else "plan.json")
    plan = authenticated_json(plan_file, receipt["plan_sha256"])
    checked(plan["model"] == model, "Mismatched acquisition model")
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        assigned = [row["item_id"] for row in csv.DictReader(stream)]
    if usb:
        transport = authenticated_json(
            folder / "transport/receipt.json", receipt["transport_receipt_sha256"]
        )
        calls = len(assigned) * (9 if model == DNAI else 1)
        checked(
            transport["status"] == "complete"
            and transport["physical_execution"] is True
            and transport["model"] == model
            and transport["model_uploads"] == 1
            and transport["plan_sha256"] == receipt["plan_sha256"]
            and transport["nef_sha256"] == receipt["nef_sha256"] == plan["nef_sha256"]
            and len(transport["rows"]) == transport["submitted"] == len(plan["rows"]) == calls,
            "Incomplete physical provenance",
        )
        packed = []
        for staged, reply in zip(plan["rows"], transport["rows"]):
            checked(
                staged["item_id"] == reply["item_id"]
                and staged["tensor_sha256"] == reply["tensor_sha256"],
                "Physical reply order or staged tensor differs",
            )
            packed.append(reply["packed_sha256"])
        items = [row["input"] for row in plan.get("fields", plan["rows"])]
    else:
        packed = []
        items = plan.get("rows", plan.get("items"))
    checked(
        [row["item_id"] for row in items] == assigned == [r["item_id"] for r in receipt["items"]],
        "Acquisition order differs from the frozen manifest",
    )
    events = []
    step = 9 if model == DNAI else 1
    for i, (item, case) in enumerate(zip(items, receipt["items"])):
        source_id = item["item_id"]
        case_dir = folder / (f"items/{i:05d}" if model == SPOT and not usb else f"case-{i:05d}")
        if "case_sha256" in case:
            authenticated_json(case_dir / "case.json", case["case_sha256"])
        witness = verify_case(
            model,
            backend,
            item,
            case,
            case_dir,
            refs[source_id],
            packed_sha256=packed[i * step : (i + 1) * step] if usb else None,
        )
        events.append(
            {
                "event_id": f"{folder.parent.name}:{i:06d}",
                "source_id": source_id,
                "specimen_source_id": item.get("source_id"),
                "neural_calls": step,
                "witness": witness,
            }
        )
    return events
