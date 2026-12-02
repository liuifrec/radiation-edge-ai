"""Authenticate existing development acquisitions and build benchmark reference journals."""
import argparse
import csv
import json
from pathlib import Path

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT

DEC1 = "scratch/lssr_methods_20261201_rc01/"
DEC2 = "scratch/local_kl720_application_20261202_r01/"
PANELS = {
    "r1": (NASA, DEC1+"r1.csv", "836ef89facd4ce074a114ac274aa62337df716f7929383993f57897ceeb0a6de"),
    "resnet": (RESNET16, DEC1+"resnet.csv", "836ef89facd4ce074a114ac274aa62337df716f7929383993f57897ceeb0a6de"),
    "spot": (SPOT, DEC2+"spot_inputs/panel.csv", "fd9f70d8fa7f4365e577c32c4337231e736c1a998425638e96238d81dfdb56d7"),
    "dnai": (DNAI, DEC2+"dnai_inputs/training_field.csv", "79f3324fa2a3763085526014d59d4fff07749f71e63780f8ac6b5dbe11b300e5"),
}
RECEIPTS = {
    "r1": [(DEC1+"r1_trial1_cpu", "e416bd20b706a7d03483808260100fd6589587519415361b03de34977578b44d"),
           (DEC1+"r1_trial1_usb", "0de498cfe496c87f776f3444a95470abc36791a0b20d1acdc8335c89db7b71a5")],
    "resnet": [(DEC1+"resnet_trial1_cpu", "88c2982129f3f0e356d7d2735bc4eee30da10107cedd3075a39320ea393bff5c"),
               (DEC1+"resnet_trial1_usb", "4b6f0423d1f9e8365b9955d402581b1a54500f5880cd56466be1bbf3eecd8b5a")],
    "spot": [("scratch/platform_research_20261130_v1/spotiflow/onnx","d18a822f7a93d1b0cae479acadac3322a9b60a3fb08528ebee5515c74e88a0b2"),
             ("research_runs/1932a5de73e54eed9435ea3606eade43","2ff85e133d793ed940087e7d6acdb3eca443a9bd4e65f45ff900eecdca8f8257")],
    "dnai": [(DEC2+"dnai_training_cpu", "4a3547d8a8564a09eaa90ed8bc8c0f4718e42780ca54ba7b0cd76ace82507b46"),
             (DEC2+"dnai_training_live", "731421e3926263c6e3bed928ed9e6976653438daff0cee9e1f63e55a77842ebd")],
}


def checked(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Archived file differs: {path}")
    return path


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def identify(root, run, digest, model, backend, rows):
    path = root/run
    report = json.loads(checked(path/"receipt.json", digest).read_bytes())
    if report["status"] != "complete" or report["model"] != model:
        raise ValueError(f"Ineligible reference {run}")
    physical = {}
    if backend == "kl720":
        transport = json.loads(checked(path/"transport"/"receipt.json", report["transport_receipt_sha256"]).read_bytes())
        plan = json.loads(checked(path/"inputs"/"plan.json", report["plan_sha256"]).read_bytes())
        if not report["physical_execution"] or len(plan["rows"]) != len(transport["rows"]):
            raise ValueError("Physical reference mismatch")
        for inp, packet in zip(plan["rows"], transport["rows"]):
            if inp["tensor_sha256"] != packet["tensor_sha256"] or inp["item_id"] != packet["item_id"]:
                raise ValueError("Misordered transport")
            physical.setdefault(inp.get("field_id",inp["item_id"]), []).append(packet["packed_sha256"])
    cases = {item["item_id"]:item for item in report["items"]}
    result = {}
    for row in rows:
        key = row["item_id"]
        item = cases[key]
        folder = (path/item["overlay"]).parent
        files = {k:v for k,v in item["files"].items() if k != "windows.json"}
        src = {k:row[k+"_sha256"] for k in ("fitc","dapi","image","mask") if row.get(k)}
        for k,h in src.items():
            checked(Path(row[k]),h)
        if model == DNAI:
            windows = json.loads(checked(folder/"windows.json",item["files"]["windows.json"]).read_bytes())
            if len(windows) != 9 or [w["index"] for w in windows] != list(range(9)):
                raise ValueError("Incomplete field witness")
            tensors = [w["tensor_bytes_sha256"] for w in windows]
            files.update({w["logits_file"]:w["logits_sha256"] for w in windows})
            fields = ("valid_fibers","windows")
        else:
            tensors = [item.get("tensor_bytes_sha256") or item["input_bytes_sha256"]]
            fields = ("crop_count","target_count") if model == SPOT else ("latent_burden",)
        for name,h in files.items():
            checked(folder/name,h)
        result[key] = {"source_sha256":src, "tensor_bytes_sha256":tensors, "files":files,
                       "measurements":{k:item[k] for k in fields}}
        if backend == "kl720":
            result[key]["packed_sha256"] = physical[key]
    return {"schema":"efficiency_event_reference_v1","model":model,"backend":backend,"items":result,
            "source_receipt":run+"/receipt.json","source_receipt_sha256":digest}


def build(root, out):
    out.mkdir(parents=True, exist_ok=False)
    inventory = {}
    for name,(model,source,digest) in PANELS.items():
        with checked(root/source, digest).open(encoding="utf-8-sig",newline="") as stream:
            rows = list(csv.DictReader(stream))
        # The ordered first eight Spotiflow crops include three BALBCM2 and five C57BLM1.
        if name == "spot":
            rows = rows[:8]
        panel = out/(name+".csv")
        with panel.open("x",encoding="utf8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        entry = {"model":model,"source":source,"source_sha256":digest,"panel_sha256":sha256_file(panel),
                 "ids":[r["item_id"] for r in rows],"source_ids":[r["source_id"] for r in rows]}
        for backend,(run,h) in zip(("cpu","kl720"),RECEIPTS[name]):
            journal = out/(name+"_"+backend+".json")
            save(journal,identify(root,run,h,model,backend,rows))
            entry[backend] = sha256_file(journal)
        inventory[name] = entry
    save(out/"index.json",inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    build(args.data_root, args.out)

