"""Prepare research inputs, optionally execute a resident KL720 batch, and export measurements."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit_utils import sha256_file
from .hardware import spotiflow
from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT, catalogue
from .hardware.pretrained_infer import read_plane
from .hardware.pretrained_models import model_record, verified_artifact
from .research_acquisition import prepare_burden
from .research_assay_batch import burden, plane
from .research_batch import MEASURE, _infer, _json, _plan, _table
from .research_manifest import META, load_acquisitions
from .research_session_proof import SESSION_FIELDS, upload_verified
from .research_usb_worker import checked, report_stage


def prepare(model, source, base, root):
    items = _plan(source) if model == SPOT else load_acquisitions(source, model)
    nef_rel, digest = catalogue()[model]["artifacts"]["nef"]
    checked(sha256_file(root/nef_rel) == digest, "NEF identity differs")
    if model == DNAI:
        from .research_dnai_usb import prepare_fields
        return prepare_fields(items, base, digest)
    rows = []
    for i, row in enumerate(items):
        tic = perf_counter()
        if model == SPOT:
            image, actual = read_plane(Path(row["image"]))
            checked(actual == row["image_sha256"] and image.dtype.kind in "uif", "Spot image changed or invalid")
            if row["mask"]:
                mask, actual = read_plane(Path(row["mask"]))
                checked(actual == row["mask_sha256"] and mask.shape == image.shape and mask.dtype.kind in "ui"
                        and np.all(mask >= 0) and np.any(mask == row["target_label"]), "Invalid target mask")
            x = spotiflow.prepare_input(image)
        else:
            x = prepare_burden(plane(row, "fitc"), plane(row, "dapi"))
        filename = f"input-{i:05d}.npy"
        np.save(base/filename, x, allow_pickle=False)
        rows.append({"item_id":row["item_id"], "input":row, "tensor":filename, "tensor_sha256":sha256_file(base/filename),
                     "tensor_bytes_sha256":hashlib.sha256(x.tobytes()).hexdigest(),"preparation_and_stage_ms":(perf_counter()-tic)*1000})
    plan = {"schema":"research_usb_inputs_v1","model":model,"nef_sha256":digest,"rows":rows}
    _json(base/"plan.json",plan)
    return plan


class CapturedOutput:
    """Match host postprocessing to the exact model input for the received output."""
    def __init__(self, folder, row, captured, threshold):
        checked(row["tensor_sha256"] == captured["tensor_sha256"] and row["item_id"] == captured["item_id"],
                "Device batch input changed order")
        path = folder/captured["output"]
        checked(path.resolve().parent == folder.resolve() and sha256_file(path) == captured["output_sha256"],
                "Device output changed")
        self.output = np.load(path, allow_pickle=False)
        self.digest = row["tensor_bytes_sha256"]
        self.threshold = threshold

    def predict(self, tensor):
        checked(hashlib.sha256(tensor.tobytes()).hexdigest() == self.digest,
                "Host postprocessing received a different acquisition")
        return self.output

    infer = predict


def spot_threshold(root):
    import yaml

    record = model_record("spotiflow/general", variant="full_int16_transport")
    check = yaml.safe_load(verified_artifact(record, "thresholds.yaml", root).read_bytes())
    checked(record["threshold"] == check["prob_thresh_best"], "Released Spotiflow threshold changed")
    return record["threshold"]


def export(model, root, out, plan, physical, *, diagnostics=None):
    rows, items = [], []
    threshold = spot_threshold(root) if model == SPOT else None
    checked(len(physical["rows"]) == len(plan["rows"]) and physical["physical_execution"] is True
            and upload_verified(physical) and physical["nef_sha256"] == plan["nef_sha256"], "Incomplete physical batch")
    if model == DNAI:
        from .research_dnai_usb import export_fields
        return export_fields(out, plan, physical, diagnostics=diagnostics)
    for i,(selected,captured) in enumerate(zip(plan["rows"],physical["rows"])):
        tick = perf_counter()
        proxy = CapturedOutput(out/"transport",selected,captured,threshold)
        folder = out/f"case-{i:05d}"
        folder.mkdir()
        case = (_infer if model == SPOT else burden)(selected["input"],proxy,folder)
        # Neural inference occurred in the worker. The host above only re-read and checked the inputs.
        for field in ("neural_ms","backend_ms","input_to_count_ms","preprocessing_ms","postprocessing_ms"):
            case.pop(field,None)
        case.update(item_id=selected["item_id"],overlay=folder.name+"/overlay.png",**{
            k:captured[k] for k in ("send_receive_ms","worker_host_ms","pack_and_stage_ms")})
        case["preparation_and_stage_ms"] = selected["preparation_and_stage_ms"]
        case["host_postprocess_and_export_ms"] = (perf_counter()-tick)*1000
        items.append(case)
        rows.append({**selected["input"],**case})
    columns = (MEASURE[:-2] if model == SPOT else ["item_id",*META,"latent_burden"])
    _table(out/"measurements.csv",[*columns,"preparation_and_stage_ms","pack_and_stage_ms","send_receive_ms",
                                  "worker_host_ms","host_postprocess_and_export_ms"],rows)
    outputs = {"measurements.csv": sha256_file(out/"measurements.csv")}
    if model != SPOT:
        groups = {}
        for row in rows:
            groups.setdefault(row["sample_id"],[]).append(row)
        _table(out/"sample_measurements.csv", ["sample_id","source_id","images","mean_latent_burden"],
               [{"sample_id":key,"source_id":group[0]["source_id"],"images":len(group),
                 "mean_latent_burden":sum(r["latent_burden"] for r in group)/len(group)} for key,group in groups.items()])
        outputs["sample_measurements.csv"] = sha256_file(out/"sample_measurements.csv")
    return items, outputs


def run(args, *, transport=None):
    host_entry_utc = datetime.now(timezone.utc).isoformat()
    root, source, out = args.data_root.resolve(strict=True), args.input.resolve(strict=True), args.out.resolve()
    checked(root in out.parents and out != source and source not in out.parents,
            "Choose a fresh result folder under the external root and outside the inputs")
    out.mkdir(parents=True,exist_ok=False)
    state = {"schema":"research_usb_measurements_v1","scope":"new research inputs",
             "engineering_qualification":False,"independent_biological_validation":False,
             "physical_execution":False,"model":args.model,"backend":"kl720","status":"started",
             "host_entry_utc":host_entry_utc}
    start = perf_counter()
    def active():
        if transport and args.cancel_file.exists():
            raise InterruptedError("Stopped before sending the next request")

    try:
        if transport:
            state["request_id"] = args.request_id
            active()
        if args.model == DNAI:
            from .research_assay_batch import dnai_setup_counts
            before = dnai_setup_counts()
        stage = out/"inputs"
        stage.mkdir()
        report_stage("Preparing KL720 inputs and checking the registered NEF.")
        plan = prepare(args.model,source,stage,root)
        state["host_prepare_ms"] = (perf_counter()-start)*1000
        state.update(nef_sha256=plan["nef_sha256"], plan_sha256=sha256_file(stage/"plan.json"),
                     total=len(plan.get("fields", plan["rows"])))
        if args.model == DNAI:
            state["total_windows"] = len(plan["rows"])
        command = [str(args.plus_python.resolve(strict=True)),"-B","-u","-m","radiation_edge_ai.research_usb_worker",
                   "--data-root",str(root),"--model",args.model,"--plan",str(stage/"plan.json"),
                   "--plan-sha256",state["plan_sha256"],"--out",str(out/"transport")]
        if args.execute:
            command.append("--execute")
        if getattr(args, "serial_inputs", False):
            command.append("--serial-inputs")
        if args.port is not None:
            command += ["--port",str(args.port)]
        report_stage(f"Checking PLUS and prepared input tensors ({len(plan['rows'])}).")
        report = out/"transport/receipt.json"
        if transport:
            active()
            try:
                physical = transport.exchange(args, plan, state["plan_sha256"], out)
            finally:
                if getattr(transport, "command", None):
                    state["command"] = transport.command
            checked(json.loads(report.read_bytes()) == physical, "Worker receipt changed")
            state.update({k: physical[k] for k in SESSION_FIELDS})
        else:
            state["command"] = command
            subprocess.run(command,check=True)
            physical = json.loads(report.read_bytes())
        checked(physical["plan_sha256"] == state["plan_sha256"] and physical["model"] == args.model,
                "PLUS worker returned a different plan")
        state.update(transport_receipt_sha256=sha256_file(report), model_uploads=physical["model_uploads"])
        if args.execute:
            checked(physical["status"] == "complete" and physical["submitted"] == len(plan["rows"]),
                    "Physical transport batch did not finish")
            state["submitted"] = physical["submitted"]
            state["physical_execution"] = physical["physical_execution"]
            report_stage("KL720 replies received. Reconstructing measurements and saving exports.")
            active()
            export_start = perf_counter()
            state["items"],state["outputs"] = export(args.model,root,out,plan,physical,diagnostics=state)
            state["host_export_ms"] = (perf_counter()-export_start)*1000
            if args.model == DNAI:
                state["dnai_setup"] = {
                    key: {k: v-before[key][k] for k, v in values.items()}
                    for key, values in dnai_setup_counts().items()
                }
            state.update(status="complete",completed=len(state["items"]),model_load_ms=physical["load_ms"])
        else:
            checked(physical["status"] == "offline_preflight" and physical["model_uploads"] == 0
                    and physical["physical_execution"] is False and not physical["rows"]
                    and physical.get("submitted", 0) == 0 and physical["inputs_verified"] == len(plan["rows"]),
                    "Unexpected preflight mode")
            state.update(status="offline_preflight",completed=0,inputs_verified=len(plan["rows"]))
    except Exception as exc:
        state.update(status="cancelled" if isinstance(exc, InterruptedError) else "failed",error=repr(exc))
        report = out/"transport/receipt.json"
        if report.is_file():
            failed = json.loads(report.read_bytes())
            state.update({k: failed[k] for k in SESSION_FIELDS if k in failed})
            state.update(transport_receipt_sha256=sha256_file(report),
                         physical_execution=failed.get("physical_execution",False),
                         model_uploads=failed.get("model_uploads",0),submitted=failed.get("submitted",0))
        raise
    finally:
        state["elapsed_host_to_files_ms"]=(perf_counter()-start)*1000
        _json(out/"receipt.json",state)
    return state


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=(NASA,RESNET16,SPOT,DNAI),required=True)
    for key in ("input","out","data-root","plus-python"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--port",type=int)
    p.add_argument("--serial-inputs",action="store_true",help="Disable host lookahead for a control run")
    p.add_argument("--execute",action="store_true",help="Submit the sealed research batch to physical USB")
    return p.parse_args(argv)


def main():
    run(arguments())


if __name__ == "__main__":
    main()
