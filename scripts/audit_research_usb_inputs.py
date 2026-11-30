"""Audit staged public research inputs and captured outputs offline using real PLUS retrieval."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as Node

import numpy as np

from radiation_edge_ai.hardware import spotiflow_plus
from radiation_edge_ai.hardware.deployment_catalogue import RESNET16, SPOT, catalogue
from radiation_edge_ai.research_usb_worker import checked, checked_plan, decode, neural16, sha256_file, tensor, usb


def descriptor(shape, radix, scale, layout):
    return Node(tensor_shape_info=Node(v1=Node(shape_npu=shape)),data_layout=layout,
                quantization_parameters=Node(v1=Node(quantized_fixed_point_descriptor_list=[Node(radix=radix,scale=Node(value=scale))])))


def spot_descriptor(kp, actual):
    q, = actual["quantization_parameters"]["data"]["quantized_fixed_point_descriptor_list"].values()
    return descriptor(actual["tensor_shape_info"]["data"]["shape_npu"],q["radix"],q["scale"]["value"],
                      getattr(kp.ModelTensorDataLayout,actual["data_layout"].split(".")[-1]))


def audit(root, prepared, model, cpu_batch=None):
    import kp
    checked(kp.core.get_version()=="3.2.0" and sha256_file(Path(kp.__file__).parent/"lib/libkplus.dll")==spotiflow_plus.DLL_SHA,
            "Unrecognized PLUS runtime")
    receipt=json.loads((prepared/"receipt.json").read_bytes())
    checked(receipt["status"]=="offline_preflight" and not receipt["physical_execution"],"Require a passed offline preparation")
    plan,_=checked_plan(root,prepared/"inputs/plan.json",receipt["plan_sha256"],model)
    key="physical_panel" if model==SPOT else "physical_first_panel"
    rel,digest=catalogue()[model]["artifacts"][key]
    archive=(root/rel).resolve(strict=True)
    checked(sha256_file(archive)==digest,"Changed physical engineering archive")
    recorded=json.loads(archive.read_bytes())
    refs={r["case_id" if model==SPOT else "sample_id"]:r for r in recorded["rows"]}
    if model==SPOT:
        input_node=spot_descriptor(kp,recorded["input_descriptor"])
        outs=[spot_descriptor(kp,n) for n in recorded["output_descriptors"]]
    else:
        outs=[descriptor((1,1,1,1),13,neural16.SCALE,kp.ModelTensorDataLayout.KP_MODEL_TENSOR_DATA_LAYOUT_8W1C16B)]
    cpu_rows={}
    if cpu_batch:
        cpu=json.loads((cpu_batch/"receipt.json").read_bytes())
        checked(cpu["status"]=="complete" and cpu["model"]==model and cpu["backend"] in ("onnx","cpu_onnx"),
                "CPU report must identify the same registered FP32 counterpart")
        cpu_rows={r["item_id"]:r for r in cpu["items"]}
        checked(cpu_rows.keys()=={row["item_id"] for row in plan["rows"]}, "Different CPU cohort")
    results=[]
    for row in plan["rows"]:
        sid=row["item_id"]
        if sid not in refs:
            raise ValueError("Selected acquisition lacks a historical engineering witness: "+sid)
        ref=refs[sid]
        x=tensor(prepared/"inputs"/row["tensor"],row["tensor_sha256"],model)
        packed=usb.pack_kl720_input(kp,input_node,x)[0] if model==SPOT else neural16.input_buffer(x)
        digest_packed=hashlib.sha256(packed).hexdigest()
        raw=ref["raw_receive"]["allocation"]
        packet=archive.parent/Path(raw["path"]).name
        checked(sha256_file(packet)==raw["sha256"],"Changed previously received packet")
        value=decode(kp,spotiflow_plus.raw_frame(kp,packet.read_bytes()),model,outs)
        if model==SPOT:
            ref_head=archive.parent/ref["raw_heads_path"]
            checked(sha256_file(ref_head)==ref["raw_heads_sha256"],"Changed archived Spotiflow heads")
            expected=np.load(ref_head,allow_pickle=False)
        else:
            expected=np.full((1,1,1,1),np.float32(ref["decoded"]))
        results.append(dict(item_id=sid,exact_input=digest_packed==ref["packed_input_sha256" if model==SPOT else "packed_sha256"],
                            exact_output=bool(np.array_equal(value.view(np.uint32),expected.view(np.uint32))),
                            max_abs=float(np.abs(value-expected).max()),packed_sha256=digest_packed,packet_sha256=raw["sha256"]))
        if cpu_rows:
            c=cpu_rows[sid]
            checked(c["tensor_bytes_sha256" if model==SPOT else "input_bytes_sha256"]==row["tensor_bytes_sha256"],
                    "CPU counterpart changed inputs")
            if model==SPOT:
                f=cpu_batch/c["heads"]
                checked(sha256_file(f)==c["files"]["heads.npy"],"Changed CPU heads")
                original=np.load(f,allow_pickle=False)
                results[-1].update(cpu_target_count=c["target_count"],device_target_count=ref["physical_counts"]["target"])
            else:
                original=np.full(value.shape,np.float32(c["latent_burden"]))
                results[-1].update(cpu_burden=c["latent_burden"],device_burden=float(value.item()))
            results[-1].update(cpu_device_mean_abs=float(np.mean(np.abs(original-value),dtype=np.float64)),
                               cpu_device_max_abs=float(np.max(np.abs(original-value))))
    return dict(model=model,mode="offline replay of historical device packets",physical_execution=False,
                plus_version=kp.core.get_version(),dll_sha256=spotiflow_plus.DLL_SHA,plan_sha256=receipt["plan_sha256"],
                historical_receipt_sha256=digest,rows=results,passed=all(r["exact_input"] and r["exact_output"] for r in results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=(RESNET16,SPOT),required=True)
    p.add_argument("--cpu-batch",type=Path)
    for k in ("data-root","batch","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    record=audit(args.data_root.resolve(),args.batch.resolve(),args.model,args.cpu_batch)
    if args.cpu_batch:
        record["cpu_receipt_sha256"]=sha256_file(args.cpu_batch/"receipt.json")
    with args.out.open("x",encoding="utf-8") as stream:
        json.dump(record,stream,indent=2,allow_nan=False)
    if not record["passed"]:
        raise SystemExit(2)
