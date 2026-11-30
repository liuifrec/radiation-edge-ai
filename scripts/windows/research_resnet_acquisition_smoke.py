"""Prepare or explicitly execute one bound new-input ResNet18 research workflow witness."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from radiation_edge_ai import research_usb_worker as worker
from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware.deployment_catalogue import RESNET16, catalogue
from radiation_edge_ai.nasa_bps import neural16_transport as transport

CASE = "BPSR1V2D_01501"
PACKED = "498c88d42306b8254c035eebb5d89a51565a081515d1764832388d59756b0348"
WORD = 7520
VALUE = 0.6950960159301758


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)


def authenticated(root, key):
    relative, digest = catalogue()[RESNET16]["artifacts"][key]
    path = root/relative
    worker.checked(sha256_file(path)==digest, "Registered artifact changed: "+key)
    return path


def fingerprints():
    src=Path(worker.__file__).parent
    paths=[Path(__file__),Path(__file__).with_name("nasa_neural16_plus.py"),
           Path(__file__).with_name("spotiflow_physical_smoke.py")]
    paths += [src/name for name in ("research_acquisition.py","research_assay_batch.py","research_manifest.py",
                                    "research_usb_batch.py","research_usb_worker.py","_kl720_worker.py")]
    return {p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}


def original(root):
    path=authenticated(root,"physical_smoke")
    smoke=read(path)
    item,=smoke["rows"]
    worker.checked(smoke["passed"] is True and smoke["physical_execution"] is True and smoke["stage"]=="smoke"
        and int(smoke["model_id"])==32783 and str(smoke["model_version"])=="1" and item["sample_id"]==CASE
        and item["decoded"]==VALUE and item["fixed_word"]==WORD and item["packed_sha256"]==PACKED,
        "Unrecognized historical one-input smoke")
    return path, item


def verify_packet(root, packet, header, out):
    """A separate PLUS process checks the native header, signed storage and float retrieval."""
    import kp
    from nasa_neural16_plus import replay_packet, scalar_head
    from radiation_edge_ai.hardware.spotiflow_plus import DLL_SHA
    worker.checked(kp.core.get_version()=="3.2.0" and sha256_file(Path(kp.__file__).parent/"lib/libkplus.dll")==DLL_SHA,
                   "Unexpected PLUS runtime")
    compiled=authenticated(root,"nef_compile")
    setup=compiled.parent/"kneron_flow/model_modelid_32783/setup.txt"
    worker.checked(sha256_file(setup)==read(compiled)["setup_text_sha256"],"Changed scalar head")
    result=replay_packet(kp,packet.read_bytes(),header,scalar_head(read(setup)),WORD,0)
    worker.checked(result["fixed_word"]==WORD and result["decoded"]==VALUE,"Unexpected research smoke output")
    write(out,dict(result,packet_sha256=sha256_file(packet),plus=kp.core.get_version(),verified_utc=now()))


def plan_check(root, path, digest, expected):
    plan,_=worker.checked_plan(root,path,digest,RESNET16)
    r,=plan["rows"]
    worker.checked(r["item_id"]==CASE and r["tensor_sha256"]==expected["input_sha256"],"Sealed smoke input changed")
    x=worker.tensor(path.parent/r["tensor"],r["tensor_sha256"],RESNET16)
    worker.checked(hashlib.sha256(transport.input_buffer(x)).hexdigest()==PACKED,"Smoke packing differs")
    return plan


def packet_command(args, packet, header, output):
    subprocess.run([str(args.plus_python),"-B",str(Path(__file__).resolve()),"verify-packet",
                    "--data-root",str(args.data_root),"--packet",str(packet),"--header",json.dumps(header),
                    "--out",str(output)],check=True)


def prepare(args, state):
    from radiation_edge_ai import research_usb_batch as batch
    original_path, expected=original(args.data_root)
    state.update(historical_smoke_sha256=sha256_file(original_path),scope="offline_one_input_preflight")
    with args.input.open(encoding="utf-8-sig",newline="") as stream:
        records=[r for r in csv.DictReader(stream) if r["item_id"]==CASE]
    row,=records
    manifest=args.out/"one.csv"
    with manifest.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    run=batch.run(SimpleNamespace(model=RESNET16,data_root=args.data_root,input=manifest,
                    out=args.out/"preflight",plus_python=args.plus_python,execute=False,port=None))
    path=args.out/"preflight/inputs/plan.json"
    plan=plan_check(args.data_root,path,run["plan_sha256"],expected)
    raw=expected["raw_receive"]
    packet=original_path.parent/Path(raw["allocation"]["path"]).name
    worker.checked(sha256_file(packet)==raw["allocation"]["sha256"],"Historical device packet changed")
    packet_command(args,packet,raw["header"],args.out/"verified_archived_packet.json")
    state.update(inputs=1,plan_sha256=run["plan_sha256"],manifest_sha256=sha256_file(manifest),
                 nef_sha256=plan["nef_sha256"],archived_packet_sha256=sha256_file(packet),
                 replay_sha256=sha256_file(args.out/"verified_archived_packet.json"),passed=True)


def execute(args,state):
    original_path, expected=original(args.data_root)
    receipt=args.preflight_receipt.resolve(strict=True)
    worker.checked(args.data_root in receipt.parents and sha256_file(receipt)==args.preflight_sha256,
                   "Different prospective preflight receipt")
    previous=read(receipt)
    worker.checked(previous["scope"]=="offline_one_input_preflight" and previous["passed"] is True
                   and not previous["physical_execution"] and previous["inputs"]==1
                   and previous["code_sha256_lf"]==fingerprints()
                   and previous["historical_smoke_sha256"]==sha256_file(original_path)
                   and previous["archived_packet_sha256"]==expected["raw_receive"]["allocation"]["sha256"],
                   "Preflight no longer matches this worker or hardware reference")
    path=receipt.parent/"preflight/inputs/plan.json"
    plan=plan_check(args.data_root,path,previous["plan_sha256"],expected)
    state.update(scope="physical_one_input_research_smoke",historical_smoke_sha256=sha256_file(original_path),
                 preflight_sha256=args.preflight_sha256,nef_sha256=plan["nef_sha256"],plan_sha256=previous["plan_sha256"])
    output=args.out/"transport"
    subprocess.run([str(args.plus_python),"-B","-m","radiation_edge_ai.research_usb_worker","--execute",
                    "--model",RESNET16,"--data-root",str(args.data_root),"--plan",str(path),
                    "--plan-sha256",previous["plan_sha256"],"--out",str(output)],check=True)
    physical=read(output/"receipt.json")
    (row,)=physical["rows"]
    state.update(transport_sha256=sha256_file(output/"receipt.json"),physical_execution=physical["physical_execution"])
    worker.checked(physical["status"]=="complete" and physical["physical_execution"] and physical["model_uploads"]==1
                   and physical["submitted"]==1 and physical["model_id"]==32783 and physical["version"]==1
                   and row["item_id"]==CASE and row["packed_sha256"]==PACKED,
                   "Research batch does not match the one-input contract")
    packet=output/"00000.bin"
    worker.checked(sha256_file(packet)==row["raw"]["allocation"]["sha256"],"Live packet changed")
    packet_command(args,packet,row["raw"]["header"],args.out/"verified_device_packet.json")
    from radiation_edge_ai.research_usb_batch import export
    cases,tables=export(RESNET16,args.data_root,args.out,plan,physical)
    worker.checked(cases[0]["latent_burden"]==VALUE,"End-to-end exported measurement differs")
    state.update(passed=True,outputs=tables,items=cases,model_uploads=1,device=physical["device"],system=physical["system"],
                 model_load_ms=physical["load_ms"],usb_ms=row["send_receive_ms"],fixed_word=WORD,decoded=VALUE,
                 packet_sha256=sha256_file(packet),verified_packet_sha256=sha256_file(args.out/"verified_device_packet.json"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for name in ("prepare","execute","verify-packet"):
        cmd=sub.add_parser(name)
        cmd.add_argument("--data-root",type=Path,required=True)
        cmd.add_argument("--out",type=Path,required=True)
        if name=="verify-packet":
            cmd.add_argument("--packet",type=Path,required=True)
            cmd.add_argument("--header",required=True)
        else:
            cmd.add_argument("--plus-python",type=Path,required=True)
        if name=="prepare":
            cmd.add_argument("--input",type=Path,required=True)
        if name=="execute":
            cmd.add_argument("--preflight-receipt",type=Path,required=True)
            cmd.add_argument("--preflight-sha256",required=True)
    args=parser.parse_args()
    args.data_root=args.data_root.resolve(strict=True)
    args.out=args.out.resolve()
    worker.checked(args.data_root in args.out.parents,"Use an external campaign output")
    if args.stage=="verify-packet":
        verify_packet(args.data_root,args.packet,json.loads(args.header),args.out)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    state=dict(stage=args.stage,started_utc=now(),passed=False,physical_execution=False,case_id=CASE,
               expected_signed_word=WORD,expected_prediction=VALUE,expected_packed_sha256=PACKED,
               code_sha256_lf=fingerprints(),host_python=sys.executable,plus_python=str(args.plus_python))
    started=perf_counter()
    try:
        (prepare if args.stage=="prepare" else execute)(args,state)
    except Exception as exc:
        state.update(error=repr(exc))
        partial=args.out/"transport/receipt.json"
        if partial.exists():
            state.update(transport_sha256=sha256_file(partial),physical_execution=read(partial)["physical_execution"])
        raise
    finally:
        state.update(finished_utc=now(),elapsed_ms=(perf_counter()-started)*1000)
        write(args.out/"smoke.json",state)


if __name__=="__main__":
    main()
