"""Freeze, run and audit a five-acquisition, paced R1/Spotiflow local mission replay."""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.efficiency_event_clock import clock_ns
from radiation_edge_ai.efficiency_reference import channels, checked, load_reference
from radiation_edge_ai.hardware.deployment_catalogue import NASA, SPOT
from radiation_edge_ai.research_batch import _json
from radiation_edge_ai.research_workflow import MODEL_RUNTIME, discover


SCRIPT = Path(__file__).resolve()
SOURCE = SCRIPT.parents[2]
ROUTES = {"r1":NASA, "spot":SPOT}
GROUPS = (("r1",(0,1)), ("spot",(3,4)), ("r1",(5,)))
SCHEDULE = (("r1",0,0), ("r1",1,1), ("spot",None,3), ("spot",0,4), ("spot",1,5), ("r1",2,8))


def read(path):
    return json.loads(Path(path).read_bytes())


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def below(root, path):
    resolved = path.resolve()
    checked(root.resolve() in resolved.parents, "Mission path must be under its data root")
    return resolved


def freeze(args):
    root = args.data_root.resolve(strict=True)
    index_file = below(root,args.refs_dir/"index.json")
    checked(sha256_file(index_file) == args.index_sha256, "Campaign index changed")
    index = read(index_file)
    registered = discover(root, scan=False)["runtimes"]
    inputs, routes = {}, {}
    for name, model in ROUTES.items():
        entry = index[name]
        manifest = args.refs_dir/(name+".csv")
        checked(entry["model"] == model and sha256_file(manifest) == entry["panel_sha256"], "Campaign panel changed")
        with manifest.open(encoding="utf-8-sig",newline="") as stream:
            rows = list(csv.DictReader(stream))
        checked([r["item_id"] for r in rows] == entry["ids"],"Campaign membership order differs")
        for row in rows:
            for key in channels(model):
                path = below(root,manifest.parent/row[key])
                checked(sha256_file(path) == row[key+"_sha256"],"Mission source image changed")
                row[key] = str(path)
        inputs[name] = rows
        executable = registered[MODEL_RUNTIME[model]]
        checked(bool(executable), f"Missing registered scientific environment for {name}")
        routes[name] = {"model":model, "manifest_sha256":entry["panel_sha256"],"references":{},
                        "python":executable, "python_sha256":sha256_file(Path(executable))}
        for backend in ("cpu","kl720"):
            path = below(root,args.refs_dir/f"{name}_{backend}.json")
            load_reference(path,entry[backend],model,backend)
            routes[name]["references"][backend] = {"path":str(path.relative_to(root)), "sha256":entry[backend]}
    frames = []
    for ordinal,(route,i,seconds) in enumerate(SCHEDULE):
        frames.append({"id":f"frame-{ordinal:02d}","route":route,"scheduled_s":seconds,
                       "row":None if i is None else inputs[route][i], "available":i is not None})
    plan = {"schema":"efficiency_ground_mission_v1","source_index_sha256":args.index_sha256,
            "mission_script_sha256":sha256_file(SCRIPT),"routes":routes,
            "frames":frames,"groups":[list(ids) for _,ids in GROUPS],"deadline_s":15,"resume_delay_s":2,
            "policy":"One resident runtime per consecutive assay group on each backend. Wait for complete group input; FIFO.",
            "packet_policy":"Deterministic deflated ZIP with stable measurements, provenance, missed frame and Spot point tables.",
            "scope":"Paced replay of authenticated ground microscopy on the Windows workstation"}
    destination = below(root,args.out)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x",encoding="utf-8") as stream:
        json.dump(plan,stream,indent=2,allow_nan=False)
    print(sha256_file(destination))


def feed(plan, out, origin, halt):
    try:
        for frame in plan["frames"]:
            due = origin+round(frame["scheduled_s"]*1e9)
            if halt.wait(max(0,(due-clock_ns())/1e9)):
                return
            arrival = clock_ns()
            row = frame["row"]
            received = {"frame":frame["id"],"scheduled_ns":due,"arrival_ns":arrival,"capture_utc":None,
                        "simulated_arrival_utc":datetime.now(timezone.utc).isoformat(),
                        "available":frame["available"],"reason":None if row else "scheduled simulated unavailability"}
            if row:
                names = channels(plan["routes"][frame["route"]]["model"])
                hashes = {k:sha256_file(Path(row[k])) for k in names}
                checked(hashes == {k:row[k+"_sha256"] for k in names}, "Incomplete acquisition at source handoff")
                received.update(item_id=row["item_id"],source_sha256=hashes)
            received["ready_ns"] = clock_ns()
            _json(out/"arrivals"/(frame["id"]+".json"),received)
    except Exception as exc:
        _json(out/"feeder_failure.json",{"error":repr(exc)})


def ready(out, frame):
    path = out/"arrivals"/(frame["id"]+".json")
    end = clock_ns()+120_000_000_000
    while not path.is_file():
        checked(not (out/"feeder_failure.json").exists(), "Mission feeder stopped")
        checked(clock_ns()<end,"Mission arrival timed out")
        time.sleep(.01)
    data = read(path)
    checked(data["frame"] == frame["id"] and data["available"] == frame["available"],"Invalid ready marker")
    if frame["available"]:
        row = frame["row"]
        checked(data["item_id"] == row["item_id"] and data["source_sha256"] == {
            k:row[k+"_sha256"] for k in channels(ROUTES[frame["route"]])},"Wrong acquisition handoff")
    return data, sha256_file(path)


def audit_group(root, out, plan, backend, g):
    route, ids = GROUPS[g]
    group_dir = out/f"group-{g:02d}"
    product = group_dir/"product"
    receipt = read(product/"receipt.json")
    launch = read(group_dir/"launch.json")
    checked(launch["returncode"] == 0 and launch["command"][0] == plan["routes"][route]["python"],
            "Incorrect scientific runtime in recorded mission launch")
    spec = plan["routes"][route]["references"][backend]
    journal = load_reference(root/spec["path"],spec["sha256"],ROUTES[route],backend)
    checked(receipt["status"]=="complete" and receipt["completed"]==len(ids) and receipt["backend"]==backend
            and receipt["model"]==ROUTES[route] and len(receipt["attempts"])==1,"Group failed or runtime restarted")
    attempt, = receipt["attempts"]
    checked(attempt["model_loads"]==1 and attempt["model_uploads"]==int(backend=="kl720"),"Group model lifetime differs")
    if backend=="kl720":
        physical_file=product/"attempts/000/transport/receipt.json"
        physical=read(physical_file)
        checked(sha256_file(physical_file)==attempt["physical_receipt_sha256"] and physical["status"]=="complete"
                and physical["physical_execution"] and physical["model_uploads"]==1
                and physical["submitted"]==physical["received"]==len(ids),"Group physical transfer incomplete")
    events=[json.loads(line) for line in (product/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    checked(len(events)==len(ids),"Group membership differs")
    records=[]
    for i,(ordinal,event) in enumerate(zip(ids,events)):
        frame=plan["frames"][ordinal]
        row=frame["row"]
        arrival, arrival_sha=ready(out,frame)
        case_path=below(product,product/event["receipt"])
        checked(event["success"] and event["event_id"]==f"event-{i:06d}" and event["source_id"]==row["item_id"]
                and event["neural_calls"]==1 and sha256_file(case_path)==event["receipt_sha256"],"Different group event")
        case=read(case_path)
        expected=journal[row["item_id"]]
        witness=case["witness"]
        for k in ("source_sha256","tensor_bytes_sha256","files","measurements"):
            checked(witness[k]==expected[k],"Mission witness differs: "+k)
        if backend=="kl720":
            checked(witness["packed_sha256"]==expected["packed_sha256"],"Mission fixed input differs")
        for name,digest in case["retained"].items():
            checked(sha256_file(below(product,product/name))==digest,"Retained mission evidence changed")
        for name,digest in expected["files"].items():
            checked(sha256_file(below(case_path.parent,case_path.parent/name))==digest,"Scientific file differs")
        end=event["verified_ns"]
        checked(arrival["scheduled_ns"]<=arrival["arrival_ns"]<=arrival["ready_ns"]<=event["start_ns"]<=end,
                "Mission clocks or causal order differ")
        records.append({"frame":frame["id"],"model":ROUTES[route],"item_id":row["item_id"],"group":g,
                        "arrival_sha256":arrival_sha,"case_sha256":event["receipt_sha256"],
                        "output_directory":str(case_path.parent.relative_to(out)), "source_sha256":witness["source_sha256"],
                        "tensor_bytes_sha256":witness["tensor_bytes_sha256"],"files":witness["files"],
                        "measurements":witness["measurements"],"scheduled_ns":arrival["scheduled_ns"],
                        "arrival_ns":arrival["arrival_ns"],"ready_ns":arrival["ready_ns"],
                        "dispatch_ns":event["start_ns"],"verified_ns":end, "verified_utc":event["verified_utc"],
                        "queue_wait_s":(event["start_ns"]-arrival["ready_ns"])/1e9,
                        "arrival_to_verified_s":(end-arrival["arrival_ns"])/1e9,
                        "deadline_missed":(end-arrival["scheduled_ns"])/1e9 > plan["deadline_s"]})
    return {"group":g,"model":ROUTES[route],"model_loads":1,"model_uploads":attempt["model_uploads"],
            "runtime_initialization_ms":attempt["initialization_ms"],"plus_model_upload_ms":attempt["identity"].get("load_ms"),
            "resident_start_resources":attempt["resident_start_resources"],"resident_end_resources":attempt["resident_end_resources"],
            "receipt_sha256":sha256_file(product/"receipt.json"), "launch_sha256":sha256_file(group_dir/"launch.json"),
            "event_journal_sha256":sha256_file(product/"events.jsonl"),"events":records}


def consume(args):
    root,out,plan=context(args)
    state_path=out/"consumer_state.json"
    if args.resume_sha256:
        checked(sha256_file(state_path)==args.resume_sha256,"Interrupted checkpoint changed")
        state=read(state_path)
        checked(state["status"]=="interrupted" and state["plan_sha256"]==args.plan_sha256
                and state["backend"]==args.backend and len(state["groups"])==1,"Wrong resume boundary")
        for g,digest in enumerate(state["groups"]):
            saved=out/f"group-{g:02d}"/"audit.json"
            checked(sha256_file(saved)==digest and read(saved)==audit_group(root,out,plan,args.backend,g),
                    "Previously committed group is not reproducible")
    else:
        checked(not state_path.exists(),"Mission consumer output already exists")
        state={"plan_sha256":args.plan_sha256,"backend":args.backend,"groups":[]}
    state["status"]="running"
    _json(state_path,state)
    try:
        for g in range(len(state["groups"]),len(GROUPS)):
            route,ids=GROUPS[g]
            group=out/f"group-{g:02d}"
            group.mkdir()
            for ordinal in ids:
                ready(out,plan["frames"][ordinal])
            manifest=group/"source.csv"
            manifest.write_bytes(csv_text([plan["frames"][i]["row"] for i in ids]).encode("utf-8"))
            spec=plan["routes"][route]["references"][args.backend]
            cmd=[plan["routes"][route]["python"],"-B","-u","-m","radiation_edge_ai.efficiency_events","--input",str(manifest),
                 "--input-sha256",sha256_file(manifest),"--data-root",str(root),"--model",ROUTES[route],
                 "--backend",args.backend,"--reference",str(root/spec["path"]),"--reference-sha256",spec["sha256"],
                 "--out",str(group/"product"),"--events",str(len(ids))]
            if args.backend=="kl720":
                cmd += ["--plus-python",str(args.plus_python),"--execute"]
                if args.port is not None:
                    cmd += ["--port",str(args.port)]
            launch=clock_ns()
            with (group/"application.log").open("xb") as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False)
            _json(group/"launch.json",{"command":cmd,"start_ns":launch,"exit_ns":clock_ns(),"returncode":result.returncode})
            checked(result.returncode==0,"Mission group failed; see application.log")
            _json(group/"audit.json",audit_group(root,out,plan,args.backend,g))
            state["groups"].append(sha256_file(group/"audit.json"))
            if args.stop_group_one and g==0:
                state["status"]="interrupted"
                return 75
            _json(state_path,state)
        state["status"]="complete"
        return 0
    except Exception as exc:
        state.update(status="failed",error=repr(exc))
        raise
    finally:
        _json(state_path,state)


def context(args):
    root=args.data_root.resolve(strict=True)
    out=below(root,args.out)
    checked(sha256_file(args.plan)==args.plan_sha256,"Mission plan changed")
    plan=read(args.plan)
    checked(plan["schema"]=="efficiency_ground_mission_v1" and plan["mission_script_sha256"]==sha256_file(SCRIPT)
            and plan["groups"]==[list(x) for _,x in GROUPS]
            and len(plan["frames"])==len(SCHEDULE),"Mission schema or membership differs")
    checked(args.backend!="kl720" or args.execute and args.plus_python,"Physical mission requires explicit execution")
    for route in plan["routes"].values():
        checked(sha256_file(Path(route["python"])) == route["python_sha256"], "Mission scientific executable changed")
    return root,out,plan


def packet(out,plan,backend,groups):
    members={}
    cases={event["frame"]:event for g in groups for event in g["events"]}
    rows=[]
    for frame in plan["frames"]:
        record={"frame":frame["id"],"route":frame["route"],"available":frame["available"]}
        if frame["available"]:
            case=cases[frame["id"]]
            record.update(item_id=case["item_id"],source_sha256=case["source_sha256"],
                          measurements=case["measurements"],model=case["model"])
            if frame["route"]=="spot":
                points=out/case["output_directory"]/"points.csv"
                checked(sha256_file(points)==case["files"]["points.csv"],"Packet point table changed")
                members[frame["id"]+"/points.csv"]=points.read_bytes()
        else:
            missed,_=ready(out,frame)
            record["reason"]=missed["reason"]
        rows.append(record)
    members["measurements.json"]=json.dumps({"backend":backend,"frames":rows},sort_keys=True,
        allow_nan=False,separators=(",",":")).encode("utf-8")
    buffer=io.BytesIO()
    with ZipFile(buffer,"w") as archive:
        for name,content in sorted(members.items()):
            entry=ZipInfo(name,date_time=(1980,1,1,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            archive.writestr(entry,content)
    return buffer.getvalue(),{k:hashlib.sha256(v).hexdigest() for k,v in members.items()}


def trace(args):
    root,out,plan=context(args)
    out.mkdir(parents=True)
    (out/"arrivals").mkdir()
    origin=clock_ns()
    halt=threading.Event()
    thread=threading.Thread(target=feed,args=(plan,out,origin,halt))
    state={"schema":"efficiency_mission_trace_v1","plan_sha256":args.plan_sha256,"backend":args.backend,
           "mode":args.mode,"origin_ns":origin,"scheduled":len(plan["frames"]),
           "expected_available":sum(f["available"] for f in plan["frames"]),
           "transmission":"simulated packet generation only","status":"started"}
    thread.start()
    cmd=[sys.executable,"-B",str(SCRIPT),"_consume","--data-root",str(root),"--out",str(out),
         "--plan",str(args.plan.resolve()),"--plan-sha256",args.plan_sha256,"--backend",args.backend]
    if args.backend=="kl720":
        cmd+=["--plus-python",str(args.plus_python),"--execute"]
        if args.port is not None:
            cmd+=["--port",str(args.port)]
    env=dict(os.environ,PYTHONPATH=str(SOURCE/"src"),PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
    env.pop("REAI_EFFICIENCY_SYNC",None)
    try:
        if args.mode=="interrupted":
            rc=subprocess.run(cmd+["--stop-group-one"],env=env,check=False).returncode
            checked(rc==75,"Expected planned group-boundary interruption")
            saved=out/"consumer_state.json"
            before=sha256_file(saved)
            _json(out/"resume_boundary.json",{"state_sha256":before,"state":read(saved),"stopped_ns":clock_ns()})
            time.sleep(plan["resume_delay_s"])
            cmd+=["--resume-sha256",before]
        checked(subprocess.run(cmd,env=env,check=False).returncode==0,"Mission consumer failed")
        thread.join()
        checked(not (out/"feeder_failure.json").exists(),"Arrival feeder failed")
        groups=[audit_group(root,out,plan,args.backend,i) for i in range(len(GROUPS))]
        payload,members=packet(out,plan,args.backend,groups)
        (out/"packet.zip").write_bytes(payload)
        cases=[e for g in groups for e in g["events"]]
        raw=[Path(f["row"][k]) for f in plan["frames"] if f["available"] for k in channels(ROUTES[f["route"]])]
        state.update(status="complete",groups=[sha256_file(out/f"group-{i:02d}"/"audit.json") for i in range(len(groups))],
                     submitted=len(cases),scheduled=len(plan["frames"]),simulated_unavailable=len(plan["frames"])-len(cases),
                     deadline_misses=sum(e["deadline_missed"] for e in cases),model_switches=len(groups)-1,
                     model_loads=sum(g["model_loads"] for g in groups),model_uploads=sum(g["model_uploads"] for g in groups),
                     input_bytes_across_events=sum(p.stat().st_size for p in raw),
                     unique_input_bytes=sum(p.stat().st_size for p in set(raw)),
                     packet_bytes=len(payload),packet_sha256=sha256_file(out/"packet.zip"),packet_members=members)
    except Exception as exc:
        state.update(status="failed",error=repr(exc))
        raise
    finally:
        halt.set()
        thread.join()
        if (out/"consumer_state.json").is_file():
            state["consumer_state_sha256"]=sha256_file(out/"consumer_state.json")
            state["committed_groups"]=len(read(out/"consumer_state.json")["groups"])
        state["ended_ns"]=clock_ns()
        _json(out/"mission.json",state)


def compare(args):
    root=args.data_root.resolve(strict=True)
    checked(sha256_file(args.plan)==args.plan_sha256,"Mission plan differs")
    plan=read(args.plan)
    checked(plan["mission_script_sha256"]==sha256_file(SCRIPT),"Mission software identity differs")
    records={}
    for backend in ("cpu","kl720"):
        pairs=[]
        for mode in ("complete","interrupted"):
            folder=below(root,getattr(args,backend+"_"+mode))
            state=read(folder/"mission.json")
            checked(state["status"]=="complete" and state["backend"]==backend and state["mode"]==mode
                    and state["plan_sha256"]==args.plan_sha256,"Different mission trace")
            groups=[audit_group(root,folder,plan,backend,i) for i in range(len(GROUPS))]
            for i,g in enumerate(groups):
                path=folder/f"group-{i:02d}"/"audit.json"
                checked(sha256_file(path)==state["groups"][i] and read(path)==g,"Group audit changed")
            payload,members=packet(folder,plan,backend,groups)
            checked((folder/"packet.zip").read_bytes()==payload and sha256_file(folder/"packet.zip")==state["packet_sha256"]
                    and members==state["packet_members"],"Rebuilt mission packet differs")
            pairs.append({"state":state,"events":[e for g in groups for e in g["events"]]})
        first,second=pairs
        for original,replayed in zip(first["events"],second["events"]):
            checked(all(original[k]==replayed[k] for k in ("frame","item_id","model","files","source_sha256",
                        "tensor_bytes_sha256","measurements")),"Interrupted science differs")
        checked(first["state"]["packet_sha256"]==second["state"]["packet_sha256"],"Interrupted packet differs")
        records[backend]={"packet_sha256":first["state"]["packet_sha256"],"packet_bytes":first["state"]["packet_bytes"],
                          "equal_scientific_events":len(first["events"]),"traces":pairs}
    report={"schema":"efficiency_mission_comparison_v1","status":"passed","plan_sha256":args.plan_sha256,
            "within_backend":records,"cross_backend_policy":"Both backends match their own qualified frozen witnesses.",
            "paired_endpoints":[{"frame":cpu["frame"],"model":cpu["model"],"cpu":cpu["measurements"],"kl720":npu["measurements"]}
             for cpu,npu in zip(records["cpu"]["traces"][0]["events"],records["kl720"]["traces"][0]["events"])]}
    with below(root,args.out).open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="action",required=True)
    for name in ("freeze","run","_consume","compare"):
        parser=subs.add_parser(name)
        parser.add_argument("--data-root",type=Path,required=True)
        parser.add_argument("--out",type=Path,required=True)
        if name=="freeze":
            parser.add_argument("--refs-dir",type=Path,required=True)
            parser.add_argument("--index-sha256",required=True)
            continue
        parser.add_argument("--plan",type=Path,required=True)
        parser.add_argument("--plan-sha256",required=True)
        if name=="compare":
            for backend in ("cpu","kl720"):
                for mode in ("complete","interrupted"):
                    parser.add_argument(f"--{backend}-{mode}",type=Path,required=True)
            continue
        parser.add_argument("--backend",choices=("cpu","kl720"),required=True)
        parser.add_argument("--plus-python",type=Path)
        parser.add_argument("--port",type=int)
        parser.add_argument("--execute",action="store_true")
        if name=="run":
            parser.add_argument("--mode",choices=("complete","interrupted"),required=True)
        else:
            parser.add_argument("--stop-group-one",action="store_true")
            parser.add_argument("--resume-sha256")
    args=p.parse_args()
    return {"freeze":freeze,"run":trace,"_consume":consume,"compare":compare}[args.action](args)


if __name__=="__main__":
    raise SystemExit(main())
