"""Materialize the predeclared counterbalanced Windows campaign and its per-trial sources."""
import argparse
import csv
import json
import random
from pathlib import Path

from freeze_efficiency_inputs import PANELS, checked, save
from radiation_edge_ai.audit_utils import sha256_file

SEED = 20261202
NAMES = ("r1","resnet","spot","dnai")


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def materialize(data, campaign, out):
    refs = campaign/"refs01"
    index = json.loads((refs/"index.json").read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    for name, meta in index.items():
        rows=read_rows(checked(refs/(name+".csv"),meta["panel_sha256"]))
        write_rows(out/(name+"_one.csv"), rows[:1])
    _, source, source_sha = PANELS["spot"]
    companion_rows=read_rows(checked(data/source,source_sha))[8:16]
    if set(r["item_id"] for r in companion_rows).intersection(index["spot"]["ids"]):
        raise ValueError("Companion images overlap timed Spotiflow inputs")
    companion=out/"companion.csv"
    write_rows(companion,companion_rows)
    partner=["--companion-input",str(companion),"--companion-sha256",sha256_file(companion)]
    rng = random.Random(SEED)
    trials = []

    def arm(name, boundary, condition, count, block, period, backend, flags):
        key=f"{name}-{boundary}-{condition}-{block:02d}"
        trial_id=f"{key}-{period}-{backend}"
        source=(out/(name+"_one.csv")) if boundary=="fresh" and count==1 else refs/(name+".csv")
        timeout=360 if name=="dnai" or name=="spot" else 120
        if condition=="sustained_plus_companion":
            timeout=1440
        return {"id":trial_id,"pair_id":key,"block":block,"period":period,"model":index[name]["model"],
                "backend":backend,"boundary":boundary,"condition":condition,"events":count,
                "input":str(source),"input_sha256":sha256_file(source),"out":"trials/"+trial_id,
                "references":str(refs/(name+"_"+backend+".json")),"reference_sha256":index[name][backend],
                "runner_args":flags,"timeout_s":timeout,"reserve_bytes":max(64*1024**2, count*128*1024**2 if name=="dnai" else 0)}

    def phase(configs, blocks):
        orders={}
        for name,boundary,condition,count,flags in configs:
            first=["cpu","kl720"]*(blocks//2)+(["cpu" if rng.randrange(2)==0 else "kl720"] if blocks%2 else [])
            rng.shuffle(first)
            orders[name,boundary,condition]=first
        for block in range(1,blocks+1):
            sequence=list(configs)
            rng.shuffle(sequence)
            for name,boundary,condition,count,flags in sequence:
                if condition=="companion_alone":
                    trials.append(arm(name,boundary,condition,count,block,1,"cpu",flags))
                    continue
                first=orders[name,boundary,condition][block-1]
                for period,backend in enumerate([first,"kl720" if first=="cpu" else "cpu"],1):
                    trials.append(arm(name,boundary,condition,count,block,period,backend,flags))

    primary=[(name,"fresh","primary",1,[]) for name in NAMES]
    primary += [(name,"resident","primary",2 if name=="dnai" else 8,["--full-every","10"]) for name in NAMES]
    phase(primary,8)
    scaling=[(name,"resident","resident_n1",1,["--full-every","10"]) for name in NAMES]
    scaling += [(name,"resident","resident_n4" if name=="dnai" else "resident_n32",
                 4 if name=="dnai" else 32,["--full-every","10"]) for name in NAMES]
    scaling += [(name,"fresh","fresh_n8",8,[]) for name in NAMES if name!="dnai"]
    phase(scaling,3)
    service=["--interval-s","0.5","--deadline-s","0.5","--full-every","10","--offline-guard"]
    phase([("spot","resident","inference_alone",24,service),
           ("spot","resident","inference_plus_companion",24,service+partner),
           ("spot","resident","companion_alone",24,service+partner+["--companion-only"])],3)
    soak=["--interval-s","20","--deadline-s","5","--observation-s","1200","--full-every","10","--offline-guard"]
    phase([("spot","resident","sustained_plus_companion",60,soak+partner)],2)
    spec={"schema":"efficiency_schedule_v1","seed":SEED,"trials":trials,"data_root":str(data),
          "port":81,"plus_python":str(Path.home()/"venvs/kneron720/Scripts/python.exe"),
          "max_elapsed_s":21600,"prior_measurement_s":1200,"max_growth_bytes":20*1024**3,
          "reference_index_sha256":sha256_file(refs/"index.json"),"companion_ids":[r["item_id"] for r in companion_rows]}
    save(out/"schedule.json",spec)
    print(f"{len(trials)} trials; schedule SHA256 {sha256_file(out/'schedule.json')}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--campaign-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    materialize(args.data_root.resolve(),args.campaign_root.resolve(),args.out.resolve())

