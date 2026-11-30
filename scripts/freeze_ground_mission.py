"""Freeze the public NASA training-source mission schedule from authenticated locators."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from research_batch_nasa_demo import locators


def build(inventory):
    cells = defaultdict(list)
    for row in locators():
        well, particle, dose, hour = row["condition"].split("|")
        key = int(hour[:-1]), row["source_id"], particle, float(dose[:-2]), well
        cells[key].append(row)
    with inventory.open(encoding="utf-8-sig", newline="") as stream:
        files = {(r["sample_id"], r["channel"]): r for r in csv.DictReader(stream)}
    visits = []
    for (hour, source, particle, dose, well), rows in sorted(cells.items()):
        for r in sorted(rows, key=lambda x: x["item_id"])[:2]:
            item = r["item_id"]
            inputs = {}
            for channel in ("fitc", "dapi", "mask"):
                f = files[item, channel]
                known = {"mask": "mask_sha256", "fitc": "image_sha256"}.get(channel)
                if known and r[known] != f["sha256"]:
                    raise ValueError(f"Unexpected {item} {channel} identity")
                if Path(f["filename"]).name != f["filename"]:
                    raise ValueError("Invalid public filename")
                inputs[channel] = {k: f[k] for k in ("filename", "url", "sha256")}
            visits.append(dict(id=item, inputs=inputs, delivered=True, source=source, well=well,
                               particle=particle, dose_gy=dose, post_exposure_h=hour,
                               target_label=int(r["target_label"]), assays=["r1", "spotiflow"]))
    visits.insert(3, dict(visits[2], id="SIMULATED-MISSING-ACQUISITION", delivered=False))
    for index, visit in enumerate(visits):
        visit["simulated_arrival_min"] = index * 30
    return {"schema": "radedge.ground-mission/1", "dataset": "NASA BPS microscopy / OSD-366",
            "schedule": "accelerated simulated arrivals; published ground exposures",
            "selection": "First two available IDs per source, well, particle, dose and time in the 47-crop training-source table",
            "backend": "CPUExecutionProvider", "downlink_budget_bytes": 65536, "thumbnail_count": 2,
            "models": {"r1": "a65718a8f07d5bcd8707bae78d8f730d56047db21e575fa55ba5396adc49a07e",
                       "spotiflow": "02f77830ef524c9fe55a71ba2f4e3fe3cf4aeaf914123f256675dfd37b4bf7b4"},
            "acquisitions": visits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(build(args.inventory), indent=2, allow_nan=False) + "\n")
