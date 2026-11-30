"""Independently audit both mission trials and compare their scientific payloads."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file


def read(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def audit_trial(trial, expected_manifest):
    plan = read(trial/"schedule.json")
    state, result = read(trial/"checkpoint.json"), read(trial/"receipt.json")
    require(sha256_file(trial/"schedule.json") == expected_manifest == state["identity"]["manifest"], "Schedule")
    require(sha256_file(trial/"checkpoint.json") == result["checkpoint_sha256"], "Checkpoint")
    packet = trial/"transmission.zip"
    require(sha256_file(packet) == result["packet_sha256"], "Packet digest")
    require(packet.stat().st_size == result["packet_bytes"] <= plan["downlink_budget_bytes"], "Packet size")
    with ZipFile(packet) as z:
        require(z.testzip() is None, "Packet CRC")
        require(all(z.read(k) == (trial/k).read_bytes() for k in result["output_sha256"]), "Packet/local tables")
        tables = {k: list(csv.DictReader(io.StringIO(z.read(k+".csv").decode()))) for k in (
            "measurements", "qc", "trajectory")}
        members = {k: hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()}
        scope = json.loads(z.read("scope.json"))
        require(scope["models"] == plan["models"] and scope["schedule_sha256"] == expected_manifest, "Packet scope")
    measurements = {r["id"]: r for r in tables["measurements"]}
    require(len(measurements) == len(tables["measurements"]), "Duplicate measurements")
    require(len(tables["qc"]) == len(plan["acquisitions"]) == len(state["events"]), "QC denominator")
    raw = fluorescence = 0
    arrays, timings, groups, peaks = {}, [], {}, []
    for i, v in enumerate(plan["acquisitions"]):
        folder = trial/f"event-{i:03d}"
        require(sha256_file(folder/"event.json") == state["events"][str(i)], "Event digest")
        event = read(folder/"event.json")
        require(v["id"] == event["id"] == tables["qc"][i]["id"], "Event order")
        require(tables["qc"][i]["status"] == event["status"], "QC decision")
        if not v["delivered"]:
            require(event["status"] == "missed" and v["id"] not in measurements, "Missed delivery")
            continue
        require(event["status"] == "measured", "Delivered acquisition rejected")
        for file, h in event["files"].items():
            require(sha256_file(folder/file) == h, file)
        for channel, entry in v["inputs"].items():
            f = folder/(channel+".tif")
            require(sha256_file(f) == entry["sha256"], "Channel identity")
            raw += f.stat().st_size
            fluorescence += f.stat().st_size if channel != "mask" else 0
        row = measurements[v["id"]]
        require(all(str(v[k]) == row[k] for k in ("source", "well", "particle")), "Sample attribution")
        require(all(float(v[k]) == float(row[k]) for k in ("dose_gy", "post_exposure_h")), "Exposure attribution")
        latent = float(np.load(folder/"r1_output.npy", allow_pickle=False).item())
        with (folder/"points.csv").open(encoding="utf-8", newline="") as fh:
            points = list(csv.DictReader(fh))
        count = sum(p["in_target"] == "True" for p in points)
        require(latent == float(row["r1_latent_burden"]) and count == int(row["detected_target_spots"]), "Endpoints")
        group = (row["source"], row["well"], row["particle"], float(row["dose_gy"]), int(row["post_exposure_h"]))
        groups.setdefault(group, []).append((latent,count))
        arrays[v["id"]] = {f: event["files"][f] for f in ("r1_output.npy", "heads.npy", "points.csv", "overlay.png")}
        timings.append(event["models"])
        if event["process_peak_working_set_bytes"] is not None:
            peaks.append(event["process_peak_working_set_bytes"])
    require(len(tables["trajectory"]) == len(groups), "Trajectory strata")
    for r in tables["trajectory"]:
        values = groups[r["source"],r["well"],r["particle"],float(r["dose_gy"]),int(r["post_exposure_h"])]
        require(int(r["n"]) == len(values) and float(r["mean_r1_latent_burden"]) == mean(v[0] for v in values)
                and float(r["mean_detected_target_spots"]) == mean(v[1] for v in values), "Trajectory means")
    require(raw == result["raw_tiff_bytes"] and fluorescence == result["raw_fluorescence_bytes"], "Byte accounting")
    timing = {}
    for name in ("r1","spotiflow"):
        loads = [r[name]["load_and_verify_ms"] for r in timings]
        timing[name] = dict(loads=len(loads), first_load_and_verify_ms=loads[0],
                            subsequent_load_and_verify_median_ms=median(loads[1:]),
                            neural_median_ms=median(r[name]["inference_ms"] for r in timings))
    return dict(receipt_sha256=sha256_file(trial/"receipt.json"), packet_members=members,
                arrays=arrays, events=len(plan["acquisitions"]), measured=len(timings), timing=timing,
                raw_bytes=raw, fluorescence_bytes=fluorescence, supplied_mask_bytes=raw-fluorescence,
                packet_bytes=packet.stat().st_size, peak_working_set_bytes=max(peaks) if peaks else None,
                attempts=result["attempts"])


def audit(manifest, previous, repeated):
    summary = [audit_trial(p, sha256_file(manifest)) for p in (previous, repeated)]
    a,b = summary
    require(a["arrays"] == b["arrays"], "Scientific outputs differ between trials")
    require(a["packet_members"] == b["packet_members"], "Packet members differ between trials")
    require([s["status"] for s in a["attempts"]] == ["interrupted","completed"], "Recovery missing")
    require([s["status"] for s in b["attempts"]] == ["completed"], "Uninterrupted control missing")
    return dict(schema="ground-mission-repeatability-v1", manifest_sha256=sha256_file(manifest),
                matched_neural_arrays=2*len(a["arrays"]), matched_point_tables=len(a["arrays"]),
                matched_overlays=len(a["arrays"]), matched_packet_members=len(a["packet_members"]),
                status="passed", interrupted_trial=a, uninterrupted_trial=b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest","interrupted_trial","uninterrupted_trial","output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    report = audit(args.manifest, args.interrupted_trial, args.uninterrupted_trial)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
