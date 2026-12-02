"""Check independent evidence of planned mission interruption after the qualified science comparison."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def load(path):
    return json.loads(path.read_bytes())


def check_checkpoint(directory, mode, plan_sha, backend, groups, launches, delay_s):
    path = directory / "resume_boundary.json"
    if mode == "complete":
        require(not path.exists(), "Unexpected resume boundary in uninterrupted control")
        return None
    boundary = load(path)
    snapshot = boundary["state"]
    expected = {"plan_sha256": plan_sha, "backend": backend, "groups": groups[:1], "status": "interrupted"}
    require(snapshot == expected, "Interrupted state does not commit exactly the first group")
    # The original checkpoint used Python's native text newlines.
    canonical = json.dumps(snapshot, indent=2, allow_nan=False) + "\n"
    digests = {digest(canonical.replace("\n", end).encode("utf-8")) for end in ("\n", "\r\n")}
    require(boundary["state_sha256"] in digests, "Interrupted checkpoint SHA256 differs")
    stop = boundary["stopped_ns"]
    interval = launches[1]["start_ns"] - stop
    require(launches[0]["exit_ns"] <= stop and interval >= round(delay_s * 1e9), "Missing resume interval")
    return {"checkpoint_sha256": file_hash(path), "interrupted_state_sha256": boundary["state_sha256"],
            "stopped_ns": stop, "next_group_launch_ns": launches[1]["start_ns"],
            "stop_to_next_group_launch_s": interval / 1e9}


def verify_packet(directory, state, plan, members):
    path = directory / "packet.zip"
    require(file_hash(path) == state["packet_sha256"] and path.stat().st_size == state["packet_bytes"],
            "Mission packet bytes differ")
    expected_names = {"measurements.json"} | set(members)
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(set(names) == expected_names and len(names) == len(expected_names), "Packet membership differs")
        hashes = {name: digest(archive.read(name)) for name in names}
        require(hashes == state["packet_members"] and all(hashes[n] == v for n, v in members.items()),
                "Archived scientific member differs")
        table = json.loads(archive.read("measurements.json"))
        require(table["backend"] == state["backend"] and
                [r["frame"] for r in table["frames"]] == [f["id"] for f in plan["frames"]],
                "Packet backend or scheduled frame order differs")
    return table["frames"]


def verify_trace(folder, plan, plan_sha, backend, mode, compared):
    state = load(folder / "mission.json")
    consumer = load(folder / "consumer_state.json")
    groups = state["groups"]
    require(state == compared["state"] and (state["status"], state["mode"], state["backend"], state["plan_sha256"])
            == ("complete", mode, backend, plan_sha), "Mission differs from scored trace")
    require(consumer == {"status": "complete", "plan_sha256": plan_sha, "backend": backend, "groups": groups}
            and file_hash(folder / "consumer_state.json") == state["consumer_state_sha256"],
            "Final consumer state or digest differs")
    require(len(groups) == state["committed_groups"] == len(plan["groups"]) == 3, "Missing committed group")
    arrivals = {}
    for frame in plan["frames"]:
        key = frame["id"]
        marker = load(folder / "arrivals" / (key + ".json"))
        due = state["origin_ns"] + round(frame["scheduled_s"] * 1e9)
        require(key not in arrivals and (marker["frame"], marker["available"], marker["scheduled_ns"])
                == (key, frame["available"], due) and due <= marker["arrival_ns"] <= marker["ready_ns"]
                <= state["ended_ns"], "Arrival identity or pacing differs")
        if frame["available"]:
            expected = {k[:-7]: v for k, v in frame["row"].items() if k.endswith("_sha256")}
            require(marker["source_sha256"] == expected, "Ready acquisition source differs")
        arrivals[key] = marker

    launches, events, points = [], [], {}
    for group_index, ordinals in enumerate(plan["groups"]):
        group = folder / f"group-{group_index:02d}"
        audit = load(group / "audit.json")
        launch = load(group / "launch.json")
        product = group / "product"
        frames = [plan["frames"][i] for i in ordinals]
        require(file_hash(group / "audit.json") == groups[group_index] and audit["group"] == group_index
                and file_hash(group / "launch.json") == audit["launch_sha256"]
                and launch["command"][0] == plan["routes"][frames[0]["route"]]["python"]
                and file_hash(product / "receipt.json") == audit["receipt_sha256"]
                and file_hash(product / "events.jsonl") == audit["event_journal_sha256"], "Group receipt chain differs")
        require(launch["returncode"] == 0 and launch["start_ns"] >= max(arrivals[f["id"]]["ready_ns"] for f in frames)
                and (launches[-1]["exit_ns"] if launches else state["origin_ns"]) <= launch["start_ns"]
                <= launch["exit_ns"] <= state["ended_ns"], "Group launch chronology differs")
        launches.append(launch)
        require(len(audit["events"]) == len(frames), "Group event count differs")
        for index, (frame, event) in enumerate(zip(frames, audit["events"])):
            key, marker = frame["id"], arrivals[frame["id"]]
            case_dir = product / "events" / f"event-{index:06d}"
            require((event["frame"], event["item_id"], event["model"]) ==
                    (key, frame["row"]["item_id"], plan["routes"][frame["route"]]["model"])
                    and event["source_sha256"] == marker["source_sha256"]
                    and event["arrival_sha256"] == file_hash(folder / "arrivals" / (key + ".json"))
                    and event["case_sha256"] == file_hash(case_dir / "event.json"), "Case receipt chain differs")
            require(launch["start_ns"] <= event["dispatch_ns"] <= event["verified_ns"] <= launch["exit_ns"]
                    and all(event[k] == marker[k] for k in ("ready_ns", "arrival_ns", "scheduled_ns"))
                    and event["deadline_missed"] == ((event["verified_ns"] - marker["scheduled_ns"]) / 1e9
                                                     > plan["deadline_s"]), "Event clock or deadline differs")
            for name, expected in event["files"].items():
                asset = (case_dir / name).resolve(strict=True)
                require(case_dir.resolve() in asset.parents and file_hash(asset) == expected, "Changed export: " + name)
            if frame["route"] == "spot":
                points[key + "/points.csv"] = event["files"]["points.csv"]
            events.append(event)
    ids = [f["id"] for f in plan["frames"] if f["available"]]
    require(events == compared["events"] and [e["frame"] for e in events] == ids and len(set(ids)) == 5
            and state["scheduled"] == len(arrivals) == 6 and state["submitted"] == 5
            and state["simulated_unavailable"] == 1 and state["model_uploads"] == 3 * int(backend == "kl720"),
            "Delivered and unavailable event membership differs")
    boundary = check_checkpoint(folder, mode, plan_sha, backend, groups, launches, plan["resume_delay_s"])
    rows = verify_packet(folder, state, plan, points)
    by_id = {e["frame"]: e for e in events}
    for row, frame in zip(rows, plan["frames"]):
        require((row["route"], row["available"]) == (frame["route"], frame["available"]), "Packet frame differs")
        if frame["available"]:
            expected = by_id[frame["id"]]
            require(all(row[k] == expected[k] for k in ("model","item_id","source_sha256","measurements")),
                    "Packet endpoint differs")
        else:
            require(row["reason"] == arrivals[frame["id"]]["reason"] == "scheduled simulated unavailability",
                    "Simulated unavailable frame differs")
    return {"mission_sha256": file_hash(folder / "mission.json"), "consumer_state_sha256": state["consumer_state_sha256"],
            "frames": ids, "packet_sha256": state["packet_sha256"], "boundary": boundary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "comparison", "out", "cpu-complete", "cpu-interrupted", "kl720-complete", "kl720-interrupted"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--comparison-sha256", required=True)
    args = parser.parse_args()
    require(file_hash(args.plan) == args.plan_sha256 and file_hash(args.comparison) == args.comparison_sha256,
            "Frozen plan or scored comparison changed")
    plan, scored = load(args.plan), load(args.comparison)
    require(plan["schema"] == "efficiency_ground_mission_v1" and scored["schema"] == "efficiency_mission_comparison_v1"
            and scored["status"] == "passed" and scored["plan_sha256"] == args.plan_sha256, "Invalid comparison scope")
    result = {"schema": "efficiency_resume_independent_v1", "status": "passed", "plan_sha256": args.plan_sha256,
              "comparison_sha256": args.comparison_sha256, "checks": {}}
    for backend in ("cpu", "kl720"):
        trials = scored["within_backend"][backend]
        for i, mode in enumerate(("complete", "interrupted")):
            key = backend + "_" + mode
            check = verify_trace(getattr(args, key), plan, args.plan_sha256, backend, mode, trials["traces"][i])
            require(check["packet_sha256"] == trials["packet_sha256"], "Within-backend packet differs")
            result["checks"][key] = check
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
