"""Reclassify a completed instrumented MNFinder placement run from its immutable files."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from radiation_edge_ai.mnfinder_placement import GRAPH, IMAGE, PARITY, sha
from radiation_edge_ai.nasa_bps import kneron_candidate_screen as sdk


def review(folder, output):
    screen = json.loads((folder / "screen.json").read_bytes())
    if (
        screen["image"] != IMAGE
        or screen["onnx_sha256"] != GRAPH
        or screen["export_receipt_sha256"] != PARITY
        or screen["status"] != "container_exited"
    ):
        raise ValueError("Expected a completed run of the authenticated release")
    files = screen["artifacts"]

    def authenticated(name):
        p = folder / name
        if sha(p) != files[name]:
            raise ValueError(f"Archived placement input changed: {name}")
        return p

    probe = json.loads(authenticated("probe.json").read_bytes())
    if probe["timed_out"] or probe["termination"] != "worker_exited":
        raise ValueError("An incomplete or timed-out evaluation cannot establish all-NPU placement")
    stages = [json.loads(row) for row in authenticated("stages.jsonl").read_text().splitlines()]
    if not any(
        row["stage"] == "kl720_ip_evaluation" and row["state"] == "complete" for row in stages
    ):
        raise ValueError("The KL720 IP evaluator did not complete")
    context = json.loads(authenticated("graph_context.json").read_bytes())
    evidence = []
    for name in sorted(files):
        p = Path(name)
        if p.parent.as_posix() == "artifacts" and p.name.partition("_")[2] in sdk.ARTIFACT_NAMES:
            evidence.append({"name": p.name.partition("_")[2], "path": str(authenticated(name))})
    log = authenticated("evaluation.log").read_text(errors="replace")
    result = sdk.classify_evidence(log, evidence, context)
    distinct = {(n["reported_type"], n["name"]): n for n in result["cpu_nodes"]}
    # Detailed vendor layer rows also map compiled aliases to the original layer.
    origin_types = {(n["name"], n["op_type"]) for n in context["nodes"]}
    row_map = {}
    for row in csv.reader(log.splitlines(), skipinitialspace=True):
        if len(row) >= 4 and row[0].strip().isdigit() and row[3].strip() in ("CPU", "NPU & CPU"):
            row_map.setdefault(row[1].strip(), set()).add((row[2].strip(), row[3].strip()))
    aliases = []
    for kind, name in distinct:
        for origin, device in sorted(row_map.get(name, set())):
            op_types = [op for original, op in origin_types if original == origin]
            if len(op_types) == 1:
                aliases.append(
                    {
                        "compiled": name,
                        "reported_type": kind,
                        "origin": origin,
                        "origin_op": op_types[0],
                        "target": device,
                    }
                )
    out = {
        "schema": "mnfinder_offline_placement_review_v1",
        "original_screen_sha256": sha(folder / "screen.json"),
        "classification_source_sha256": sha(Path(sdk.__file__)),
        "original_classification": screen["support_status"],
        "rerun": False,
        "ptq_attempted": False,
        "physical_execution": False,
        "reviewed_status": result["support_status"],
        "reasons": result["reasons"],
        "cpu_operation_counts": dict(Counter(k for k, n in distinct)),
        "cpu_nodes": list(distinct.values()),
        "detailed_layer_origins": aliases,
        "fresh_report_hashes": {Path(a["path"]).name: sha(Path(a["path"])) for a in evidence},
        "estimated_npu_fps": sorted({a["estimated_npu_fps"] for a in result["positive_evidence"]}),
        "elapsed_worker_s": probe["worker_elapsed_seconds"],
        "elapsed_host_s": screen["elapsed_seconds"],
        "container_oom_killed": json.loads(screen["container_state"]["stdout"])["OOMKilled"],
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(review(a.folder, a.output)["reviewed_status"])
