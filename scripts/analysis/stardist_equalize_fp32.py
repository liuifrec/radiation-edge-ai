"""Authorized CPU-only StarDist v4 FP32 comparison after training and KL720 placement."""

import argparse
from pathlib import Path

import numpy as np
import stardist_bie as bie
import stardist_stem_equalize as v4
from check_stardist_kl720 import HEADS, check_graph, head_metrics, instances
from stardist_bie import read, sha, write
from stardist_stem_equalize import require


def placement(folder, identity, graph_sha256, training_sha256, plan=None):
    plan = v4.protocol() if plan is None else plan
    path = folder / "screen.json"
    require(sha(path) == identity, "Changed placement receipt")
    record = read(path)
    require(
        record["stage"] == "KL720 IP screen"
        and record["candidate"] == plan["id"]
        and record["image"] == plan["image"]
        and record["onnx_sha256"] == graph_sha256
        and record["export_receipt_sha256"] == training_sha256
        and record["returncode"] == 0
        and record["passed"] is True
        and record["physical_execution"] is False
        and record["artifacts"]["vendor.json"] == sha(folder / "vendor.json"),
        "Placement does not bind this training graph",
    )
    vendor = read(folder / "vendor.json")
    require(
        vendor["stage"] == "KL720 IP evaluation"
        and vendor["support_status"] == "supported"
        and vendor["physical_execution"] is False
        and vendor["positive_evidence"]
        and vendor["cpu_partition_sources"]
        and vendor["cpu_nodes"] == [],
        "Missing full-neural KL720 placement evidence",
    )


def admit(args):
    """Keep the 16 readout arrays closed until all training and placement checks pass."""
    require(args.authorize_readout, "Explicit readout authorization required")
    plan = v4.protocol()
    training = v4.admission(args.source, args.training_sha256)
    digest = training["graph_sha256"]
    placement(args.placement, args.placement_sha256, digest, args.training_sha256)
    parent, inputs, rows, _, shift, _ = v4.training(args.campaign, plan)
    require(
        digest != sha(parent)
        and training["shift_bits"] == shift.tolist()
        and [(r["id"], r["input_sha256"]) for r in training["fields"]]
        == [(r["id"], r["input_sha256"]) for r in rows],
        "Training membership or equalization changed",
    )
    import onnx

    # Rebuild in memory from the frozen ancestor before opening the engineering panel.
    model = onnx.load(str(parent))
    changed = v4.transform(model, shift, plan["target"])
    require(
        training["changed_constants"] == changed
        and model == onnx.load(str(args.source / "optimized.onnx")),
        "Graph differs from the training-defined transformation",
    )
    return digest, inputs


def compare_field(native, ancestor, row, current_dir, parent_dir, inputs, gates):
    require(
        native["field"] == ancestor["field"] == row["id"]
        and native["source_sha256"] == ancestor["source_sha256"] == row["source_sha256"]
        and native["witness"] == ancestor["witness"],
        "Changed readout order or source",
    )
    original = parent_dir / ancestor["witness"]
    current = current_dir / native["witness"]
    require(
        sha(original) == ancestor["witness_sha256"] and sha(current) == native["witness_sha256"],
        "Changed FP32 witness",
    )
    with np.load(original, allow_pickle=False) as before, np.load(current, allow_pickle=False) as after:
        x = bie.load_tensor(inputs, row)
        require(v4.exact(x, after["input"])["bitwise"], "Normalized input changed")
        heads = {}
        for name in HEADS:
            candidate = after["graph_" + name]
            parent = before[name]
            heads[name] = head_metrics(candidate, parent, name, gates)
            heads[name]["different_float_words"] = int(
                np.count_nonzero(candidate.view(np.uint32) != parent.view(np.uint32))
            )
        labels = instances(after["nuclei"], before["nuclei"], gates)
    return {
        **native,
        "witness": "native/" + native["witness"],
        "ancestor_witness_sha256": ancestor["witness_sha256"],
        "vs_ancestor_heads": heads,
        "vs_ancestor_instances": labels,
        "passed": native["passed"] and labels["passed"] and all(h["allclose"] for h in heads.values()),
    }


def run(args):
    digest, inputs = admit(args)
    return compare_panel(args, digest, inputs, v4.protocol(), v4.POLICY)


def compare_panel(args, digest, inputs, plan, protocol_sha):
    policy = bie.policy()
    reference = args.campaign / "stardist_repeat_optimized_parity_01"
    require(sha(reference / "parity.json") == bie.PARITY, "Wrong fixed-repeat FP32 receipt")
    ancestor = read(reference / "parity.json")
    require(
        ancestor["passed"] is True
        and ancestor["graph_sha256"] == plan["ancestor_optimized_sha256"]
        and ancestor["policy_sha256"] == plan["engineering_policy_sha256"],
        "Ancestor mismatch",
    )
    panel = bie.prepared(inputs, plan["inputs_sha256"])["readout"]
    require([r["id"] for r in panel] == [r["field"] for r in ancestor["fields"]], "Changed readout")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "phase": "optimized_fp32",
        "candidate": plan["id"],
        "model_id": plan["model_id"],
        "version": plan["version"],
        "protocol_sha256": protocol_sha,
        "policy_sha256": plan["engineering_policy_sha256"],
        "graph_sha256": digest,
        "training_sha256": args.training_sha256,
        "placement_sha256": args.placement_sha256,
        "ancestor_graph_sha256": ancestor["graph_sha256"],
        "ancestor_parity_sha256": bie.PARITY,
        "inputs_sha256": plan["inputs_sha256"],
        "split_audit_sha256": plan["split_audit_sha256"],
        "script_sha256": sha(Path(__file__)),
        "native_checker_sha256": sha(Path(__file__).with_name("check_stardist_kl720.py")),
        "physical_execution": False,
        "fields": [],
        "passed": False,
    }
    try:
        sub = out / "native"
        ok = check_graph(args.release, sub, args.source / "optimized.onnx", digest)
        native = read(sub / "parity.json")
        result["native_parity_sha256"] = sha(sub / "parity.json")
        require(
            native["graph_sha256"] == digest
            and all(native[k] == ancestor[k] for k in (
                "panel_sha256", "weight_sha256", "native_sha256", "policy_sha256"
            ))
            and len(native["fields"]) == len(panel) == 16,
            "Incomplete native comparison",
        )
        for new, old, row in zip(native["fields"], ancestor["fields"], panel):
            result["fields"].append(compare_field(new, old, row, sub, reference, inputs, policy["fp32"]))
        result["passed"] = ok and native["passed"] and all(f["passed"] for f in result["fields"])
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        write(out / "parity.json", result)
    print("FP32", result["passed"], sha(out / "parity.json"), flush=True)
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "release", "source", "placement", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--training-sha256", required=True)
    parser.add_argument("--placement-sha256", required=True)
    parser.add_argument("--authorize-readout", action="store_true", required=True)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
