"""Collate the frozen public test and training-field diagnosis from their linked receipts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from radiation_edge_ai.comet_demo import file_hash, write_json
from radiation_edge_ai.comet_heads import POLICY_SHA


def field_performance(rows):
    truths, predicted, paired = (
        sum(int(r[k]) for r in rows) for k in ("references", "detections", "matched")
    )
    return {
        "fields": len(rows),
        "annotated": truths,
        "predicted": predicted,
        "matched": paired,
        "instance_f1": 2 * paired / (truths + predicted),
        "field_macro_foreground_dice": mean(float(r["union_dice"]) for r in rows),
        "mean_absolute_field_count_error": mean(
            abs(int(r["references"]) - int(r["detections"])) for r in rows
        ),
    }


def tensor_summary(reports):
    return {
        "elements": sum(r["elements"] for r in reports),
        "outside_tolerance": sum(r["outside"] for r in reports),
        "fields_with_exception": sum(r["outside"] > 0 for r in reports),
        "max_abs": max(r["max_abs"] for r in reports),
    }


def logit_channels(run, fields):
    """Audit every raw box-bin and class logit separately against the original tolerance."""
    from contextlib import ExitStack

    totals = {}
    for row in fields:
        with ExitStack() as stack:
            pair = []
            for suffix, key in (("native", "native_sha256"), ("ort", "ort_evidence_sha256")):
                path = run / "raw_head_run" / (row["field"] + "." + suffix + ".npz")
                if file_hash(path) != row[key]:
                    raise ValueError(f"Raw evidence changed for {path.name}")
                pair.append(stack.enter_context(np.load(path, allow_pickle=False)))
            for reported in row["raw_outputs"][:3]:
                name = reported["name"]
                native, ort = (z[name] for z in pair)
                if native.shape[1] != 66:
                    raise ValueError("Expected 4 x 16 DFL channels followed by 2 class logits")
                ref = native.astype(np.float64)
                failed = np.abs(ort - ref) > (1e-4 + 1e-4 * np.abs(ref))
                counts = [
                    int(np.count_nonzero(failed[:, i:j]))
                    for i, j in ((0, 16), (16, 32), (32, 48), (48, 64), (64, 66))
                ]
                if sum(counts) != reported["outside"]:
                    raise ValueError(f"Raw tensor gate decision differs for {name}")
                counter = totals.setdefault(
                    name, dict.fromkeys(("left", "top", "right", "bottom", "classes"), 0)
                )
                for key, count in zip(counter, counts):
                    counter[key] += count
    return totals


def summarize(run, out):
    identities = {}

    def read(rel, expected=None):
        path = run / rel
        sha = file_hash(path)
        if expected and expected != sha:
            raise ValueError(f"Evidence digest mismatch for {rel}")
        identities[rel] = sha
        return json.loads(path.read_text("utf-8"))

    head = read("raw_head_run/head_receipt.json")
    probe = read("decoder_probe/decoder_probe_receipt.json")
    native = read("public_native/native_receipt.json")
    units = read("public_units/unit_receipt.json")
    read("engineering-v2.json", head["manifest_sha256"])
    public = read("public-test-v2.json", native["manifest_sha256"])
    if head["policy_sha256_lf"] != POLICY_SHA or head["weight_sha256"] != native["weight_sha256"]:
        raise ValueError("Protocol or checkpoint mismatch")
    if (
        identities["raw_head_run/head_receipt.json"] != probe["input_receipt_sha256"]
        or identities["public_native/native_receipt.json"] != units["native_receipt_sha256"]
    ):
        raise ValueError("Numerical or scientific receipt chain mismatch")
    field_file = run / "public_native/fields.csv"
    if file_hash(field_file) != native["output_sha256"]["fields.csv"]:
        raise ValueError("Native field results changed")
    with field_file.open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    if [row["field"] for row in table] != [Path(f["image"]).stem for f in public["members"]]:
        raise ValueError("Native field order or membership differs")
    if [r["field"] for r in head["fields"]] != [r["field"] for r in probe["fields"]]:
        raise ValueError("Decoder and raw-head receipts disagree on training fields")
    engineering = {}
    for comparison in ("original_graph", "raw_outputs", "common_host_decode"):
        tensors = [r[comparison] for r in head["fields"]]
        labels = [r["name"] for r in tensors[0]]
        if any([r["name"] for r in group] != labels for group in tensors):
            raise ValueError(f"Inconsistent output heads across fields in {comparison}")
        engineering[comparison] = {
            column[0]["name"]: tensor_summary(column) for column in zip(*tensors)
        }
    for name in probe["fields"][0]["contrasts"]:
        engineering[name] = tensor_summary([r["contrasts"][name] for r in probe["fields"]])
    controls = [
        r["native_host_postprocess_control"]["passed"] and r["native_host_bitwise"]
        for r in head["fields"]
    ]
    semantics = [r["common_host_semantics"] for r in head["fields"]]
    write_json(
        out,
        {
            "schema": "compass-raw-heads-public-summary-v2",
            "source_sha256": identities,
            "revised_engineering_passed": head["passed"],
            "training_fields": len(head["fields"]),
            "native_host_control_pass_fields": sum(controls),
            "candidate_instance_and_mask_pass_fields": sum(s["passed"] for s in semantics),
            "native_instances_on_engineering_fields": sum(s["native_instances"] for s in semantics),
            "engineering": engineering,
            "raw_logits_outside_by_channel_group": logit_channels(run, head["fields"]),
            "memory": head["memory"],
            "public_test": {
                g: field_performance([r for r in table if g == "all" or r["stratum"] == g])
                for g in ("all", "normal", "hard")
            },
            "tail_dna": {
                "ratios_verified": units["ratios_verified"],
                "median_percent": units["median_tail_dna_percent_0_to_100"],
            },
            "public_native_timing": {
                k: median(r[k] for r in native["timings"])
                for k in ("native_predict_s", "host_through_write_s")
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.output)
