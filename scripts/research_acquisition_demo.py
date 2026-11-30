"""Prepare fixed public training-source and intergrader acquisition manifests and audit outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from check_burden_acquisition import INDICES, MANIFEST_SHA, REL
from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.dna_fiber.research_reference_cpu import ARCHIVES, sources
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, NASA, RESNET16
from radiation_edge_ai.research_assay_batch import CPU
from radiation_edge_ai.research_batch import _json, _table


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(root, out):
    out.mkdir(parents=True, exist_ok=False)
    manifest = root/REL/"calibration_manifest.csv"
    if sha256_file(manifest) != MANIFEST_SHA:
        raise ValueError("Original training-only membership changed")
    records = read(manifest)
    rows = []
    for index in INDICES:
        r = records[index]
        if r["fold_female_role"] != "train":
            raise ValueError("Unexpected sample role")
        row = {"item_id": r["sample_id"], "sample_id":r["sample_name"], "source_id":r["source_name"],
               "replicate_id":r["well"], "acquisition_id":r["acquisition"], "particle":r["particle_type"],
               "dose_gy":r["dose_Gy"], "timepoint_hr":r["hr_post_exposure"]}
        for key in ("fitc","dapi"):
            row[key] = str(root/"data/nasa_bps_microscopy/r1_v2_development/images"/key/r[key+"_filename"])
            row[key+"_sha256"] = r[key+"_sha256"]
        rows.append(row)
    _table(out/"burden.csv",list(rows[0]),rows)
    fields = []
    for field, (rows, *_) in sources(root).items():
        r = rows[0][0]
        fields.append({"item_id":field, "source_id":field.split("__")[0], "sample_id":field,
                       "acquisition_id":r["key"], "pixel_size_um":.26,
                       "image":str(root/"data/dnai_public_v2/extracted/zenodo"/r["source"]), "image_sha256":r["source_sha256"]})
    _table(out/"fields.csv",list(fields[0]),fields)


def audit(root, runs, subset=None):
    results = {}
    for model, name in ((NASA,"r1"),(RESNET16,"resnet"),(DNAI,"fiber")):
        if subset and name not in subset:
            continue
        run = runs/name
        state = json.loads((run/"receipt.json").read_bytes())
        if state["model"] != model or state["status"] != "complete" or state["attempts"][0]["model_loads"] != 1:
            raise ValueError("Unexpected runtime receipt")
        summary = {"receipt_sha256": sha256_file(run/"receipt.json"), "cases": len(state["items"])}
        if model != DNAI:
            session = CPU(model, root)
            records = read(root/REL/"calibration_manifest.csv")
            comparisons = []
            for index, item in zip(INDICES, state["items"]):
                r = records[index]
                archive = root/REL/r["array_file"]
                if item["item_id"] != r["sample_id"] or sha256_file(archive) != r["array_sha256"]:
                    raise ValueError("Training reference membership changed")
                original = np.load(archive, allow_pickle=False)
                expected = float(session.infer(original).item())
                comparisons.append({"item_id":r["sample_id"],"tensor_exact": item["input_bytes_sha256"] == hashlib.sha256(original.tobytes()).hexdigest(),
                                    "prediction":item["latent_burden"], "reference":expected,
                                    "absolute_error":abs(expected-item["latent_burden"])})
            summary["cases_compared"] = comparisons
            summary["passed"] = len(comparisons)==len(INDICES) and all(r["tensor_exact"] and r["absolute_error"]==0 for r in comparisons)
        else:
            refs = sources(root)
            fields = []
            for index, item in enumerate(state["items"]):
                rows, _, mask, expected_count = refs[item["item_id"]]
                base=run/f"case-{index:05d}"
                windows=json.loads((base/"windows.json").read_bytes())
                from PIL import Image
                with Image.open(base/"classes.png") as actual, Image.open(mask) as expected:
                    pixel_differences=int(np.count_nonzero(np.asarray(actual)!=np.asarray(expected)))
                fields.append({"field":item["item_id"], "input_words_exact":sum(w["tensor_bytes_sha256"]==hashlib.sha256(
                    np.load(src[1],allow_pickle=False).tobytes()).hexdigest() for w,src in zip(windows,rows)),
                    "raw_logit_files_exact":sum(w["logits_sha256"]==src[-1] for w,src in zip(windows,rows)),
                    "mask_pixels_different":pixel_differences,"valid_fibers":item["valid_fibers"],"archived_count":expected_count})
            summary["fields"]=fields
            summary["passed"]=len(fields)==len(ARCHIVES) and all(f["input_words_exact"]==f["raw_logit_files_exact"]==9 and
                f["mask_pixels_different"]==0 and f["valid_fibers"]==f["archived_count"] for f in fields)
        results[model]=summary
    dest = runs/("audit_"+"_".join(subset)+".json" if subset else "audit.json")
    if dest.exists():
        raise FileExistsError(dest)
    _json(dest, results)
    if not all(v["passed"] for v in results.values()):
        raise ValueError("Adapter readout differs from frozen references")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","audit"))
    parser.add_argument("--only", nargs="+", choices=("r1","resnet","fiber"), help="Audit named completed runs")
    for key in ("data-root","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    if args.action=="prepare":
        prepare(args.data_root.resolve(),args.out.resolve())
    else:
        audit(args.data_root.resolve(),args.out.resolve(),args.only)
