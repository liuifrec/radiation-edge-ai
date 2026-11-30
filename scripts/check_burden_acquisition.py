"""Check revised acquisition against eight fixed, previously prepared training tensors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.research_acquisition import prepare_burden

REL = Path("models/nasa_bps_53bp1/multimodel_v1_onnx_20261118T011220Z_f49930f7/resnet18/fold_female_role")
INDICES = (0, 4, 48, 52, 96, 100, 144, 148)


def run(root, out):
    manifest = root/REL/"calibration_manifest.csv"
    if sha256_file(manifest) != MANIFEST_SHA:
        raise ValueError("Original training membership changed")
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 192:
        raise ValueError("Expected the 192 original training-only calibration records")
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for i in INDICES:
        r = rows[i]
        if r["fold_female_role"] != "train":
            raise ValueError("Not a training source")
        images = []
        for ch in ("fitc", "dapi"):
            path = root/"data/nasa_bps_microscopy/r1_v2_development/images"/ch/r[ch+"_filename"]
            if sha256_file(path) != r[ch+"_sha256"]:
                raise ValueError("Source image changed")
            with Image.open(path) as plane:
                images.append(np.array(plane))
        actual = prepare_burden(*images)
        archived = root/REL/r["array_file"]
        if sha256_file(archived) != r["array_sha256"]:
            raise ValueError("Archived normalized tensor changed")
        exact = np.array_equal(actual.view(np.uint32), np.load(archived, allow_pickle=False).view(np.uint32))
        cases.append({"item_id": r["sample_id"], "source_id": r["source_name"], "array_sha256": r["array_sha256"],
                      "fitc_sha256": r["fitc_sha256"], "dapi_sha256": r["dapi_sha256"], "exact": bool(exact)})
    result = {"stage": "research_preprocessing_reproduction", "cases": cases, "all_exact": all(r["exact"] for r in cases),
              "manifest_sha256": MANIFEST_SHA, "adapter_sha256": sha256_file(Path(__file__).resolve().parents[1] /
                                                                            "src/radiation_edge_ai/research_acquisition.py")}
    (out/"receipt.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if not result["all_exact"]:
        raise ValueError("Raw channel preparation differs from archived inputs")
    print(f"{len(cases)} training input tensors reproduced exactly")


MANIFEST_SHA = "79aef81e921a723187d73cef5151ff9b943ad486d7e83af19daf063a5b5a1489"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    run(args.data_root, args.out)
