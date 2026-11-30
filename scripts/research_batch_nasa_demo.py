"""Acquire the pinned public 47-crop NASA demo and compare the two CPU batch receipts."""
import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import subprocess
from pathlib import Path
from statistics import median
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware.pretrained_models import model_record, verified_artifact

HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / "docs" / "public_demos" / "nasa_spotiflow_47.csv"
BASE = "https://nasa-bps-training-data.s3.us-west-2.amazonaws.com/Microscopy/"
PANEL_SHA = "fd2eacd8d0101a7e227e8148668c535a9b75dd2b430429f2013ea887d2e35f35"
TRAIN_SHA = "1d8c1c3b92f203a63e37a16d67bd64f231b116db287e6070e2cb2ed2aaad0a22"
LOCATORS_SHA = "8aa0047d3f70547d077d3f9d4053cb5ec598b19b9056ff1588337e2b403ab8df"
KEYS = ["item_id", "source_id", "condition", "target_label", "fitc", "image_sha256", "mask", "mask_sha256"]


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def locators():
    raw = LOCK.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != LOCATORS_SHA:
        raise ValueError("Public locator table differs from the frozen NASA membership")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def stage_native(args):
    """Stage the released archive in a fresh model tree, retaining its pinned license."""
    record = model_record("spotiflow/general", variant="full_int16_transport")
    root = args.data_root.resolve()
    entries = record["artifacts"]
    archive = root / entries["archive"]["path"]
    archive.parent.mkdir(parents=True, exist_ok=False)
    license_path = root / entries["weights_license"]["path"]
    license_path.parent.mkdir(parents=True, exist_ok=True)
    revision = record["provenance"]["model_repository_commit"]
    sources = (
        (license_path, f"https://raw.githubusercontent.com/weigertlab/spotiflow-models/{revision}/LICENSE",
         args.cache / entries["weights_license"]["path"] if args.cache else None, "weights_license"),
        (archive, record["weight_url"], args.cache / entries["archive"]["path"] if args.cache else None, "archive"),
    )
    for dest, url, cached, key in sources:
        with dest.open("xb") as stream:
            if not cached and platform.system() == "Windows" and shutil.which("curl.exe"):
                # Stock Windows curl uses the OS certificate store for the publisher's HTTPS endpoint.
                subprocess.run(["curl.exe", "--proto", "=https", "--proto-redir", "=https",
                                "--fail", "--location", "--silent", "--show-error", "--max-time", "300", url],
                               stdout=stream, check=True)
            else:
                with (cached.open("rb") if cached else urlopen(url, timeout=60)) as source:
                    shutil.copyfileobj(source, stream)
        verified_artifact(record, key, root)
    with ZipFile(archive) as release:
        for key in ("best.pt", "config.yaml", "thresholds.yaml"):
            dest = root / entries[key]["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with release.open("general/"+key) as source, dest.open("xb") as stream:
                shutil.copyfileobj(source, stream)
            verified_artifact(record, key, root)
    print(f"Verified released checkpoint and license in {archive.parent}")


def freeze(panel, training, dest):
    if sha256_file(panel) != PANEL_SHA or sha256_file(training) != TRAIN_SHA:
        raise ValueError("Original training-source panel identities do not match")
    rows = json.loads(panel.read_bytes())["rows"]
    train = {r["sample_id"]: r for r in json.loads(training.read_bytes())["rows"]}
    pointers = []
    for r in rows:
        if r["role"] != "readout" or r["domain"] != "NASA_53BP1":
            continue
        t = train[r["case_id"]]
        if (t["fold_female_role"] != "train" or r["source_id"] != t["source_name"]
                or r["tiff_sha256"] != t["fitc_sha256"] or r["target_label"] != t["target_label"]):
            raise ValueError(f"Training-source membership or TIFF binding failed for {r['case_id']}")
        pointers.append({"item_id": r["case_id"], "source_id": r["source_id"],
                             "condition": f"{r['well']}|{r['particle']}|{r['dose_gy']}Gy|{r['hour']}h",
                             "target_label": r["target_label"], "fitc": t["fitc_filename"], "image_sha256": t["fitc_sha256"],
                             "mask": t["mask_filename"], "mask_sha256": t["mask_sha256"]})
    if len(pointers) != 47:
        raise ValueError("Unexpected frozen membership")
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_csv(dest, KEYS, pointers)


def acquire(args):
    pointers = locators()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in pointers:
        item = {k: row[k] for k in ("item_id", "source_id", "condition", "target_label", "image_sha256", "mask_sha256")}
        item["channel"] = "FITC_53BP1"
        for provider, channel, folder in (("train", "image", "fitc"), ("DAPI_MASK_images", "mask", "mask")):
            name = row[folder]
            if Path(name).name != name:
                raise ValueError("Invalid pinned public filename")
            if args.cache:
                path = (args.cache / folder / name).resolve()
            else:
                dest = args.out / folder
                dest.mkdir(exist_ok=True)
                path = dest / name
                with urlopen(BASE + provider + "/" + quote(name), timeout=30) as res:
                    path.write_bytes(res.read(8 * 1024 * 1024))
            if sha256_file(path) != row[channel + "_sha256"]:
                raise ValueError(f"Public TIFF identity failed for {name}")
            item[channel] = str(path.resolve())
        rows.append(item)
    write_csv(args.out / "manifest.csv", list(rows[0]), rows)


def compare(args):
    a, b = [json.loads((p / "receipt.json").read_bytes()) for p in (args.native, args.onnx)]
    if ([a["backend"], b["backend"]] != ["pytorch", "onnx"] or a["model"] != b["model"]
            or any(x["status"] != "complete" for x in (a, b))):
        raise ValueError("Expected completed paired native and ONNX research runs")
    pointers = locators()
    if len(a["items"]) != len(pointers) or len(b["items"]) != len(pointers):
        raise ValueError("Unexpected membership")
    rows = []
    for x, y, p in zip(a["items"], b["items"], pointers):
        for case in (x, y):
            if any(str(case[k]) != p[k] for k in ("item_id", "image_sha256", "mask_sha256", "target_label",
                                                   "source_id", "condition")):
                raise ValueError("Paired case differs from frozen input/metadata")
        heads = []
        points = []
        for run, item in ((args.native, x), (args.onnx, y)):
            for field in ("heads", "points"):
                path = run / item[field]
                if sha256_file(path) != item["files"][path.name]:
                    raise ValueError("Case output identity mismatch")
            heads.append(np.load(run / item["heads"], allow_pickle=False))
            with (run / item["points"]).open(newline="", encoding="utf-8") as f:
                points.append(list(csv.DictReader(f)))
        diff = np.abs(heads[0] - heads[1])
        # Compare by distance so equal scores or runtime enumeration order cannot alter the pairing.
        def yx(point):
            return [float(point["y"]), float(point["x"])]
        displacement = None
        if len(points[0]) == len(points[1]):
            from scipy.optimize import linear_sum_assignment
            from scipy.spatial.distance import cdist
            if points[0]:
                d = cdist([yx(p) for p in points[0]], [yx(p) for p in points[1]])
                rr, cc = linear_sum_assignment(d)
                displacement = float(d[rr, cc].max())
            else:
                displacement = 0.
        rows.append({"item_id": x["item_id"], "source_id": x["source_id"], "condition": x["condition"],
                         "native_crop": x["crop_count"], "onnx_crop": y["crop_count"],
                         "native_target": x["target_count"], "onnx_target": y["target_count"],
                         "heads_max_abs": float(diff.max()), "heads_mean_abs": float(diff.mean(dtype=np.float64)),
                         "max_paired_displacement_px": displacement})
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "comparison.csv", list(rows[0]), rows)
    conditions = {}
    first_by_source = {}
    for item in a["items"]:
        first_by_source.setdefault(item["source_id"], item)
        key = (item["source_id"], item["condition"])
        conditions.setdefault(key, []).append(item["target_count"])
    groups = [{"source_id": key[0], "condition": key[1], "nuclei": len(counts),
               "native_target_spots": sum(counts), "mean_spots_per_target": sum(counts)/len(counts)}
              for key, counts in sorted(conditions.items())]
    write_csv(args.out / "grouped_counts.csv", list(groups[0]), groups)

    from PIL import Image, ImageDraw
    board = Image.new("RGB", (400*len(first_by_source), 467), "white")
    draw = ImageDraw.Draw(board)
    for index, (source, item) in enumerate(first_by_source.items()):
        path = args.native / item["overlay"]
        if sha256_file(path) != item["files"]["overlay.png"]:
            raise ValueError("Case overlay identity changed")
        with Image.open(path) as overlay:
            board.paste(overlay, (400*index, 30))
        draw.text((400*index+5, 6), f"{source}    {item['item_id']}", fill="black")
        draw.text((400*index+5, 421), f"{item['target_count']} target spots / {item['crop_count']} crop spots", fill="black")
    for left, color, text in ((5, "#28beff", "Target mask"), (115, "green", "Target spot"), (226, "#cc7400", "Other spot")):
        draw.rectangle((left, 449, left+7, 456), fill=color)
        draw.text((left+12, 445), text, fill="black")
    board.save(args.out / "representative_overlays.png")
    result = {
        "scope": "Previously examined NASA training-source patches; no per-focus truth.",
        "accession": "OSD-366", "model": a["model"], "cases": len(rows),
        "public_membership_lf_sha256": LOCATORS_SHA,
        "comparison_script_sha256": sha256_file(Path(__file__)),
        "paired_cases_sha256": sha256_file(args.out / "comparison.csv"),
        "native_receipt_sha256": sha256_file(args.native/"receipt.json"),
        "onnx_receipt_sha256": sha256_file(args.onnx/"receipt.json"),
        "native_checkpoint_sha256": a["runtime"]["artifacts"]["best.pt"],
        "onnx_sha256": b["runtime"]["artifacts"]["onnx"],
        "exact_crop_counts": sum(r["native_crop"] == r["onnx_crop"] for r in rows),
        "exact_target_counts": sum(r["native_target"] == r["onnx_target"] for r in rows),
        "total_native_crop": sum(r["native_crop"] for r in rows),
        "total_native_target": sum(r["native_target"] for r in rows),
        "grouped_counts_sha256": sha256_file(args.out / "grouped_counts.csv"),
        "overlays_sha256": sha256_file(args.out / "representative_overlays.png"),
        "figure_selection": "First native case in original panel order for each training source",
        "host": {"system": platform.system(), "architecture": platform.machine(), "processor": platform.processor()},
        "joined_fp32_head_bytes_per_case": heads[0].nbytes,
        "host_inference_threads": 2,
        "heads_max_abs": max(r["heads_max_abs"] for r in rows),
        "heads_mean_abs": float(np.mean([r["heads_mean_abs"] for r in rows])),
        "max_paired_displacement_px_equal_count_cases": max(
            (r["max_paired_displacement_px"] for r in rows if r["max_paired_displacement_px"] is not None),
            default=None),
        "timing": {k: {"median_backend_ms": median(i["backend_ms"] for i in v["items"]),
                       "median_input_to_count_ms": median(i["input_to_count_ms"] for i in v["items"]),
                       "model_load_count": sum(at["model_loads"] for at in v["attempts"]),
                       "model_load_ms": [at["load_ms"] for at in v["attempts"] if at["model_loads"]]}
                   for k, v in (("native", a), ("onnx", b))},
    }
    if args.historical_native:
        digest = sha256_file(args.historical_native)
        if digest != "a6e94a4a7c72f9df4148105e4333a16a3860ca62c315e3909f620aed6b3f4a3a":
            raise ValueError("Original released-model prediction archive differed")
        with args.historical_native.open(encoding="utf-8") as stream:
            historical = {r["nucleus_id"]: r for r in map(json.loads, stream) if r["model"] == "general"}
        same_counts = 0
        for case in a["items"]:
            archived = historical[case["item_id"]]
            if archived["fitc_sha256"] != case["image_sha256"]:
                raise ValueError("Original native prediction input differed")
            same_counts += archived["count"] == case["crop_count"]
        result["original_native"] = {"archive_sha256": digest, "exact_crop_counts": same_counts}
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    f = subs.add_parser("freeze", help="Reproduce public locator table from the two original signed-off local panels")
    for key in ("panel", "training", "out"):
        f.add_argument("--"+key, type=Path, required=True)
    get = subs.add_parser("acquire")
    get.add_argument("--out", type=Path, required=True)
    get.add_argument("--cache", type=Path, help="Read the pinned TIFFs from an existing development images tree")
    stage = subs.add_parser("stage-native", help="Install the upstream checkpoint in a fresh external model tree")
    stage.add_argument("--data-root", type=Path, required=True)
    stage.add_argument("--cache", type=Path, help="Use an existing external model root as the upstream archive/license cache")
    c = subs.add_parser("compare")
    for key in ("native", "onnx", "out"):
        c.add_argument("--"+key, type=Path, required=True)
    c.add_argument("--historical-native", type=Path, help="Also compare the authenticated prior native JSONL predictions")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.panel, args.training, args.out)
    elif args.action == "acquire":
        acquire(args)
    elif args.action == "stage-native":
        stage_native(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
