"""Reproduce the public COMPASS native comet-assay demonstration on DeepComet images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SOURCE = "ad406c77f9e42dc74e9622de1e7f9104d975e40c"
WEIGHT_SHA = "4792f1af1dfeeb038541790bfafc22fb0661c4c98765fce82774eda6b2a51dfd"
ARCHIVE_MD5 = "d20eb1838fb3482428d28d5f179f04f4"
ARCHIVE_SHA = "c071348cdf027bf0eaf433fb57d9cddeee1dc3272401649bdb3ff52f228a09a8"
ARCHIVE_BASE = "deep_comet_annotation(VGG)/image_and_annotation(VGG)/"
SETTINGS = {
    "yolo_conf": 0.2,
    "yolo_iou": 0.5,
    "yolo_max_det": None,
    "yolo_agnostic_nms": True,
    "yolo_imgsz": 960,
    "retina_masks": True,
    "mrcnn_conf": 0.05,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path, algorithm="sha256"):
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(staged, path)


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def tail_dna_percentage(row):
    """Audit the vendor's fraction against its integrated intensities before unit conversion."""
    fraction = float(row["tail_dna_percent"])
    tail = float(row["tail_dna_content"])
    total = float(row["comet_dna_content"])
    if not all(math.isfinite(x) and x >= 0 for x in (fraction, tail, total)):
        raise ValueError("Invalid comet intensity or tail fraction")
    expected = min(1.0, tail / (total + 1e-12))
    if not math.isclose(expected, fraction, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Tail DNA fraction disagrees with the recorded intensity ratio")
    return 100 * fraction


def audit_units(native, output):
    path = native / "comets.csv"
    receipt = json.loads((native / "native_receipt.json").read_text("utf-8"))
    if (
        receipt["weight_sha256"] != WEIGHT_SHA
        or receipt["source_commit"] != SOURCE
        or file_hash(path) != receipt["output_sha256"]["comets.csv"]
    ):
        raise ValueError("Native comet measurements or model identity mismatch")
    values = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values.append(
                {
                    "image": row["image_name"],
                    "detection_index": int(row["detection_index"]),
                    "tail_dna_fraction": float(row["tail_dna_percent"])
                    if row["tail_dna_percent"]
                    else None,
                    "tail_dna_percent_0_to_100": tail_dna_percentage(row)
                    if row["tail_dna_percent"]
                    else None,
                }
            )
    if len(values) != receipt["aggregate"]["detections"]:
        raise ValueError("Comet count differs from the native receipt")
    measured = [
        r["tail_dna_percent_0_to_100"] for r in values if r["tail_dna_percent_0_to_100"] is not None
    ]
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "tail_dna.csv", values)
    write_json(
        output / "unit_receipt.json",
        {
            "schema": "compass-tail-dna-unit-audit-v1",
            "source_commit": SOURCE,
            "native_receipt_sha256": file_hash(native / "native_receipt.json"),
            "verified_vendor_column": "tail_dna_percent",
            "vendor_units": "fraction, 0 through 1",
            "percentage_units": "percent of integrated fluorescence, 0 through 100",
            "measurement_rows": len(values),
            "ratios_verified": len(measured),
            "median_tail_dna_percent_0_to_100": float(np.median(measured)) if measured else None,
            "table_sha256": file_hash(output / "tail_dna.csv"),
        },
    )


PANELS = {
    "original": ("TEST_DATA", 3, 0, "compass-deepcomet-test-six-v1"),
    "engineering-v2": ("TRAIN_DATA", 4, 0, "compass-deepcomet-training-eight-v2"),
    "public-test-v2": ("TEST_DATA", 8, 3, "compass-deepcomet-test-sixteen-v2"),
}


def select_fields(images, difficulty, per_stratum=3, *, split="TEST_DATA", skip=0):
    """Sample by a stable hash of the filename inside a fixed author split and stratum."""
    groups = {"normal": [], "hard": []}
    for member in images:
        name = PurePosixPath(member)
        if split in name.parts and name.suffix.lower() == ".jpg":
            groups[difficulty[name.stem]].append(member)
    if any(len(items) < skip + per_stratum for items in groups.values()):
        raise ValueError("The split lacks the prescribed number of fields per stratum")
    return [
        (key, name)
        for key, items in groups.items()
        for name in sorted(items, key=lambda p: digest(PurePosixPath(p).name.encode()))[
            skip : skip + per_stratum
        ]
    ]


def render_region(region, size):
    """Reconstruct the annotated comet footprint (head disk and outlined tail)."""
    shape = region["shape_attributes"]
    image = Image.new("1", size)
    draw = ImageDraw.Draw(image)
    if shape["name"] == "circle":
        x, y, r = shape["cx"], shape["cy"], shape["r"]
    elif shape["name"] == "polyline":
        xs, ys = shape["all_points_x"], shape["all_points_y"]
        if len(xs) != len(ys) or len(xs) < 4:
            raise ValueError("Invalid head landmarks or tail contour")
        x, y = xs[0], ys[0]
        r = math.hypot(xs[1] - x, ys[1] - y)
        draw.polygon(list(zip(xs[1:], ys[1:])), fill=1)
    else:
        raise ValueError(f"Unsupported VIA annotation {shape['name']!r}")
    if not math.isfinite(r) or r <= 0:
        raise ValueError("Invalid comet head radius")
    draw.ellipse((x - r, y - r, x + r, y + r), fill=1)
    return np.asarray(image, dtype=bool)


def score_masks(refs, preds):
    """Greedy one-to-one matching in descending IoU, deterministic at ties."""
    matches = []
    used_refs, used_preds = set(), set()
    edges = []
    for i, ref in enumerate(refs):
        for j, pred in enumerate(preds):
            intersection = (ref & pred).sum()
            union = (ref | pred).sum()
            if union and 2 * intersection >= union:
                edges.append((-float(intersection / union), i, j))
    for cost, i, j in sorted(edges):
        if i not in used_refs and j not in used_preds:
            matches.append({"reference": i, "prediction": j, "iou": -cost})
            used_refs.add(i)
            used_preds.add(j)
    r, p = refs.any(axis=0), preds.any(axis=0)
    denominator = int(r.sum() + p.sum())
    return matches, (float(2 * (r & p).sum() / denominator) if denominator else 1.0)


def create_overlay(image, refs, preds):
    result = image.convert("RGB")
    for masks, color in [(refs, (0, 245, 255)), (preds, (255, 70, 160))]:
        for mask in masks:
            solid = Image.fromarray(mask.astype(np.uint8) * 255)
            edge = mask & (np.asarray(solid.filter(ImageFilter.MinFilter(3))) == 0)
            result.paste(color, mask=Image.fromarray(edge))
    return result


def canonical(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def panel(archive, cohort="original"):
    split, count, skip, schema = PANELS[cohort]
    if file_hash(archive) != ARCHIVE_SHA or file_hash(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("DeepComet archive identity mismatch")
    with zipfile.ZipFile(archive) as z:
        difficulty = z.read(ARCHIVE_BASE + "image_type_list(normal_hard).csv")
        annotations = z.read(ARCHIVE_BASE + "via_export_csv_191129_drop_duplicates.csv")
        strata = {
            r["file_name"]: r["type"].strip()
            for r in csv.DictReader(io.StringIO(difficulty.decode("utf-8-sig")))
        }
        regions = {}
        for row in csv.DictReader(io.StringIO(annotations.decode("utf-8-sig"))):
            regions.setdefault(Path(row["filename"]).stem, []).append(
                {
                    "id": row[""],
                    "shape_attributes": json.loads(row["region_shape_attributes"]),
                    "region_attributes": json.loads(row["region_attributes"]),
                }
            )
        members = []
        for group, name in select_fields(z.namelist(), strata, count, split=split, skip=skip):
            labels = regions[Path(name).stem]
            members.append(
                {
                    "image": name,
                    "stratum": group,
                    "image_sha256": digest(z.read(name)),
                    "regions_sha256": digest(canonical(labels)),
                    "n_annotations": len(labels),
                }
            )
        manifest = {
            "schema": schema,
            "accession": "10.5281/zenodo.6395303",
            "archive_sha256": ARCHIVE_SHA,
            "via_csv_sha256": digest(annotations),
            "strata_csv_sha256": digest(difficulty),
            "source_commit": SOURCE,
            "weight_sha256": WEIGHT_SHA,
            "settings": SETTINGS,
            "members": members,
            "matching": "descending mask IoU >= 0.5; one-to-one greedy matching",
            "onnx_gate": {
                "rtol": 0.0001,
                "atol": 0.0001,
                "all_elements": True,
                "outputs": ["decoded head", "mask prototypes"],
                "inputs": "all six actual preprocessed FP32 tensors",
            },
        }
        if cohort != "original":
            del manifest["onnx_gate"]
            manifest["protocol_sha256_lf"] = (
                "f07a832352aece404f368735983332281d44d6415cff4b5ff1643a4184dbfd3e"
            )
            manifest["split"] = split
            manifest["skip_per_stratum"] = skip
            manifest["per_stratum"] = count
        return manifest, regions


def verify_source(source, weights):
    git = ["git", "-c", "safe.directory=" + source.as_posix(), "-C", str(source)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        [
            *git,
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            "compass",
            "pyproject.toml",
            "uv.lock",
        ],
        text=True,
    )
    if head != SOURCE or dirty or file_hash(weights) != WEIGHT_SHA:
        raise ValueError("Source checkout or pretrained weight identity mismatch")


def acquire(assets):
    """Download new files and authenticate existing copies without replacing them."""
    import shutil
    import urllib.request

    files = [
        (
            "deep_comet_annotation.zip",
            "https://zenodo.org/records/6395303/files/deep_comet_annotation(VGG).zip?download=1",
            ARCHIVE_SHA,
        ),
        (
            "best_yolo11x_seg.pt",
            "https://drive.usercontent.google.com/download?id=1IvxnmDGQQdRy3cSS1Ty7HusRT21ToyYS&export=download&confirm=t",
            WEIGHT_SHA,
        ),
        (
            "DATA-LICENSE.txt",
            "https://zenodo.org/records/6395303/files/LICENSE?download=1",
            "09ee9e203ad9bb0548ce248e0906ba3215d6feb47e54f02c8fbf82349fe07f39",
        ),
    ]
    assets.mkdir(parents=True, exist_ok=True)
    for name, url, expected in files:
        target = assets / name
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=assets) as tmp:
                path = Path(tmp) / name
                with urllib.request.urlopen(url, timeout=180) as response, path.open("xb") as out:
                    shutil.copyfileobj(response, out)
                if expected and file_hash(path) != expected:
                    raise ValueError(f"Downloaded identity mismatch for {name}")
                # Both paths are on the same volume. Publish only a complete, authenticated file.
                os.link(path, target)
        if expected and file_hash(target) != expected:
            raise ValueError(f"Existing identity mismatch for {name}")


def run_demo(assets, frozen, source, output, cohort="original"):
    from importlib.metadata import version

    import psutil

    weights = assets / "best_yolo11x_seg.pt"
    archive = assets / "deep_comet_annotation.zip"
    manifest, regions = panel(archive, cohort)
    if json.loads(frozen.read_text("utf-8")) != manifest:
        raise ValueError("Frozen evaluation manifest differs from the authenticated archive")
    verify_source(source, weights)
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(source))
    import torch
    from compass.datasets import resize_image
    from compass.models import image_size_for_model, load_model, predict_batch
    from compass.pipeline import PipelineConfig, _process_prediction, filter_enclosed_boxes
    from torchvision.transforms.functional import to_tensor

    torch.set_num_threads(4)
    config = PipelineConfig(assets, output, interactive_review=False)
    started = time.perf_counter()
    model = load_model("yolo", str(weights), "cpu")
    load_seconds = time.perf_counter() - started
    fields, measurements, pair_rows, timings = [], [], [], []
    seen = []

    def save_input(module, args):
        seen.append(args[0].detach().cpu())

    # Ultralytics fuses the eager model on first use and runs a warmup.
    handle = model.model.register_forward_pre_hook(save_input)
    try:
        with zipfile.ZipFile(archive) as z, torch.inference_mode():
            for field in manifest["members"]:
                begin = time.perf_counter()
                member = field["image"]
                name = Path(member).stem
                with Image.open(io.BytesIO(z.read(member))) as opened:
                    image = opened.convert("RGB")
                tensor = resize_image(to_tensor(image), image_size_for_model("yolo"))
                seen.clear()
                neural_start = time.perf_counter()
                pred = predict_batch("yolo", model, [tensor], device="cpu", **SETTINGS)[0]
                predict_s = time.perf_counter() - neural_start
                if not seen:
                    raise RuntimeError("The native network input was not observed")
                np.save(output / (name + ".network_input.npy"), seen[-1].numpy())
                target = {
                    "file_name": Path(member).name,
                    "relative_path": member,
                    "image_path": member,
                    "treatment": "baseline",
                }
                rows, boxes, _, _, _ = _process_prediction(tensor, target, pred, config)
                for row in rows:
                    row["stratum"] = field["stratum"]
                retained = filter_enclosed_boxes(pred["boxes"], pred["scores"])
                if len(retained) != len(rows) or not torch.equal(boxes, pred["boxes"][retained]):
                    raise RuntimeError("Cannot map scored detections back to their masks")
                masks = []
                for idx in retained.tolist():
                    mask = pred["masks"][idx, 0].numpy() >= config.mask_thresh
                    masks.append(
                        np.asarray(
                            Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)
                        )
                    )
                height, width = image.height, image.width
                preds = np.array(masks, dtype=bool).reshape(-1, height, width)
                refs = np.stack([render_region(r, image.size) for r in regions[name]])
                matches, dice = score_masks(refs, preds)
                for match in matches:
                    pair_rows.append({"field": name, **match})
                measurements.extend(rows)
                np.savez_compressed(
                    output / (name + ".masks.npz"),
                    reference=refs,
                    prediction=preds,
                    processed_xyxy=boxes.numpy(),
                    score=pred["scores"][retained].numpy(),
                )
                create_overlay(image, refs, preds).save(output / (name + ".overlay.png"))
                fields.append(
                    {
                        "field": name,
                        "stratum": field["stratum"],
                        "references": len(refs),
                        "detections": len(preds),
                        "matched": len(matches),
                        "union_dice": dice,
                    }
                )
                timings.append(
                    {
                        "field": name,
                        "native_predict_s": predict_s,
                        "host_through_write_s": time.perf_counter() - begin,
                        "network_input_shape": list(seen[-1].shape),
                    }
                )
                print(name, fields[-1], flush=True)
                del pred, tensor, masks, preds, refs
    finally:
        handle.remove()
    write_rows(output / "fields.csv", fields)
    write_rows(output / "comets.csv", measurements)
    write_rows(output / "matches.csv", pair_rows)
    totals = Counter()
    for f in fields:
        totals.update({k: f[k] for k in ("references", "detections", "matched")})
    ref, det, matched = (totals[k] for k in ("references", "detections", "matched"))
    dna = [r["tail_dna_percent"] for r in measurements if r["tail_dna_percent"] is not None]
    receipt = {
        "schema": "native-compass-deepcomet-v1"
        if cohort == "original"
        else "native-compass-deepcomet-test-sixteen-v2",
        "backend": "PyTorch CPU",
        "weight_sha256": WEIGHT_SHA,
        "source_commit": SOURCE,
        "model_loads": 1,
        "source_lock_sha256": file_hash(source / "uv.lock"),
        "weight_bytes": weights.stat().st_size,
        "manifest_sha256": file_hash(frozen),
        "model_load_s": load_seconds,
        "timings": timings,
        "predictor_parameters_after_fusion": sum(p.numel() for p in model.model.parameters()),
        "cpu_threads": torch.get_num_threads(),
        "cpu_identity": platform.processor(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "windows_process_peak_working_set_bytes": getattr(
            psutil.Process().memory_info(), "peak_wset", None
        ),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            key: version(key)
            for key in ["torch", "torchvision", "ultralytics", "numpy", "pillow", "scikit-image"]
        },
        "aggregate": {
            **totals,
            "instance_f1": 2 * matched / (ref + det),
            "field_macro_union_dice": float(np.mean([f["union_dice"] for f in fields])),
            "native_tail_dna_percent_n": len(dna),
            "native_tail_dna_percent_median": float(np.median(dna)) if dna else None,
        },
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.iterdir())},
    }
    write_json(output / "native_receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("acquire").add_argument("assets", type=Path)
    audit = actions.add_parser("audit-units")
    audit.add_argument("native", type=Path)
    audit.add_argument("output", type=Path)
    for name in ("freeze", "native"):
        cmd = actions.add_parser(name)
        cmd.add_argument("assets", type=Path)
        cmd.add_argument("manifest", type=Path)
        choices = tuple(PANELS) if name == "freeze" else ("original", "public-test-v2")
        cmd.add_argument("--cohort", choices=choices, default="original")
        if name == "native":
            cmd.add_argument("source", type=Path)
            cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "acquire":
        acquire(args.assets)
    elif args.action == "audit-units":
        audit_units(args.native, args.output)
    elif args.action == "freeze":
        manifest, _ = panel(args.assets / "deep_comet_annotation.zip", args.cohort)
        write_json(args.manifest, manifest)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        try:
            run_demo(args.assets, args.manifest, args.source.resolve(), args.output, args.cohort)
        except Exception as error:
            if args.output.is_dir():
                write_json(
                    args.output / "failure.json",
                    {
                        "status": "failed",
                        "error": repr(error),
                        "manifest_sha256": file_hash(args.manifest),
                    },
                )
            raise


if __name__ == "__main__":
    main()
