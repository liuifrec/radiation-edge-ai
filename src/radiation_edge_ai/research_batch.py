"""Run registered Spotiflow CPU inference on a single image, image folder, or batch CSV."""
import argparse
import csv
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware import spotiflow
from radiation_edge_ai.hardware.pretrained_infer import read_plane
from radiation_edge_ai.research_batch_runtime import MODEL, SpotiflowCPU

EXTENSIONS = (".npy", ".tif", ".tiff")
OPTIONAL = {"channel", "mask", "target_label", "source_id", "condition", "image_sha256", "mask_sha256"}
MEASURE = ["item_id", "source_id", "condition", "channel", "target_label", "crop_count",
           "target_count", "height", "width", "backend_ms", "input_to_count_ms"]
POINT = ["item_id", "point_index", "y", "x", "confidence", "in_target"]


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _json(path, data):
    temp = path.with_name("." + uuid4().hex)
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _table(path, fields, rows):
    temp = path.with_name("." + uuid4().hex)
    with temp.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


@contextmanager
def _exclusive(out):
    # Process-scoped byte lock releases after an interrupted process on Windows and POSIX.
    with (out / ".run.lock").open("a+b") as file:
        if file.tell() == 0:
            file.write(b"0")
            file.flush()
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another process is already writing this run") from exc
        yield


def _rows(source):
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    elif source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames or []
            if (not {"item_id", "image"}.issubset(fields) or len(set(fields)) != len(fields)
                    or set(fields) - OPTIONAL - {"item_id", "image"}):
                raise ValueError("CSV needs item_id,image and supported optional columns")
            rows = list(reader)
            if any(None in row or None in row.values() for row in rows):
                raise ValueError("CSV row has missing or excess columns")
            return rows
    else:
        images = [source]
    return [{"image": str(path), "item_id": path.stem} for path in images]


def _plan(source):
    rows = _rows(source)
    seen = set()
    items = []
    for row in rows:
        item_id = row["item_id"].strip()
        channel = row.get("channel", "").strip() or "grayscale"
        if not item_id or item_id in seen or channel not in ("grayscale", "FITC_53BP1"):
            raise ValueError("Each item needs a unique ID and a grayscale or FITC_53BP1 channel")
        seen.add(item_id)
        item = {"item_id": item_id, "source_id": row.get("source_id", ""), "condition": row.get("condition", ""),
                "channel": channel, "target_label": None, "mask": None, "mask_sha256": None}
        if bool(row.get("mask")) != bool(row.get("target_label")):
            raise ValueError(f"{item_id}: supply both mask and target_label")
        if row.get("mask"):
            item["target_label"] = int(row["target_label"])
            if item["target_label"] < 1:
                raise ValueError(f"{item_id}: target_label must be a positive integer")
        if not row.get("image") or (row.get("mask_sha256") and not row.get("mask")):
            raise ValueError(f"{item_id}: missing image or mask")
        for key in ("image", "mask"):
            if row.get(key):
                path = (source.parent / row[key]).resolve(strict=True)
                if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                    raise ValueError(f"{item_id}: expected a TIFF or .npy plane for {key}")
                digest = sha256_file(path)
                if row.get(key + "_sha256") and row[key + "_sha256"].lower() != digest:
                    raise ValueError(f"{item_id}: {key} SHA256 mismatch")
                item.update({key: str(path), key + "_sha256": digest})
        items.append(item)
    if not items:
        raise ValueError("No supported input images found")
    return items


def _overlay(path, image, mask, label, points, assigned):
    from PIL import Image, ImageDraw

    lo, hi = np.percentile(image, [1, 99.8])
    norm = np.clip((image.astype(np.float64) - lo) / max(float(hi - lo), 1e-12), 0, 1)
    rgb = np.repeat((255 * norm).astype(np.uint8)[..., None], 3, axis=2)
    if mask is not None:
        inside = mask == label
        pad = np.pad(inside, 1, mode="constant")
        border = inside & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
        rgb[border] = [40, 190, 255]
    scale = 3
    figure = Image.fromarray(rgb).resize((image.shape[1]*scale, image.shape[0]*scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(figure)
    for (y, x), keep in zip(points, assigned):
        cx, cy = (x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5
        draw.ellipse((cx-4, cy-4, cx+4, cy+4), outline="orange" if keep is False else "lime", width=2)
    figure.save(path)


def _infer(item, runtime, folder):
    start = perf_counter()
    image, digest = read_plane(Path(item["image"]))
    if digest != item["image_sha256"] or image.dtype.kind not in "uif":
        raise ValueError("Input changed or is not real-valued fluorescence")
    mask = None
    if item["mask"]:
        mask, digest = read_plane(Path(item["mask"]))
        if (digest != item["mask_sha256"] or mask.dtype.kind not in "iu" or mask.shape != image.shape
                or np.any(mask < 0) or not np.any(mask == item["target_label"])):
            raise ValueError("Mask changed or has invalid labels, geometry, or missing target")
    tensor = spotiflow.prepare_input(image)
    if not np.isfinite(tensor).all():
        raise ValueError("Preprocessing produced a nonfinite input")
    ready = perf_counter()
    heads = runtime.predict(tensor)
    inferred = perf_counter()
    decoded = spotiflow.decode_heads(heads, image.shape, runtime.threshold)
    points = decoded["points"]
    assigned = [None] * len(points)
    if mask is not None:
        _, assigned, _ = spotiflow.target_assignment(mask, item["target_label"], points, len(points))
    done = perf_counter()
    details = [{"item_id": item["item_id"], "point_index": i, "y": float(y), "x": float(x),
                    "confidence": float(conf), "in_target": keep}
               for i, ((y, x), conf, keep) in enumerate(zip(points, decoded["confidence"], assigned))]
    _table(folder / "points.csv", POINT, details)
    np.save(folder / "heads.npy", heads, allow_pickle=False)
    _overlay(folder / "overlay.png", image, mask, item["target_label"], points, assigned)
    tensor_sha256 = hashlib.sha256(tensor.tobytes()).hexdigest()
    files = {f: sha256_file(folder/f) for f in ("heads.npy", "points.csv", "overlay.png")}
    exported = perf_counter()
    return {
        **item, "crop_count": len(points), "target_count": sum(assigned) if mask is not None else None,
        "height": image.shape[0], "width": image.shape[1], "backend_ms": (inferred-ready)*1000,
        "preprocessing_ms": (ready-start)*1000, "postprocessing_ms": (exported-inferred)*1000,
        "input_to_count_ms": (done-start)*1000, "tensor_bytes_sha256": tensor_sha256,
        "files": files,
    }


def _read_case(folder, item):
    case = json.loads((folder / "case.json").read_bytes())
    if (any(case.get(k) != v for k, v in item.items()) or
            set(case["files"]) != {"heads.npy", "points.csv", "overlay.png"} or
            any(sha256_file(folder / f) != h for f, h in case["files"].items())):
        raise ValueError(f"Saved case identity or output hash changed for {item['item_id']}")
    return case


def _exports(out, items):
    _table(out / "measurements.csv", [*MEASURE, "preprocessing_ms", "postprocessing_ms"], items)

    def points():
        for item in items:
            with (out / item["points"]).open(newline="", encoding="utf-8") as file:
                yield from csv.DictReader(file)
    _table(out / "points.csv", POINT, points())


def run(args, emit=None, factory=SpotiflowCPU):
    out = Path(args.out).resolve()
    root = Path(args.data_root).resolve()
    source = Path(args.input).resolve(strict=True)
    if out == root or not out.is_relative_to(root) or (source.is_dir() and out.is_relative_to(source)):
        raise ValueError("Choose a fresh run directory under the external data root and outside the input folder")
    if args.resume and not (out / "plan.json").is_file():
        raise ValueError("Resume requires an existing research batch plan")
    items = _plan(source)
    out.mkdir(parents=True, exist_ok=args.resume)
    with _exclusive(out):
        return _run_locked(args, source, items, out, root, factory, emit or (lambda event: None))


def _run_locked(args, source, items, out, root, factory, emit):
    started = perf_counter()
    plan = {"schema": 1, "source": str(source), "model": args.model, "backend": args.backend, "items": items,
            "launcher_sha256": sha256_file(Path(__file__)), "data_root": str(root)}
    plan_path = out / "plan.json"
    if args.resume:
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError("Input membership, hashes, software or backend changed since this run began")
    else:
        _json(plan_path, plan)
    state_path = out / "receipt.json"
    previous = json.loads(state_path.read_bytes()) if args.resume and state_path.exists() else {}
    if previous and previous.get("plan_sha256") != sha256_file(plan_path):
        raise ValueError("Saved plan identity changed")
    for index, item in enumerate(previous.get("items", [])):
        folder = out / "items" / f"{index:05d}"
        if sha256_file(folder / "case.json") != item["case_sha256"]:
            raise ValueError(f"Saved case identity changed for {item['item_id']}")
        _read_case(folder, items[index])
    if previous.get("status") == "complete":
        if any(sha256_file(out / f) != h for f, h in previous["exports"].items()):
            raise ValueError("Completed batch export hash changed")
        return previous
    state = {"schema": 1, "status": "running", "started_utc": previous.get("started_utc", _utc()),
             "plan_sha256": sha256_file(plan_path), "model": args.model, "backend": args.backend,
             "runtime": previous.get("runtime"), "total": len(items), "completed": 0, "items": [],
             "attempts": previous.get("attempts", []), "scientific_scope": "research input; exploratory spot counts"}
    attempt = {"utc": _utc(), "model_loads": 0}
    state["attempts"].append(attempt)
    case_root = out / "items"
    case_root.mkdir(exist_ok=True)
    active = None
    runtime = None
    try:
        for index, item in enumerate(items):
            active = item["item_id"]
            folder = case_root / f"{index:05d}"
            if not folder.exists():
                if args.cancel_file and Path(args.cancel_file).exists():
                    state["status"] = "cancelled"
                    break
                if runtime is None:
                    tick = perf_counter()
                    runtime = factory(args.model, args.backend, root)
                    attempt.update(model_loads=1, load_ms=(perf_counter()-tick)*1000)
                    if state["runtime"] is not None and state["runtime"] != runtime.identity:
                        raise ValueError("Runtime or registered artifacts changed since the initial attempt")
                    state["runtime"] = runtime.identity
                    _json(state_path, state)
                stage = case_root / (".attempt-" + uuid4().hex)
                stage.mkdir()
                case = _infer(item, runtime, stage)
                _json(stage / "case.json", case)
                stage.rename(folder)
            else:
                case = _read_case(folder, item)
            base = folder.relative_to(out).as_posix()
            case.update(overlay=base+"/overlay.png", points=base+"/points.csv", heads=base+"/heads.npy",
                        case_sha256=sha256_file(folder / "case.json"))
            state["items"].append(case)
            state["completed"] += 1
            _json(state_path, state)
            emit({"event": "progress", "item_id": active, "completed": index+1, "total": len(items)})
        else:
            state["status"] = "complete"
        _exports(out, state["items"])
        state["exports"] = {f: sha256_file(out / f) for f in ("measurements.csv", "points.csv")}
    except Exception as exc:
        state.update(status="failed", failed_item=active, error=str(exc))
        raise
    finally:
        attempt.update(status=state["status"], elapsed_ms=(perf_counter()-started)*1000)
        state["updated_utc"] = _utc()
        _json(state_path, state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[MODEL], required=True)
    parser.add_argument("--backend", choices=("pytorch", "onnx"), required=True)
    for name in ("input", "out", "data-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cancel-file", type=Path)
    try:
        result = run(parser.parse_args(argv), emit=lambda x: print(json.dumps(x), flush=True))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError, KeyError) as exc:
        print(f"Research batch failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({"event": "finished", "status": result["status"]}), flush=True)
    return 0 if result["status"] == "complete" else 130


if __name__ == "__main__":
    raise SystemExit(main())
