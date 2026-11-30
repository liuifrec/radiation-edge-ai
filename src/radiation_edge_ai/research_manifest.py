"""Import declared microscopy acquisitions and bind their paths and identities."""
import csv
import json
import math
from pathlib import Path

from .audit_utils import sha256_file
from .hardware.deployment_catalogue import DNAI

META = ("sample_id", "source_id", "replicate_id", "acquisition_id", "pixel_size_um",
        "particle", "dose_gy", "timepoint_hr")
IMAGES = (".tif", ".tiff", ".npy")
RGB = (".jpeg", ".jpg", ".png", ".tif", ".tiff")


def collection(folder, model):
    """A sidecar supplies acquisition metadata once for a homogeneous image collection."""
    settings = json.loads((folder/"acquisition.json").read_text(encoding="utf-8-sig"))
    if not isinstance(settings, dict) or set(settings) - set(META):
        raise ValueError("acquisition.json must be an object of supported sample metadata fields")
    directories = {"image": folder} if model == DNAI else {name: folder/name for name in ("fitc", "dapi")}
    return folder_rows(directories, settings)


def folder_rows(directories, settings):
    if set(directories) == {"image"}:
        return [dict(settings, item_id=p.stem, image=str(p.resolve())) for p in sorted(directories["image"].iterdir())
                if p.is_file() and p.suffix.lower() in RGB]
    paired = {}
    for ch, suffix in (("fitc", "_proj"), ("dapi", "_DAPI")):
        files = sorted(p for p in directories[ch].iterdir() if p.is_file() and p.suffix.lower() in IMAGES)
        pairs = {}
        for p in files:
            key = p.stem[:-len(suffix)] if p.stem.lower().endswith(suffix.lower()) else p.stem
            if key in pairs:
                raise ValueError(f"Ambiguous {ch} filename for {key}")
            pairs[key] = str(p.resolve())
        paired[ch] = pairs
    if set(paired["fitc"]) != set(paired["dapi"]):
        raise ValueError("Each FITC crop requires a matching DAPI crop by basename")
    return [dict(settings, item_id=k, fitc=v, dapi=paired["dapi"][k]) for k, v in paired["fitc"].items()]


def load_acquisitions(source, model):
    source = Path(source).resolve(strict=True)
    if source.is_dir():
        rows = collection(source, model)
    elif source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if len(set(reader.fieldnames or [])) != len(reader.fieldnames or []):
                raise ValueError("Duplicate CSV column")
            rows = list(reader)
    else:
        raise ValueError("Select a research acquisitions CSV or a collection folder containing acquisition.json")
    if not rows:
        raise ValueError("No input acquisitions found")
    keys = ("image",) if model == DNAI else ("fitc", "dapi")
    allowed = {"item_id", *META, *keys, *(k+"_sha256" for k in keys)}
    result = []
    seen = set()
    groups = {}
    for r in rows:
        if set(r)-allowed or None in r.values():
            raise ValueError("Unknown or incomplete acquisition metadata columns")
        row = {k: str(r.get(k, "")).strip() for k in ("item_id", *META)}
        if any(not row[k] for k in ("item_id", "sample_id", "source_id")) or row["item_id"] in seen:
            raise ValueError("Require a unique item_id and explicit sample_id and source_id")
        seen.add(row["item_id"])
        for k in ("pixel_size_um", "dose_gy", "timepoint_hr"):
            if row[k]:
                value = float(row[k])
                if not math.isfinite(value) or value < 0 or (k == "pixel_size_um" and value == 0):
                    raise ValueError(f"Invalid {k} for {row['item_id']}")
                row[k] = value
        if model == DNAI and row["pixel_size_um"] != .26:
            raise ValueError("This DNAi configuration requires a declared physical pixel size of 0.26 µm")
        membership = tuple(row[k] for k in ("source_id", "replicate_id", "dose_gy", "timepoint_hr", "particle", "pixel_size_um"))
        if groups.setdefault(row["sample_id"], membership) != membership:
            raise ValueError("A sample_id may not combine inconsistent source, replicate, exposure, or pixel scale")
        for k in keys:
            if not r.get(k):
                raise ValueError(f"Missing {k} for {row['item_id']}")
            path = (source.parent / r[k]).resolve(strict=True)
            if not path.is_file() or path.suffix.lower() not in (RGB if model == DNAI else IMAGES):
                raise ValueError(f"Unsupported microscopy image: {path}")
            digest = sha256_file(path)
            if r.get(k+"_sha256") and r[k+"_sha256"].lower() != digest:
                raise ValueError(f"{k} SHA256 differs for {row['item_id']}")
            row.update({k: str(path), k+"_sha256": digest})
        if len(keys) == 2 and row["fitc"] == row["dapi"]:
            raise ValueError("FITC and DAPI must identify separate channel files")
        result.append(row)
    return result
