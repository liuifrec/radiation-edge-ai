"""Prepare a complete, authenticated acquisition for the two KL720 research routes."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np

from .ground_mission import CHANNELS, validate
from .hardware.pretrained_infer import read_plane
from .research_session_proof import read_json

SCHEDULE_SHA256 = "a39703e237ea7661356f014496df4e2a7b2adef24ccd76a31c107d36cc9ef95d"


def load_schedule(path: Path) -> list:
    """Inherit only acquisition membership, metadata and clock from the CPU protocol."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SCHEDULE_SHA256:
        raise ValueError("Expected the unchanged ground_mission_v1.json schedule")
    plan = read_json(data)
    validate(plan)
    return plan["acquisitions"]


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode("utf8")


def _layout(visit):
    try:
        if (visit["delivered"] is not True or visit["assays"] != ["r1", "spotiflow"]
                or set(visit["inputs"]) != set(CHANNELS)
                or type(visit["target_label"]) is not int or visit["target_label"] < 1
                or any(not isinstance(visit[k], str) or not visit[k] or visit[k].strip() != visit[k]
                       for k in ("id", "source", "well", "particle"))
                or any(type(visit[k]) not in (float, int) or not math.isfinite(visit[k]) or visit[k] < 0
                       for k in ("dose_gy", "post_exposure_h", "simulated_arrival_min"))):
            raise ValueError("Invalid acquisition metadata or undelivered visit")
        names = {}
        for channel in CHANNELS:
            entry = visit["inputs"][channel]
            name = entry["filename"]
            suffix = Path(name).suffix.lower()
            if (Path(name).name != name or PureWindowsPath(name).name != name or ":" in name
                    or suffix not in (".tif", ".tiff", ".npy")
                    or not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64):
                raise ValueError(f"Invalid {channel} filename or digest")
            names[channel] = channel + suffix
        return names
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid acquisition metadata") from exc


def _file(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Unexpected or escaping file {path.name}")
    return path


def _csv(row):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
    return buf.getvalue().encode("utf8")


def _metadata(visit, names):
    inputs = visit["inputs"]
    common = dict(item_id=visit["id"], source_id=visit["source"])
    r1 = dict(**common, sample_id=visit["well"], acquisition_id=visit["id"], particle=visit["particle"],
              timepoint_hr=visit["post_exposure_h"], dose_gy=visit["dose_gy"],
              fitc=names["fitc"], fitc_sha256=inputs["fitc"]["sha256"],
              dapi=names["dapi"], dapi_sha256=inputs["dapi"]["sha256"])
    spot = dict(**common, condition=visit["well"], channel="FITC_53BP1", target_label=visit["target_label"],
                image=names["fitc"], image_sha256=inputs["fitc"]["sha256"],
                mask=names["mask"], mask_sha256=inputs["mask"]["sha256"])
    return {"r1.csv": _csv(r1), "spotiflow.csv": _csv(spot), "visit.json": _json(visit)}


def _inspect(visit, names, folder, destination):
    metadata = _metadata(visit, names)
    if {p.name for p in folder.iterdir()} != set(metadata) | set(names.values()):
        raise ValueError("Unexpected or missing acquisition files")
    digests, qc = {}, {}
    for name, expected in metadata.items():
        if _file(folder / name).read_bytes() != expected:
            raise ValueError(f"Conflicting acquisition metadata in {name}")
        digests[name] = hashlib.sha256(expected).hexdigest()
    for channel, name in names.items():
        path = _file(folder / name)
        try:
            plane, digest = read_plane(path)
        except ImportError as exc:
            raise ValueError(f"Missing image reader dependency: {exc}") from exc
        except (TypeError, AttributeError, EOFError, OverflowError) as exc:
            raise ValueError(f"Unreadable {channel} plane") from exc
        if digest != visit["inputs"][channel]["sha256"]:
            raise ValueError(f"{channel} identity mismatch")
        if not all(113 <= d <= 128 for d in plane.shape):
            raise ValueError("Unsupported acquisition geometry")
        if channel == "mask":
            if plane.dtype.kind not in "iu" or plane.min() < 0 or not np.any(plane == visit["target_label"]):
                raise ValueError("Invalid labelled target mask")
        elif plane.dtype.kind not in "uif" or plane.min() == plane.max():
            raise ValueError(f"Flat or unsupported {channel} plane")
        digests[name] = digest
        qc[channel] = dict(shape=list(plane.shape), dtype=str(plane.dtype), minimum=float(plane.min()),
                           maximum=float(plane.max()), bytes=path.stat().st_size)
    if any(row["shape"] != qc["fitc"]["shape"] for row in qc.values()):
        raise ValueError("Mismatched channel geometry")
    manifests = {key: str(destination / (key + ".csv")) for key in ("r1", "spotiflow")}
    return dict(manifests=manifests, qc=qc, sha256=digests, visit=read_json(metadata["visit.json"]))


def verify(visit, folder: Path, record: dict):
    """Revalidate copies, generated CSV contents and metadata without reading the inbox."""
    folder = Path(folder).absolute()
    if folder.resolve(strict=True) != folder:
        raise ValueError("Unexpected acquisition directory")
    expected = _inspect(visit, _layout(visit), folder, folder)
    if _json(expected) != _json(record):
        raise ValueError("Acquisition receipt differs from the staged files")


def stage(visit, inputs: Path, folder: Path, *, scratch=None) -> dict:
    """Publish the full checked directory at once, never overwriting a prior delivery."""
    names = _layout(visit)
    inputs = Path(inputs).resolve(strict=True)
    folder = Path(folder).absolute()
    if folder.resolve() != folder or inputs == folder or inputs in folder.parents:
        raise ValueError("Choose a separate, unlinked acquisition directory")
    folder.parent.mkdir(parents=True, exist_ok=True)
    # A process exit during intake can leave partial files. Keep them outside
    # the arrival directory so they cannot block or masquerade as a job.
    with TemporaryDirectory(dir=scratch or folder.parent, prefix=".intake-") as tmp:
        work = Path(tmp)
        for channel, name in names.items():
            entry = visit["inputs"][channel]
            raw = _file(inputs / channel / entry["filename"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"{channel} identity mismatch")
            (work / name).write_bytes(raw)
        for name, data in _metadata(visit, names).items():
            (work / name).write_bytes(data)
        record = _inspect(visit, names, work, folder)
        if folder.exists():
            verify(visit, folder, record)
        else:
            work.rename(folder)
        return record
