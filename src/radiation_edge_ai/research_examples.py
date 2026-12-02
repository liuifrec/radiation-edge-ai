"""Prepare a single registered acquisition from the configured local data root."""
import csv
import hashlib
import io
import os
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .desktop_runtime import sha256
from .hardware.deployment_catalogue import RESEARCH_EXAMPLES


def example_path(data_root, model):
    key = RESEARCH_EXAMPLES[model]["item_id"]
    return Path(data_root) / "research_manifests" / "registered" / (key + ".csv")


def prepare_example(data_root, model):
    root = Path(data_root).resolve()
    spec = RESEARCH_EXAMPLES[model]
    source = root / spec["manifest"]
    if not source.is_file():
        raise ValueError(f"Registered example manifest is missing: {source}")
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != spec["manifest_sha256"]:
        raise ValueError(f"Registered example manifest SHA256 differs: {source}")
    rows = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    matches = [row for row in rows if row["item_id"] == spec["item_id"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered acquisition {spec['item_id']} in {source}")
    row = matches[0]
    dest = example_path(root, model)
    if root not in dest.resolve().parents:
        raise ValueError(f"Registered example destination leaves the data root: {dest}")
    for channel, folder in spec["image_folders"].items():
        # Historical CSVs contain absolute Windows paths. Keep the registered basename
        # and image bytes while resolving the asset under the operator's active root.
        asset = (root / folder / PureWindowsPath(row[channel]).name).resolve()
        if root not in asset.parents or not asset.is_file():
            raise ValueError(f"Registered example {channel} file is missing from the data root: {asset}")
        if sha256(asset) != row[channel + "_sha256"].lower():
            raise ValueError(f"Registered example {channel} SHA256 differs: {asset}")
        row[channel] = Path(os.path.relpath(asset, dest.parent)).as_posix()
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=rows.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
    encoded = output.getvalue().encode("utf-8")
    if dest.exists():
        if dest.read_bytes() != encoded:
            raise ValueError(f"Registered example copy was changed: {dest}. Move it aside and select the example again.")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name("." + uuid4().hex + ".tmp")
    try:
        temp.write_bytes(encoded)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest
