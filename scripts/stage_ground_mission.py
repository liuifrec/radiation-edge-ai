"""Stage the released public NASA bytes for subsequent offline mission execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.ground_mission import validate


def stage(manifest, out):
    plan = json.loads(manifest.read_bytes())
    validate(plan)
    for event in plan["acquisitions"]:
        if not event["delivered"]:
            continue
        for channel, item in event["inputs"].items():
            dest = out / channel / item["filename"]
            if dest.exists():
                if sha256_file(dest) != item["sha256"]:
                    raise ValueError(f"Existing file differs from the public source: {dest}")
                continue
            url = urlsplit(item["url"])
            if (url.scheme != "https" or url.netloc != "nasa-bps-training-data.s3.us-west-2.amazonaws.com"
                    or not url.path.startswith("/Microscopy/")):
                raise ValueError("Unexpected public acquisition URL")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(item["url"], timeout=60) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"Public digest mismatch: {dest.name}")
            temporary = dest.parent / (".download-" + uuid4().hex)
            temporary.write_bytes(raw)
            try:
                os.link(temporary, dest)
            except FileExistsError:
                if sha256_file(dest) != item["sha256"]:
                    raise ValueError(f"Concurrent download identity mismatch: {dest}")
            finally:
                temporary.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stage(args.manifest, args.out)
