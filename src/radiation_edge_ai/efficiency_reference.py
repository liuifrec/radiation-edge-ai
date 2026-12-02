"""Authenticate a timed event against the frozen output of its own backend."""
import json
from pathlib import Path

from .audit_utils import sha256_file
from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def channels(model):
    if model == DNAI:
        return ("image",)
    if model == SPOT:
        return ("image", "mask")
    if model in (NASA, RESNET16):
        return ("fitc", "dapi")
    raise ValueError("Unknown efficiency model")


def endpoint(model):
    if model == SPOT:
        return {"heads.npy", "points.csv", "overlay.png"}, {"crop_count", "target_count"}
    if model == DNAI:
        logits = {f"logits/00_{i:02d}_field.npy" for i in range(9)}
        return logits | {"fibers.csv", "classes.png", "overlay.png"}, {"valid_fibers", "windows"}
    return {"burden.npy", "overlay.png"}, {"latent_burden"}


def load_reference(path, expected_sha, model, backend):
    path = Path(path)
    checked(sha256_file(path) == expected_sha, "Reference journal SHA256 changed")
    data = json.loads(path.read_bytes())
    checked(data["schema"] == "efficiency_event_reference_v1" and data["model"] == model
            and data["backend"] == backend and backend in ("cpu", "kl720") and data["items"],
            "Reference journal scope differs")
    required, metrics = endpoint(model)
    count = 9 if model == DNAI else 1
    for row in data["items"].values():
        checked(set(row["source_sha256"]) == set(channels(model)) and required <= set(row["files"])
                and set(row["measurements"]) == metrics and len(row["tensor_bytes_sha256"]) == count,
                "Incomplete reference scientific witness")
        if backend == "kl720":
            checked(len(row["packed_sha256"]) == count, "Incomplete fixed transport witness")
    return data["items"]


def verify_case(model, backend, item, case, folder, reference_item, *, packed_sha256=None):
    folder = Path(folder).resolve(strict=True)
    source = {k: item[k+"_sha256"] for k in channels(model)}
    checked(source == reference_item["source_sha256"], "Reference source membership differs")
    if model == DNAI:
        windows = json.loads((folder / "windows.json").read_bytes())
        offsets = [(y,x) for y in (0,256,512) for x in (0,256,512)]
        checked([(w["index"],w["y"],w["x"]) for w in windows] ==
                [(i,y,x) for i,(y,x) in enumerate(offsets)], "DNAi window order differs")
        tensors = [w["tensor_bytes_sha256"] for w in windows]
    else:
        key = "tensor_bytes_sha256" if model == SPOT else "input_bytes_sha256"
        tensors = [case[key]]
    checked(tensors == reference_item["tensor_bytes_sha256"], "Prepared neural tensor identity differs")
    if backend == "kl720":
        checked(packed_sha256 == reference_item["packed_sha256"], "Physical packed input differs")
    measurements = {k: case[k] for k in reference_item["measurements"]}
    checked(measurements == reference_item["measurements"], "Scientific measurements differ")
    verified = {}
    for name, expected in reference_item["files"].items():
        path = (folder / name).resolve(strict=True)
        checked(folder in path.parents and path.is_file(), "Unsafe scientific witness path")
        verified[name] = sha256_file(path)
        checked(verified[name] == expected, f"Scientific result differs: {name}")
    return {"source_sha256":source, "tensor_bytes_sha256":tensors, "files":verified,
            "measurements":measurements, "packed_sha256":packed_sha256}
