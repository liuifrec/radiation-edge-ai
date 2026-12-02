"""Run the released DeepFoci three-channel model on one designated public training crop."""

import argparse
import codecs
import hashlib
import io
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .audit_utils import sha256_file
from .mndino_demo import verify_source, write_json
from .mnfinder_screen import require_sha

REV = "c22b752569e4ef582e32c9158a522aeae5b9234a"
WEIGHT = "3f4f8e82ab5fbe30f2946f78efcb70a05b2e3fc36875a0a74c29b3bc2ff80e33"
CHANNELS = ("53BP1", "gH2AX", "DAPI")
DIGESTS = (
    "54e7e943f7c8bda12ebb92c190925cab33ee8f75bb7d65f254dfa9c2663afe7f",
    "3fd26f7ec6948362933087f98998b53be7f13f848a29fd309f2b650bc4b3df01",
    "cce830208b547b86965865ea2e57efa34e78fed8560e1e80d8263f83b85b1390",
)
LABELS_SHA = "7caca23a80e055982e28ba93f7ea326b62251435a1fc50291d5205f59cfa2bd3"
RANGE = "bytes 0-49330931/49567373752"
ARCHIVE = "https://zenodo.org/records/5549971/files/cell_lines_NHDF.zip?download=1"
GRID = np.array([505, 681, 48])
SOURCE = np.array([1010, 1362, 50])
ORIGIN = np.array([(505 - 96) // 2, (681 - 96) // 2, 0])
QUADRANTS = np.array([[78, 122, 0], [78, 462, 0], [330, 122, 0], [330, 462, 0]])


def red_channel(root):
    import zlib

    recovered = root / "data_53BP1.tif"
    if recovered.is_file():
        require_sha(recovered, DIGESTS[0])
        return recovered
    prefix = root / "first-members.bin"
    if prefix.is_file():
        with prefix.open("rb") as stream:
            stream.seek(309)
            data = stream.read(49330624)
    else:
        request = Request(ARCHIVE, headers={"Range": "bytes=0-49330931"})
        with urlopen(request, timeout=90) as stream:
            if stream.status != 206 or stream.headers.get("Content-Range") != RANGE:
                raise ValueError("Server did not supply the named bounded publication range")
            data = stream.read(49330933)[309:]
    if (
        len(data) != 49330623
        or zlib.crc32(data) != 0xA35E6292
        or hashlib.sha256(data).hexdigest() != DIGESTS[0]
    ):
        raise ValueError("Unexpected 53BP1 member identity")
    return io.BytesIO(data)


def acquire_channels(out):
    """Recover four registered stored members using authenticated, bounded byte ranges."""
    out.mkdir(parents=True, exist_ok=True)
    offset = 223
    group = "NHDF/NHDF_30min PI/IR 0,5Gy_30min PI/0001/"
    # Registered ZIP ordering for the first numeric field of this training group.
    members = (
        ("data_53BP1.tif", 49330623, DIGESTS[0]),
        ("data_DAPI.tif", 52286283, DIGESTS[2]),
        ("data_gH2AX.tif", 48837449, DIGESTS[1]),
        ("labels.json", 4559, LABELS_SHA),
    )
    for name, size, digest in members:
        start = offset + 30 + len((group + name).encode())
        end = start + size - 1
        offset = end + 1
        path = out / name
        if not path.exists():
            partial = out / (name + ".part")
            request = Request(
                ARCHIVE + "&member=" + name, headers={"Range": f"bytes={start}-{end}"}
            )
            with urlopen(request, timeout=120) as stream:
                if (
                    stream.status != 206
                    or stream.headers.get("Content-Range") != f"bytes {start}-{end}/49567373752"
                ):
                    raise ValueError("Unexpected public archive range")
                with partial.open("xb") as dest:
                    shutil.copyfileobj(stream, dest, 1024 * 1024)
            require_sha(partial, digest)
            partial.rename(path)
        require_sha(path, digest)


def crop_points(points, origin=ORIGIN):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    converted = np.rint((points[:, [1, 0, 2]] - 1) * GRID / SOURCE).astype(int) - origin
    return converted[((converted >= 0) & (converted < (96, 96, 48))).all(1)]


def released_detector(root):
    """Load the authenticated authors' checkpoint using the restricted deserializer."""
    import torch

    upstream = root / "upstream"
    verify_source(upstream, REV)
    package = upstream / "python/foci_detection_training"
    weights = package / "detection_model.pt"
    require_sha(weights, WEIGHT)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(package.resolve()), str((upstream / "python/utils").resolve())]
    import unet3d
    from utils.log import Log

    allowed = [
        unet3d.Unet3d,
        unet3d.unetConv3,
        unet3d.unetUp,
        unet3d.unetConvT3,
        Log,
        torch.nn.Sequential,
        torch.nn.Conv3d,
        torch.nn.ConvTranspose3d,
        torch.nn.BatchNorm3d,
        set,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        codecs.encode,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(weights, map_location="cpu", weights_only=True)


def run(root, source_dir, labels_path, out, quadrants=False):
    import tifffile
    import torch
    from scipy.ndimage import zoom

    require_sha(labels_path, LABELS_SHA)
    model = released_detector(root)
    from norm_percentile_nocrop import norm_percentile_nocrop
    # The published prediction example uses the mode serialized in the checkpoint.
    origins = QUADRANTS if quadrants else [ORIGIN]
    patches = [[] for _ in origins]
    prepare_start = time.perf_counter()
    for index, channel in enumerate(CHANNELS):
        if index == 0 and not (source_dir / "data_53BP1.tif").is_file():
            raw = tifffile.imread(red_channel(root))
        else:
            path = source_dir / f"data_{channel}.tif"
            require_sha(path, DIGESTS[index])
            raw = tifffile.imread(path)
        if list(raw.shape) != SOURCE.tolist() or raw.dtype != np.uint16:
            raise ValueError(f"Unexpected geometry or type for {channel}")
        resized = zoom(raw, GRID / SOURCE, order=1)
        norm = norm_percentile_nocrop(resized, 0.0001)
        for origin, patch in zip(origins, patches):
            patch.append(
                norm[origin[0] : origin[0] + 96, origin[1] : origin[1] + 96, :].astype("float32")
            )
        del raw, resized, norm
    prepare_time = time.perf_counter() - prepare_start
    torch.set_num_threads(2)
    labels = json.loads(labels_path.read_text())
    rows = []
    for i, (origin, patch) in enumerate(zip(origins, patches)):
        destination = out / f"quadrant-{i}" if quadrants else out
        if quadrants:
            destination.mkdir(exist_ok=False)
        measure(model, patch, origin, labels, prepare_time, destination)
        if quadrants:
            receipt = destination / "native.json"
            rows.append(
                {
                    "name": destination.name,
                    "sha256": sha256_file(receipt),
                    "results": json.loads(receipt.read_text())["measurements"],
                }
            )
    if quadrants:
        write_json(
            out / "quadrants.json",
            {
                "protocol": "deepfoci-nhdf-quadrants-v1",
                "one_model_load": True,
                "shared_preprocessing_seconds": prepare_time,
                "crops": rows,
            },
        )


def measure(model, patch, origin, labels, prepare_time, out):
    import torch
    from evaluate_detections import detect
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    x = torch.from_numpy(np.stack(patch)[None])
    start = time.perf_counter()
    with torch.inference_mode():
        raw = model(x).numpy()[0]
    seconds = time.perf_counter() - start
    if raw.shape != (3, 96, 96, 48) or not np.isfinite(raw).all():
        raise ValueError("Nonfinite or malformed native detector result")
    from PIL import Image

    rows, arrays = {}, {"input": x.numpy(), "native": raw}
    for i, key in enumerate(("points_53BP1", "points_gH2AX")):
        ref = crop_points(labels[key], origin)
        settings = model.postprocessing_params[i]
        pred = np.asarray(
            sorted(detect(raw[i], settings["T"], settings["h"], settings["d"])), dtype=int
        ).reshape(-1, 3)
        dist = cdist(ref, pred)
        # Same ten-voxel assignment rule as the author's dice_points on the resized grid.
        a, b = linear_sum_assignment(np.where(dist <= 10, dist, 9999999))
        tp = int((dist[a, b] <= 10).sum())
        rows[key] = {
            "reference": len(ref),
            "predicted": len(pred),
            "tp": tp,
            "f1": 2 * tp / (len(ref) + len(pred)) if len(ref) + len(pred) else None,
            "postprocessing": {k: float(settings[k]) for k in ("T", "h", "d")},
        }
        arrays[key + "_reference_yxz"], arrays[key + "_predicted_yxz"] = ref, pred
        image = patch[i].max(2)
        gray = ((image - image.min()) / max(float(np.ptp(image)), 1e-12) * 255).astype("uint8")
        rgb = np.repeat(gray[..., None], 3, axis=2)
        for points, color in ((ref, (255, 128, 0)), (pred, (0, 220, 255))):
            rgb[points[:, 0], points[:, 1]] = color
        Image.fromarray(rgb).resize((288, 288), Image.Resampling.NEAREST).save(out / (key + ".png"))
    np.savez_compressed(out / "input_scores_points.npz", **arrays)
    write_json(
        out / "native.json",
        {
            "scope": "One 96x96x48 crop after the author's whole-field resize and normalization; local training field NHDF, 0.5 Gy at 30 minutes, 0001",
            "source_revision": REV,
            "weight_sha256": WEIGHT,
            "image_sha256": dict(zip(CHANNELS, DIGESTS)),
            "reference_sha256": LABELS_SHA,
            "torch": torch.__version__,
            "training_mode_stored": model.training,
            "parameters": sum(p.numel() for p in model.parameters()),
            "backend": "CPU, two threads",
            "preprocessing_seconds": prepare_time,
            "inference_seconds": seconds,
            "independent_validation": False,
            "origin_yxz": origin.tolist(),
            "measurements": rows,
            "native_range": [float(raw.min()), float(raw.max())],
            "artifacts": {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["acquire"]:
        parser.add_argument("stage", choices=["acquire"])
        parser.add_argument("out", type=Path)
        acquire_channels(parser.parse_args().out)
        return
    for key in ("root", "source_dir", "labels", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--quadrants", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(args.root, args.source_dir, args.labels, args.out, args.quadrants)
    except Exception as exc:
        write_json(
            args.out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()}
        )
        raise


if __name__ == "__main__":
    main()
