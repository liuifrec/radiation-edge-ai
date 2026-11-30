"""Run the published mnDINO model on a fixed subset of BioImage Archive S-BIAD2809."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np

from .audit_utils import sha256_file, write_csv_rows

DATA_URL = (
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/809/S-BIAD2809/Files/annotated_mn_datasets.tar.gz"
)
WEIGHT_REV = "ae6385d9384bc4a607ee4c1e2e2af3a8581475cb"
WEIGHT_SHA = "cefd08c6a5dfcc636d8c2ff888ec0dd6ddcc9127295b05e9b2aa8c8be0cb6a7d"
ARCHIVE_SHA = "f3f37206540771db5e7896bc5882d388167958c35a8a7901baff87b0bfb69e41"
MEMBERSHIP_SHA = "b21a0919fceb300e8f9c00eee653ef599d64a06c6aacf41c06dcb6a4c82999e3"
WEIGHT_URL = f"https://huggingface.co/CaicedoLab/mnDINO/resolve/{WEIGHT_REV}/mnDINO_v1.pth"
SOURCE_REV = "a11074f6397e1d81041299fa58f5dc95fa322a2a"
BACKBONE_REV = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
ROOT = PurePosixPath("annotated_mn_datasets")
REGION_SIZE = 320
HEADS = ("micronuclei", "nuclei")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def acquire(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, remote, rev in [
        ("upstream", "https://github.com/CaicedoLab/micronuclei-detection.git", SOURCE_REV),
        ("dinov2", "https://github.com/facebookresearch/dinov2.git", BACKBONE_REV),
    ]:
        dest = root / name
        if not dest.exists():
            subprocess.run(["git", "clone", "--no-checkout", remote, str(dest)], check=True)
            subprocess.run(["git", "-C", str(dest), "checkout", "--detach", rev], check=True)
        verify_source(dest, rev)
    for name, url in [("annotated_mn_datasets.tar.gz", DATA_URL), ("mnDINO_v1.pth", WEIGHT_URL)]:
        dest = root / name
        if not dest.exists():
            partial = dest.with_suffix(dest.suffix + ".partial")
            with partial.open("xb") as output, urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, output, 1024 * 1024)
            partial.rename(dest)
    verify_weight(root / "mnDINO_v1.pth")
    if sha256_file(root / "annotated_mn_datasets.tar.gz") != ARCHIVE_SHA:
        raise ValueError("Unexpected S-BIAD2809 archive")


def verify_source(directory, revision):
    git = ["git", "-c", f"safe.directory={directory.resolve().as_posix()}", "-C", str(directory)]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(git + ["status", "--porcelain"], text=True)
    if head != revision or status.strip():
        raise ValueError(f"Expected clean {revision} at {directory}")


def verify_weight(path):
    if sha256_file(path) != WEIGHT_SHA:
        raise ValueError(f"Checkpoint SHA256 mismatch at {path}")


def select_fields(paths):
    candidates = sorted(
        str(path)
        for path in paths
        if path.parent == ROOT / "test/images"
        and path.suffix == ".tif"
        and not path.name.startswith(".")
    )
    fields = []
    for family, prefix in [
        ("IXM", r"^IXM"),
        ("dated", r"^20\d\d-"),
        ("20X", r"^20X"),
    ]:
        matches = [
            PurePosixPath(path)
            for path in candidates
            if re.match(prefix, PurePosixPath(path).name, re.IGNORECASE)
        ]
        if not matches:
            raise ValueError(f"No eligible author test field for {family}")
        fields.append((family, matches[0].name))
    return fields


def prepare(archive, output):
    archive_hash = sha256_file(archive)
    if archive_hash != ARCHIVE_SHA:
        raise ValueError("Unexpected S-BIAD2809 archive")
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:*") as files:
        members = {PurePosixPath(item.name): item for item in files if item.isfile()}
        fields = select_fields(members)
        metadata = {}
        metadata_path = ROOT / "metadata.csv"
        if metadata_path in members:
            with files.extractfile(members[metadata_path]) as member:
                lines = member.read().decode("utf-8-sig").splitlines()
                metadata = {row["filenames"]: row for row in csv.DictReader(lines)}
        rows = []
        for family, field in fields:
            row = {"family": family, "field": field, "metadata": metadata.get(field), "files": {}}
            for role, filename in [
                ("images", field),
                ("mn_masks", Path(field).stem + ".png"),
                ("nuclei_masks", field),
            ]:
                member = ROOT / "test" / role / filename
                dest = output / role / filename
                dest.parent.mkdir(exist_ok=True)
                with files.extractfile(members[member]) as source, dest.open("xb") as stream:
                    shutil.copyfileobj(source, stream)
                row["files"][role] = {
                    "member": str(member),
                    "sha256": sha256_file(dest),
                    "path": f"{role}/{filename}",
                }
            rows.append(row)
        splits = Counter(
            path.parts[1]
            for path in members
            if len(path.parts) == 4
            and path.parts[2] == "images"
            and path.suffix == ".tif"
            and not path.name.startswith(".")
        )
    write_json(
        output / "membership.json",
        {
            "study": "S-BIAD2809",
            "data_url": DATA_URL,
            "archive_sha256": archive_hash,
            "partition_counts": splits,
            "split": "author test",
            "fields": rows,
            "region": "central 320x320 region, integer floor origin, scale 1",
            "selection": "lexicographically first test TIFF per prespecified filename family",
            "checkpoint_sha256": WEIGHT_SHA,
            "step": 32,
            "threshold": 0.5,
            "stride": 1,
            "parity": {"atol": 1e-4, "rtol": 1e-4, "identical_logit_signs": True},
        },
    )


def load_native(root, device):
    import torch

    verify_source(root / "upstream", SOURCE_REV)
    verify_source(root / "dinov2", BACKBONE_REV)
    verify_weight(root / "mnDINO_v1.pth")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "upstream"))
    from mndino import detection, mnmodel

    original_hub_load = torch.hub.load

    def local_backbone(repo, name):
        if (repo, name) != ("facebookresearch/dinov2", "dinov2_vits14_reg"):
            raise ValueError("Unexpected architecture request")
        return original_hub_load(str(root / "dinov2"), name, source="local", pretrained=False)

    model = mnmodel.MicronucleiModel(device=device)
    # Construct the released network offline. The checkpoint owns ALL parameters,
    # including the complete DINOv2 backbone. Strict loading rejects missing keys.
    with patch.object(torch.hub, "load", local_backbone):
        model.model = detection.DetectionModel(device)
    params = torch.load(root / "mnDINO_v1.pth", map_location="cpu", weights_only=True)
    model.model.load_state_dict(params, strict=True)
    model.model.to(device).eval()
    return model


def central_region(image):
    if image.ndim != 2 or min(image.shape) < REGION_SIZE or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D DNA channel at least 320 pixels on each axis")
    low, high = float(image.min()), float(image.max())
    if low == high:
        raise ValueError("Constant field has undefined author normalization")
    y, x = ((size - REGION_SIZE) // 2 for size in image.shape)
    region = np.s_[y : y + REGION_SIZE, x : x + REGION_SIZE]
    return ((image[region].astype(np.float64) - low) / (high - low)).astype("float32"), region


def instance_labels(mask, *, reference_ids=False):
    from scipy.ndimage import label

    if reference_ids and np.unique(mask[mask > 0]).size > 1:
        _, dense = np.unique(np.concatenate(([0], mask.ravel())), return_inverse=True)
        return dense[1:].reshape(mask.shape)
    return label(mask > 0, structure=np.ones((3, 3)))[0]


def score(prediction, reference):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    if prediction.shape != reference.shape:
        raise ValueError("Mask geometry mismatch")
    p, r = int(prediction.max()), int(reference.max())
    counts = np.bincount(
        reference.ravel() * (p + 1) + prediction.ravel(), minlength=(p + 1) * (r + 1)
    ).reshape(r + 1, p + 1)
    overlap = counts[1:, 1:]
    union = counts.sum(1)[1:, None] + counts.sum(0)[None, 1:] - overlap
    links = csr_matrix(2 * overlap >= union) if p and r else None
    tp = (
        int((maximum_bipartite_matching(links, perm_type="column") >= 0).sum())
        if links is not None
        else 0
    )
    foreground = int((prediction > 0).sum() + (reference > 0).sum())
    return {
        "predicted": p,
        "reference": r,
        "count_error": p - r,
        "tp": tp,
        "fp": p - tp,
        "fn": r - tp,
        "f1_iou50": 2 * tp / (p + r) if p + r else None,
        "dice": 2 * int(overlap.sum()) / foreground if foreground else None,
    }


def read_panel(membership):
    panel = json.loads(membership.read_text(encoding="utf-8"))
    payload = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != MEMBERSHIP_SHA:
        raise ValueError("Unexpected membership or study protocol")
    return panel


def run_native(root, membership, output, device):
    import torch
    from PIL import Image
    from skimage.io import imread
    from skimage.segmentation import find_boundaries

    output.mkdir(parents=True, exist_ok=False)
    panel = read_panel(membership)
    start = time.perf_counter()
    model = load_native(root, device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    load_seconds = time.perf_counter() - start
    rows = []
    artifacts = {}
    for field in panel["fields"]:
        images = {}
        for role, spec in field["files"].items():
            path = membership.parent / spec["path"]
            if sha256_file(path) != spec["sha256"]:
                raise ValueError(f"Input hash mismatch for {path}")
            images[role] = imread(str(path))
        image, crop = central_region(images["images"])
        if any(arr.shape != images["images"].shape for arr in images.values()):
            raise ValueError("Misaligned public annotations")
        start = time.perf_counter()
        votes = model.predict(image, stride=1, step=32, batch_size=4)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if votes.shape != (2, REGION_SIZE, REGION_SIZE) or not np.isfinite(votes).all():
            raise ValueError("Invalid native vote maps")
        row = {
            "field": field["field"],
            "family": field["family"],
            "seconds": elapsed,
            "y": crop[0].start,
            "x": crop[1].start,
            "field_shape": list(images["images"].shape),
        }
        overlays = []
        for channel, (head, annotation) in enumerate(zip(HEADS, ("mn_masks", "nuclei_masks"))):
            reference = instance_labels(images[annotation][crop], reference_ids=head == "nuclei")
            predicted = instance_labels(votes[channel] > 0.5)
            measurements = score(predicted, reference)
            row.update({f"{head}_{key}": value for key, value in measurements.items()})
            preview = np.repeat((255 * np.sqrt(image)).astype(np.uint8)[..., None], 3, axis=2)
            ref, pred = find_boundaries(reference), find_boundaries(predicted)
            preview[ref], preview[pred], preview[ref & pred] = (
                [255, 128, 0],
                [0, 210, 255],
                [255, 255, 255],
            )
            overlays.append(preview)
        ref_n, pred_n = row["nuclei_reference"], row["nuclei_predicted"]
        row["reference_mn_per_100_nuclei"] = (
            100 * row["micronuclei_reference"] / ref_n if ref_n else None
        )
        row["predicted_mn_per_100_nuclei"] = (
            100 * row["micronuclei_predicted"] / pred_n if pred_n else None
        )
        row["false_mn_per_100_reference_nuclei"] = (
            100 * row["micronuclei_fp"] / ref_n if ref_n else None
        )
        stem = field["family"]
        outputs = (output / f"{stem}-native.npz", output / f"{stem}-overlay.png")
        np.savez_compressed(
            outputs[0],
            image=image,
            votes=votes,
            mn_reference=images["mn_masks"][crop],
            nuclei_reference=images["nuclei_masks"][crop],
        )
        Image.fromarray(np.concatenate(overlays, axis=1)).save(outputs[1])
        artifacts.update({path.name: sha256_file(path) for path in outputs})
        rows.append(row)
    write_csv_rows(output / "fields.csv", rows)
    artifacts["fields.csv"] = sha256_file(output / "fields.csv")
    write_json(
        output / "native.json",
        {
            "stage": "native research demonstration",
            "membership_sha256": sha256_file(membership),
            "weights_sha256": WEIGHT_SHA,
            "mndino_commit": SOURCE_REV,
            "dinov2_commit": BACKBONE_REV,
            "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "backend": device,
            "cuda_runtime": torch.version.cuda,
            "model_load_seconds": load_seconds,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if device == "cuda"
            else None,
            "versions": {
                pkg: version(pkg)
                for pkg in ("torch", "torchvision", "numpy", "scipy", "scikit-image", "wandb")
            },
            "instance_rule": "8-connected components, including boundary fragments; keep supplied nuclear instance IDs",
            "fields": rows,
            "artifacts": artifacts,
        },
    )


def export_graph(root, native_dir, output, device, fixed_position=False):
    import onnx
    import onnxruntime as ort
    import torch

    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "failed",
        "weights_sha256": WEIGHT_SHA,
        "opset": 14 if fixed_position else 13,
        "position_embedding": "exact fixed 448x448 encoder table"
        if fixed_position
        else "author graph",
        "input_shape": [1, 3, 256, 256],
        "atol": 1e-4,
        "rtol": 1e-4,
        "require_identical_logit_signs": True,
        "stage": "authenticate native receipt",
    }
    try:
        native_path = native_dir / "native.json"
        native = json.loads(native_path.read_text(encoding="utf-8"))
        receipt["native_receipt_sha256"] = sha256_file(native_path)
        if native["weights_sha256"] != WEIGHT_SHA:
            raise ValueError("Native receipt identifies a different checkpoint")
        model = load_native(root, device).model
        samples = []
        for field in native["fields"]:
            data = native_dir / (field["family"] + "-native.npz")
            if sha256_file(data) != native["artifacts"][data.name]:
                raise ValueError(f"Native archive mismatch {data}")
            with np.load(data, allow_pickle=False) as archive:
                image = archive["image"][:256, :256]
                samples.append(
                    torch.from_numpy(np.tile(image[None, None], (1, 3, 1, 1))).to(device)
                )
        dest = output / "mndino.onnx"
        receipt["stage"] = "fixed-shape legacy ONNX export"
        with torch.no_grad():
            position_context = nullcontext()
            if fixed_position:
                # The released encoder resizes the learned table to a 32x32 token grid.
                # Its only inputs from the image are the fixed geometry and dtype.
                backbone = model.feature_extractor
                tokens = samples[0].new_zeros(1, 1025, 384)
                table = backbone.interpolate_pos_encoding(tokens, 448, 448).detach()
                receipt["position_table_sha256"] = hashlib.sha256(
                    table.cpu().numpy().tobytes()
                ).hexdigest()
                position_context = patch.object(
                    backbone, "interpolate_pos_encoding", lambda x, w, h: table
                )
            with position_context:
                torch.onnx.export(
                    model,
                    samples[0],
                    str(dest),
                    opset_version=receipt["opset"],
                    dynamo=False,
                    input_names=["dna_rgb"],
                    output_names=["logits"],
                )
        receipt["stage"] = "ONNX checker"
        graph = onnx.load(str(dest))
        onnx.checker.check_model(graph)
        receipt["onnx_sha256"] = sha256_file(dest)
        receipt["op_counts"] = dict(Counter(node.op_type for node in graph.graph.node))
        receipt["stage"] = "ORT CPU parity"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(dest), options, providers=["CPUExecutionProvider"])
        witnesses = []
        for sample, field in zip(samples, native["fields"]):
            with torch.no_grad():
                expected = model(sample).cpu().numpy()
            (actual,) = session.run(["logits"], {"dna_rgb": sample.cpu().numpy()})
            if expected.shape != (1, 2, 128, 128) or expected.shape != actual.shape:
                raise ValueError("Output geometry mismatch")
            finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
            passed = finite and bool(np.allclose(actual, expected, atol=1e-4, rtol=1e-4))
            changes = int(np.count_nonzero((expected > 0) != (actual > 0)))
            witnesses.append(
                {
                    "field": field["field"],
                    "allclose": passed,
                    "sign_changes": changes,
                    "max_abs": float(np.max(np.abs(expected - actual))) if finite else None,
                }
            )
        receipt["witnesses"] = witnesses
        receipt["status"] = (
            "passed"
            if all(w["allclose"] and not w["sign_changes"] for w in witnesses)
            else "failed"
        )
    except Exception as exc:  # noqa: BLE001 - capture exporter/checker and backend-specific failures
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        (output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    write_json(output / "export.json", receipt)
    return receipt["status"] == "passed"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="stage", required=True)
    acquire_cli = subs.add_parser("acquire")
    acquire_cli.add_argument("root", type=Path)
    prep = subs.add_parser("prepare")
    prep.add_argument("archive", type=Path)
    prep.add_argument("output", type=Path)
    run = subs.add_parser("native")
    run.add_argument("root", type=Path)
    run.add_argument("membership", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    export = subs.add_parser("export")
    export.add_argument("root", type=Path)
    export.add_argument("native_dir", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    export.add_argument(
        "--fixed-position",
        action="store_true",
        help="Compute the invariant author position table once at release geometry; equivalent opset-14 attention export",
    )
    args = cli.parse_args(argv)
    if args.stage == "acquire":
        acquire(args.root)
    elif args.stage == "prepare":
        prepare(args.archive, args.output)
    elif args.stage == "native":
        os.environ.setdefault("WANDB_MODE", "disabled")
        run_native(args.root.resolve(), args.membership, args.output, args.device)
    elif not export_graph(
        args.root.resolve(), args.native_dir, args.output, args.device, args.fixed_position
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
