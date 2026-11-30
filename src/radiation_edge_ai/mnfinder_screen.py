"""Public MNFinder Attention screen and paired nuclear/micronucleus measurements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .audit_utils import sha256_file, write_csv_rows
from .mndino_demo import central_region, score, verify_source, write_json

REV = "3b38ec991895b152e98af2b320ac5219edda1399"
ATTENTION_URL = "https://fh-pi-hatch-e-eco-public.s3.us-west-2.amazonaws.com/mn-segmentation/models/Attention.tar.gz"
ARCHIVE = "b1cba82e492803359665dae7f988ad341a71b5abf09383ea2e95a3cf8d39ea8e"
WEIGHTS = "fa5dab66009d7e53b2f17b0bdac13b7d372c59f905af5b936422da756fcb1d18"
STAR_URL = "https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_fluo.zip"
STAR_SHA = "4ad678d0758eed6e55625f1b5ae30771e59adb79f1239e09b9772eac8846c3dd"
STAR_FILES = {
    "config.json": "836da16282c3e0db1ba2e58f377e977419887ace8c737ebde16a094d58d50f74",
    "thresholds.json": "5cd6aac6e923f8659b63a9e297485920d45a59dad35371ddb8b6ae4be398d805",
    "weights_best.h5": "42202bd269c8106782316f1a2c75afb3f5ffa65e525c2e155ee0ced3a95da349",
}
PANEL_MEMBERSHIP = "84ab1f52b3c5ee81e4fa1ec529b42c02334606831818f37b99aac3d98e52ee64"
HEADS = ("mn", "nuclei")


def require_sha(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"File identity mismatch: {path}")


def acquire(root):
    root.mkdir(parents=True, exist_ok=True)
    source = root / "release"
    if not source.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--sparse",
                "--depth",
                "1",
                "--branch",
                "v1.2.3",
                "https://github.com/hatch-lab/mnfinder.git",
                str(source),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "sparse-checkout", "set", "src/mnfinder/test-data"],
            check=True,
        )
    verify_source(source, REV)
    for name, url, digest in [
        ("Attention.tar.gz", ATTENTION_URL, ARCHIVE),
        ("stardist-fluo.zip", STAR_URL, STAR_SHA),
    ]:
        dest = root / name
        if not dest.exists():
            partial = dest.with_suffix(dest.suffix + ".partial")
            with urlopen(url, timeout=60) as response, partial.open("xb") as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
            require_sha(partial, digest)
            partial.rename(dest)
        require_sha(dest, digest)
    weight = root / "Attention/final.weights.h5"
    if not weight.exists():
        weight.parent.mkdir(exist_ok=True)
        with (
            tarfile.open(root / "Attention.tar.gz") as tar,
            tar.extractfile("Attention/final.weights.h5") as src,
            weight.open("xb") as out,
        ):
            shutil.copyfileobj(src, out)
    require_sha(weight, WEIGHTS)
    star_root = root / "stardist-fluo"
    star_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / "stardist-fluo.zip") as archive:
        for name, expected in STAR_FILES.items():
            dest = star_root / name
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected StarDist archive member: {name}")
            if not dest.exists():
                with dest.open("xb") as out:
                    out.write(data)
            require_sha(dest, expected)


def release_imports(root):
    from platformdirs import PlatformDirs

    source = root / "release"
    verify_source(source, REV)
    # Tagged MNFinder creates its own model directory but assumes the author's parent exists.
    Path(PlatformDirs("MNFinder", "Hatch-Lab", "1.2.1").user_data_dir).mkdir(
        parents=True, exist_ok=True
    )
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source.resolve() / "src"))


def dense_ids(labels):
    """Give every nonzero original object ID one contiguous integer ID in the crop."""
    if labels.ndim != 2 or labels.dtype.kind not in "iub" or (labels < 0).any():
        raise ValueError("Expected a nonnegative 2D integer label image")
    _, inverse = np.unique(np.r_[0, labels.ravel()], return_inverse=True)
    return inverse[1:].reshape(labels.shape).astype(np.int32)


def prepare(root, out):
    from PIL import Image
    from tifffile import imread

    release_imports(root)
    from mnfinder.mnfinder import TrainingDataGenerator

    base = root / "release/src/mnfinder/test-data"
    files = sorted(base.glob("*/images/*.tif"))
    if len(files) != 16:
        raise ValueError("Expected all 16 original test fields")
    out.mkdir(parents=True, exist_ok=False)
    with (base / "image-info.csv").open(encoding="utf-8-sig") as stream:
        metadata = {(r["dataset"], r["image"]): r for r in csv.DictReader(stream)}
    rows = []
    for index, path in enumerate(files):
        group = path.parent.parent
        nucleus, mn = (
            group / folder / (path.stem + ".png") for folder in ("nucleus_masks", "mn_masks")
        )
        raw = imread(str(path))
        image_norm, region = central_region(raw)
        with Image.open(nucleus) as n, Image.open(mn) as m:
            reference = TrainingDataGenerator.get_full_mask(np.asarray(n), np.asarray(m))
        if reference.shape != (*raw.shape, 3):
            raise ValueError("Mask/image geometry mismatch")
        region_ref = reference[region]
        filename = f"field-{index:02d}.npz"
        np.savez_compressed(
            out / filename,
            image=raw[region],
            normalized=image_norm,
            mn=dense_ids(region_ref[..., 2]),
            nuclei=dense_ids(np.where(region_ref[..., 0] == 1, region_ref[..., 1], 0)),
        )
        rows.append(
            {
                "field": str(path.relative_to(base).as_posix()),
                "dataset": group.name,
                "meta": metadata.get((group.name, path.name)),
                "image_sha256": sha256_file(path),
                "mn_mask_sha256": sha256_file(mn),
                "nucleus_mask_sha256": sha256_file(nucleus),
                "source_shape": list(raw.shape),
                "yx": [sl.start for sl in region],
                "file": filename,
                "sha256": sha256_file(out / filename),
            }
        )
    write_json(
        out / "panel.json",
        {
            "revision": REV,
            "split": "original test-data",
            "selection": "every test field, center 320x320",
            "fields": rows,
        },
    )


def load_classifier(root):
    import tensorflow as tf

    release_imports(root)
    from mnfinder.kerasmodels import AttentionUNet
    from mnfinder.mnfinder import MNClassifier

    weights = root / "Attention/final.weights.h5"
    require_sha(weights, WEIGHTS)
    network = AttentionUNet().build(128, 2, 3)
    network.load_weights(str(weights), skip_mismatch=False)
    if network.input_shape != (None, 128, 128, 2) or network.output_shape != (None, 128, 128, 3):
        raise ValueError("Released classifier tensor contract changed")
    classifier = MNClassifier(trained_model=network, segmenter_name=None)
    classifier.batch_size = 4
    return classifier, network, tf


def save_overlay(path, image, results):
    from PIL import Image
    from skimage.segmentation import find_boundaries

    panels = []
    for pred, ref in results:
        gray = (
            (image.astype(float) - image.min()) / max(1, int(image.max()) - int(image.min()))
        ) ** 0.5
        rgb = np.repeat((255 * gray).astype("uint8")[..., None], 3, axis=-1)
        a, b = find_boundaries(ref), find_boundaries(pred)
        rgb[a], rgb[b], rgb[a & b] = (255, 128, 0), (0, 210, 255), (255, 255, 255)
        panels.append(rgb)
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


def screen(root, panel_path, out, model, mndino_root=None):
    from scipy.ndimage import label

    out.mkdir(parents=True, exist_ok=False)
    panel = read_panel(panel_path)
    start = time.perf_counter()
    identity = {}
    if model == "mnfinder":
        classifier, network, tf = load_classifier(root)
        identity = {
            "sha256": WEIGHTS,
            "parameters": network.count_params(),
            "backend": "TensorFlow CPU",
            "tensorflow": tf.__version__,
            "keras": version("keras"),
        }
    elif model == "mndino":
        import torch

        from .mndino_demo import WEIGHT_SHA, load_native

        detector = load_native(mndino_root.resolve(), "cuda")
        torch.cuda.synchronize()
        identity = {
            "sha256": WEIGHT_SHA,
            "backend": torch.cuda.get_device_name(),
            "torch": torch.__version__,
        }
    else:
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D

        require_sha(root / "stardist-fluo.zip", STAR_SHA)
        for name, digest in STAR_FILES.items():
            require_sha(root / "stardist-fluo" / name, digest)
        detector = StarDist2D(None, name="stardist-fluo", basedir=root)
        identity = {
            "archive_sha256": STAR_SHA,
            "parameters": detector.keras_model.count_params(),
            "backend": "TensorFlow CPU",
            "stardist": version("stardist"),
        }
    load_seconds = time.perf_counter() - start
    rows, artifacts, witnesses = [], {}, []
    for i, spec in enumerate(panel["fields"]):
        path = panel_path.parent / spec["file"]
        require_sha(path, spec["sha256"])
        with np.load(path, allow_pickle=False) as archive:
            raw = archive["image"]
            refs = {head: archive[head] for head in HEADS}
            normalized = archive["normalized"]
        begin = time.perf_counter()
        if model == "mnfinder":
            image = classifier.normalize_dimensions(raw)
            nuc, mn, blended = classifier._run_pixel_classifier(
                image, skip_opening=False, expand_masks=True, use_argmax=True, area_thresh=250
            )
            predictions = {"mn": label(mn)[0], "nuclei": label(nuc)[0]}
        elif model == "mndino":
            blended = detector.predict(normalized, stride=1, step=32, batch_size=4)
            predictions = {
                head: label(blended[j] > 0.5, structure=np.ones((3, 3)))[0]
                for j, head in enumerate(HEADS)
            }
            torch.cuda.synchronize()
        else:
            instances, _ = detector.predict_instances(normalize(raw, 1, 99.8))
            predictions = {"nuclei": dense_ids(instances)}
        elapsed = time.perf_counter() - begin
        row = {"field": spec["field"], "dataset": spec["dataset"], "seconds": elapsed}
        results = []
        for head, pred in predictions.items():
            row.update({f"{head}_{k}": v for k, v in score(pred, refs[head]).items()})
            results.append((pred, refs[head]))
        if "mn" in predictions:
            for who in ("reference", "predicted"):
                denominator = row[f"nuclei_{who}"]
                row[f"{who}_mn_per_100"] = (
                    100 * row[f"mn_{who}"] / denominator if denominator else None
                )
        overlay = out / f"field-{i:02d}.png"
        save_overlay(overlay, raw, results)
        arrays = dict(predictions)
        if model != "stardist":
            arrays["votes_or_blended_scores"] = blended
        if model == "mnfinder":
            witness = classifier._get_image_crops(image)[0]["image"][None].astype(np.float32)
            scores = network(witness, training=False).numpy()
            if scores.shape != (1, 128, 128, 3) or not np.isfinite(scores).all():
                raise ValueError("Invalid native witness")
            arrays.update(nchw=witness.transpose(0, 3, 1, 2), native=scores.transpose(0, 3, 1, 2))
            witnesses.append(f"field-{i:02d}.npz")
        saved = out / f"field-{i:02d}.npz"
        np.savez_compressed(saved, **arrays)
        for artifact in (saved, overlay):
            artifacts[artifact.name] = sha256_file(artifact)
        rows.append(row)
        print(f"{i + 1}/{len(panel['fields'])} {spec['field']} {elapsed:.3f}s", flush=True)
    write_csv_rows(out / "fields.csv", rows)
    artifacts["fields.csv"] = sha256_file(out / "fields.csv")
    write_json(
        out / "native.json",
        {
            "model": model,
            "identity": identity,
            "load_seconds": load_seconds,
            "panel_sha256": sha256_file(panel_path),
            "fields": rows,
            "artifacts": artifacts,
            "parity_witnesses": witnesses,
        },
    )


def read_panel(panel_path):
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    if (
        panel["revision"] != REV
        or len(panel["fields"]) != 16
        or [r["file"] for r in panel["fields"]] != [f"field-{i:02}.npz" for i in range(16)]
        or len({r["field"] for r in panel["fields"]}) != 16
    ):
        raise ValueError("Unexpected public test panel")
    # Original membership is independent of the compression library used for derived arrays.
    membership = [
        [
            r[k]
            for k in (
                "field",
                "image_sha256",
                "mn_mask_sha256",
                "nucleus_mask_sha256",
                "source_shape",
                "yx",
            )
        ]
        for r in panel["fields"]
    ]
    digest = hashlib.sha256(json.dumps(membership, separators=(",", ":")).encode()).hexdigest()
    if digest != PANEL_MEMBERSHIP:
        raise ValueError("Public test membership changed")
    return panel


def compare_witness(expected, actual):
    if expected.shape != (1, 3, 128, 128) or actual.shape != expected.shape:
        raise ValueError("Wrong neural output shape")
    if expected.dtype != np.float32 or actual.dtype != np.float32:
        raise ValueError("Expected float32 probabilities")
    finite = bool(np.isfinite(expected).all() and np.isfinite(actual).all())
    return {
        "finite": finite,
        "allclose": bool(finite and np.allclose(actual, expected, atol=1e-5, rtol=1e-4)),
        "argmax_changes": int((actual.argmax(1) != expected.argmax(1)).sum()),
        "max_abs": float(np.abs(actual - expected).max()) if finite else None,
    }


def export(root, native, out):
    import onnx
    import onnxruntime as ort
    import tf2onnx

    out.mkdir(parents=True, exist_ok=False)
    record = json.loads((native / "native.json").read_text(encoding="utf-8"))
    if (
        record["model"] != "mnfinder"
        or record["identity"]["sha256"] != WEIGHTS
        or record["parity_witnesses"] != [f"field-{i:02}.npz" for i in range(16)]
    ):
        raise ValueError("Expected complete MNFinder native receipt")
    _, network, tf = load_classifier(root)
    spec = [tf.TensorSpec([1, 2, 128, 128], tf.float32, name="dna_sobel")]

    @tf.function(input_signature=spec)
    def serve(tensor):
        return tf.transpose(
            network(tf.transpose(tensor, [0, 2, 3, 1]), training=False),
            [0, 3, 1, 2],
            name="probabilities",
        )

    graph = out / "mnfinder.onnx"
    tf2onnx.convert.from_function(serve, input_signature=spec, opset=11, output_path=str(graph))
    onnx.checker.check_model(str(graph))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    measures = []
    for filename in record["parity_witnesses"]:
        source = native / filename
        require_sha(source, record["artifacts"][filename])
        with np.load(source, allow_pickle=False) as data:
            expected, x = data["native"], data["nchw"]
        (actual,) = session.run(None, {session.get_inputs()[0].name: x})
        measures.append({"file": filename, **compare_witness(expected, actual)})
    passed = all(row["allclose"] and not row["argmax_changes"] for row in measures)
    write_json(
        out / "parity.json",
        {
            "passed": passed,
            "onnx_sha256": sha256_file(graph),
            "onnx_bytes": graph.stat().st_size,
            "native_sha256": sha256_file(native / "native.json"),
            "weight_sha256": WEIGHTS,
            "witnesses": measures,
        },
    )
    if not passed:
        raise ValueError("Prospective numerical gates failed")


def summarize(panel_path, runs, out):
    import statistics

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panel = read_panel(panel_path)
    out.mkdir(parents=True, exist_ok=False)
    aggregate, figure_points = [], {}
    for run in runs:
        record = json.loads((run / "native.json").read_text(encoding="utf-8"))
        if record["panel_sha256"] != sha256_file(panel_path) or len(record["fields"]) != 16:
            raise ValueError("Native receipt does not match the panel")
        for head in HEADS:
            if head + "_tp" not in record["fields"][0]:
                continue
            totals = dict.fromkeys(("predicted", "reference", "tp", "intersection", "pixels"), 0)
            count_errors, counts = [], []
            for spec, row in zip(panel["fields"], record["fields"]):
                filename = spec["file"]
                require_sha(run / filename, record["artifacts"][filename])
                require_sha(panel_path.parent / filename, spec["sha256"])
                with (
                    np.load(run / filename, allow_pickle=False) as p,
                    np.load(panel_path.parent / filename, allow_pickle=False) as r,
                ):
                    pred, ref = p[head], r[head]
                verified = score(pred, ref)
                if row["field"] != spec["field"] or any(
                    verified[k] != row[f"{head}_{k}"] for k in verified
                ):
                    raise ValueError("Field measurement changed")
                for key in ("predicted", "reference", "tp"):
                    totals[key] += verified[key]
                totals["intersection"] += int(((ref > 0) & (pred > 0)).sum())
                totals["pixels"] += int((ref > 0).sum() + (pred > 0).sum())
                count_errors.append(abs(verified["count_error"]))
                counts.append((verified["reference"], verified["predicted"]))
            times = [r["seconds"] for r in record["fields"]]
            aggregate.append(
                {
                    "model": record["model"],
                    "head": head,
                    "fields": len(times),
                    "reference": totals["reference"],
                    "predicted": totals["predicted"],
                    "tp": totals["tp"],
                    "micro_f1": 2 * totals["tp"] / (totals["predicted"] + totals["reference"]),
                    "pixel_dice": 2 * totals["intersection"] / totals["pixels"],
                    "count_mae": statistics.mean(count_errors),
                    "load_seconds": record["load_seconds"],
                    "first_seconds": times[0],
                    "subsequent_median_seconds": statistics.median(times[1:]),
                    "native_receipt_sha256": sha256_file(run / "native.json"),
                }
            )
            figure_points[(record["model"], head)] = counts
    write_csv_rows(out / "benchmarks.csv", aggregate)
    markers = {
        "mnfinder": ("MNFinder", "o", "#0072B2"),
        "mndino": ("mnDINO", "s", "#D55E00"),
        "stardist": ("StarDist", "^", "#00866A"),
    }
    figure = Figure(figsize=(7.5, 3.65), layout="constrained")
    FigureCanvasAgg(figure)
    for head, axis in zip(HEADS, figure.subplots(1, 2)):
        series = {
            model: points for (model, endpoint), points in figure_points.items() if endpoint == head
        }
        upper = 10 * np.ceil(
            max(10, max(max(v) for points in series.values() for v in points)) / 10
        )
        axis.plot([0, upper], [0, upper], color="0.62", linewidth=1, linestyle="--", zorder=0)
        for model, pairs in series.items():
            label, mark, color = markers[model]
            ref, pred = np.asarray(pairs).T
            axis.scatter(
                ref,
                pred,
                s=28,
                marker=mark,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                label=label,
            )
        axis.set(
            title="Micronuclei" if head == "mn" else "Primary nuclei",
            xlabel="Annotated objects per field",
            ylabel="Predicted objects per field",
            xlim=(-1, upper + 1),
            ylim=(-1, upper + 1),
            aspect="equal",
        )
        axis.spines[["right", "top"]].set_visible(False)
        axis.legend(loc="upper left", frameon=False, fontsize=8)
    figure.savefig(out / "counts.png", dpi=300)
    figure.savefig(out / "counts.pdf", metadata={"CreationDate": None, "ModDate": None})
    write_json(
        out / "summary.json",
        {
            "panel_sha256": sha256_file(panel_path),
            "benchmarks": aggregate,
            "artifacts": {p.name: sha256_file(p) for p in sorted(out.iterdir())},
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("acquire", "prepare", "native", "export"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "native":
            p.add_argument("panel", type=Path)
            p.add_argument("--model", choices=["mnfinder", "mndino", "stardist"], required=True)
            p.add_argument("--mndino-root", type=Path)
        if name == "export":
            p.add_argument("native", type=Path)
        if name != "acquire":
            p.add_argument("output", type=Path)
    summary = sub.add_parser("summarize")
    summary.add_argument("panel", type=Path)
    summary.add_argument("output", type=Path)
    summary.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    if args.stage == "acquire":
        acquire(args.root)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        if args.stage == "summarize":
            summarize(args.panel, args.runs, args.output)
        elif args.stage == "prepare":
            prepare(args.root, args.output)
        elif args.stage == "native":
            screen(args.root, args.panel, args.output, args.model, args.mndino_root)
        else:
            export(args.root, args.native, args.output)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(
            args.output / "failure.json",
            {"stage": args.stage, "error": repr(exc), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
