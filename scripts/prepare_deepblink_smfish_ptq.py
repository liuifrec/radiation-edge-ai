"""Prepare training-only deepBlink calibration and independent-index validation crops."""
import argparse
import hashlib
import json
import os
import runpy
import zipfile
from pathlib import Path

import numpy as np

from screen_deepblink_foci import AUTHOR_DATA
from screen_deepblink_vendor import sha


POLICY = Path(__file__).resolve().parents[1] / "docs/DEEPBLINK_FIXED_POOLING_PTQ_V1.json"


def indices(size, count):
    return [((2 * i + 1) * size) // (2 * count) for i in range(count)]


def selected_images(archive, split):
    """Read only the chosen source planes into memory in the declared ordering."""
    size, count = split["size"], split["count"]
    with zipfile.ZipFile(archive) as bundle, bundle.open("x_" + split["split"] + ".npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Unrecognized source array header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (size, 512, 512) or fortran or dtype != np.dtype("<f4"):
            raise ValueError(f"Unexpected source image layout {shape}, {dtype}")
        start, stride = f.tell(), 512 * 512 * dtype.itemsize
        for index in indices(size, count):
            f.seek(start + index * stride)
            yield index, np.frombuffer(f.read(stride), dtype=dtype).reshape(512, 512)


def prepare(archive, author, weights, placement, native, original, pooled, output):
    import onnxruntime as ort
    import tensorflow as tf
    from screen_deepblink_vendor import qualified_graph

    policy = json.loads(POLICY.read_bytes())
    _, _, _, historical = qualified_graph(native, original, pooled)
    graph = placement / "optimized.onnx"
    source = author / "deepblink/data.py"
    if (sha(archive) != policy["archive"]["sha256"] or sha(weights) != policy["weights_sha256"]
            or sha(graph) != policy["optimized_sha256"]
            or sha(placement / "vendor.json") != policy["placement_sha256"]
            or hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != AUTHOR_DATA):
        raise ValueError("The author dataset, weights, placement or normalization source differs")
    output.mkdir(parents=True, exist_ok=False)
    policy_sha = hashlib.sha256(POLICY.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    report = {"policy_sha256": policy_sha, "archive_sha256": sha(archive), "status": "started",
              "calibration": [], "engineering": [], "radiation": []}
    try:
        prepare_image = runpy.run_path(str(source))["normalize_image"]
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(2)
        network = tf.keras.models.load_model(weights, compile=False)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        sessions = {name: ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
                    for name, path in (("fixed", pooled / "deepblink.onnx"), ("optimized", graph))}
        # Object-coordinate arrays are part of the exact hash-checked author archive.
        # No object deserialization is used for images or for any unknown file.
        with np.load(archive, allow_pickle=True) as original_data:
            labels = original_data["y_valid"]
        source_hashes, tensor_hashes = set(), set()
        for role in ("calibration", "engineering"):
            split = policy[role]
            for index, image in selected_images(archive, split):
                source_hash = hashlib.sha256(image.tobytes()).hexdigest()
                tensor = prepare_image(image[128:384, 128:384])[None, ..., None]
                tensor_hash = hashlib.sha256(tensor.tobytes()).hexdigest()
                if source_hash in source_hashes or tensor_hash in tensor_hashes or not np.isfinite(tensor).all():
                    raise ValueError("Duplicate or nonfinite selected crop")
                source_hashes.add(source_hash)
                tensor_hashes.add(tensor_hash)
                key = f"{split['split']}_{index:03d}"
                np.save(output / (key + ".npy"), tensor, allow_pickle=False)
                entry = {"id": key, "source_sha256": source_hash, "input_sha256": sha(output / (key + ".npy"))}
                report[role].append(entry)
                if role == "engineering":
                    coordinates = np.asarray(labels[index], dtype=np.float64)
                    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
                        raise ValueError("Invalid author coordinate annotations")
                    selected = coordinates[((coordinates >= 128) & (coordinates < 384)).all(axis=1)] - 128
                    reference = network(tensor, training=False).numpy()
                    captures = {}
                    for name, session in sessions.items():
                        actual, = session.run(None, {session.get_inputs()[0].name: tensor})
                        if actual.shape != reference.shape or actual.shape != (1, 64, 64, 3):
                            raise ValueError("Unexpected neural boundary")
                        mask = reference[..., 0] > .5
                        diff = np.abs(actual - reference)
                        gate = policy["fp32"]
                        outside = int(np.count_nonzero(diff > gate["absolute_tolerance"] + gate["relative_tolerance"] * np.abs(reference)))
                        changed = int(np.count_nonzero(mask != (actual[..., 0] > .5)))
                        shift = float(4 * diff[...,1:][mask].max()) if mask.any() else 0.0
                        captures[name] = {"outside": outside, "changed_cells": changed, "max_axis_shift_px": shift,
                                          "max_abs": float(diff.max()), "passed": bool(np.isfinite(actual).all()
                                          and np.isfinite(reference).all() and not outside and not changed
                                          and shift <= gate["max_axis_shift_px"])}
                    np.savez(output / (key + "_reference.npz"), native=reference[0], annotations=selected)
                    entry.update(native_sha256=sha(output / (key + "_reference.npz")), annotations=len(selected),
                                 native_points=int(mask.sum()), parity=captures)
        for key, witness in historical.items():
            with np.load(native / key, allow_pickle=False) as data:
                historical_tensor = data["input"]
                tensor_hash = hashlib.sha256(historical_tensor.tobytes()).hexdigest()
                if tensor_hash in tensor_hashes or not np.isfinite(historical_tensor).all():
                    raise ValueError("Duplicate or nonfinite historical input")
                tensor_hashes.add(tensor_hash)
                np.save(output / (key[:-4] + ".npy"), historical_tensor, allow_pickle=False)
                np.savez(output / (key[:-4] + "_reference.npz"), native=data["native"], annotations=data["reference_yx"])
            report["radiation"].append({"id": key[:-4], "source_sha256": witness, "input_sha256": sha(output / (key[:-4]+".npy")),
                                        "native_sha256": sha(output / (key[:-4]+"_reference.npz"))})
        report["status"] = "passed" if all(p["passed"] for row in report["engineering"] for p in row["parity"].values()
                                            ) and sum(r["annotations"] for r in report["engineering"]) > 0 else "failed"
    except Exception as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        (output / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "author", "weights", "placement", "native", "original", "pooled", "output"):
        parser.add_argument(field, type=Path)
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    raise SystemExit(0 if prepare(**vars(parser.parse_args()))["status"] == "passed" else 2)
