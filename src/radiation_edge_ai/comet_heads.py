"""Audit a fixed COMPASS raw-head ONNX graph and its identical upstream host decoder."""

from __future__ import annotations

import argparse
import gc
import io
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from radiation_edge_ai.comet_demo import (
    SETTINGS,
    digest,
    file_hash,
    panel,
    verify_source,
    write_json,
)
from radiation_edge_ai.comet_onnx import compare_outputs

POLICY_SHA = "f07a832352aece404f368735983332281d44d6415cff4b5ff1643a4184dbfd3e"


def frozen_inputs(assets, policy_path, manifest_path, original):
    if digest(policy_path.read_bytes().replace(b"\r\n", b"\n")) != POLICY_SHA:
        raise ValueError("Raw-head protocol identity mismatch")
    policy = json.loads(policy_path.read_text("utf-8"))
    manifest, _ = panel(assets / "deep_comet_annotation.zip", "engineering-v2")
    if json.loads(manifest_path.read_text("utf-8")) != manifest:
        raise ValueError("Engineering membership mismatch")
    if (
        file_hash(original) != policy["original_failed_onnx_sha256"]
        or file_hash(assets / "onnx_scalar_audit_v1" / "onnx_receipt.json")
        != policy["original_scalar_audit_sha256"]
    ):
        raise ValueError("Original graph or scalar-audit identity mismatch")
    return policy, manifest


def semantics(native_labels, native_packed, result_labels, result_packed):
    identical_order = np.array_equal(native_labels, result_labels)
    equal_geometry = native_packed.shape == result_packed.shape
    changed = None
    if identical_order and equal_geometry:
        xor = np.bitwise_xor(native_packed, result_packed)
        changed = int(np.unpackbits(xor).sum())
    return {
        "native_instances": len(native_labels),
        "candidate_instances": len(result_labels),
        "class_order_identical": identical_order,
        "mask_pixels_changed": changed,
        "passed": identical_order and equal_geometry and changed == 0,
    }


def compare(ref, candidate, names, policy):
    tol = policy["numerical_gate"]
    return compare_outputs(
        ref, candidate, {"outputs": names, "rtol": tol["relative"], "atol": tol["absolute"]}
    )


def no_exceptions(report):
    return all(output["outside"] == 0 for output in report)


def array_sha(array):
    return digest(np.ascontiguousarray(array).view(np.uint8))


def numerical_runtime():
    """Bind actual decoder and mask-processing files to the pinned wheel's RECORD."""
    from base64 import urlsafe_b64encode
    from importlib.metadata import distribution, version

    required = {
        "ultralytics": "8.3.226",
        "torch": "2.5.1+cu121",
        "torchvision": "0.20.1+cu121",
        "onnx": "1.17.0",
        "onnxruntime": "1.20.1",
    }
    versions = {name: version(name) for name in required}
    if versions != required:
        raise ValueError(f"The frozen numerical runtime differs: {versions}")
    dist = distribution("ultralytics")
    entries = {str(f): f for f in dist.files}
    hashes = {}
    for name in (
        "ultralytics/nn/modules/head.py",
        "ultralytics/nn/modules/block.py",
        "ultralytics/models/yolo/segment/predict.py",
        "ultralytics/utils/nms.py",
        "ultralytics/utils/ops.py",
        "ultralytics/utils/tal.py",
    ):
        entry = entries[name]
        sha = file_hash(dist.locate_file(entry))
        encoded = urlsafe_b64encode(bytes.fromhex(sha)).decode().rstrip("=")
        if not entry.hash or entry.hash.mode != "sha256" or entry.hash.value != encoded:
            raise ValueError(f"Installed source differs from the pinned distribution: {name}")
        hashes[name] = sha
    return {"versions": versions, "verified_release_source_sha256": hashes}


def host_masks(predictor, inputs, host_image, dense, prototype):
    import torch

    res = predictor.postprocess(
        (dense.clone(), torch.from_numpy(prototype)),
        torch.from_numpy(inputs),
        [host_image],
    )[0]
    labels = res.boxes.cls.numpy().astype("int64") + 1
    masks = (
        res.masks.data.numpy().astype(bool)
        if res.masks is not None
        else np.empty((0, *host_image.shape[:2]), bool)
    )
    if masks.shape[1:] != host_image.shape[:2]:
        raise ValueError("Host mask geometry mismatch")
    return labels, np.packbits(masks, axis=-1)


def audit(assets, policy_path, manifest_path, output):
    import onnx
    import onnxruntime as ort
    import torch
    from torchvision.transforms.functional import to_tensor

    runtime = numerical_runtime()
    source = (assets / "COMPASS").resolve()
    original = assets / "onnx_v1" / "compass_yolo11x_seg.onnx"
    policy, manifest = frozen_inputs(assets, policy_path, manifest_path, original)
    weights = assets / "best_yolo11x_seg.pt"
    verify_source(source, weights)
    sys.path.insert(0, str(source))
    from compass.datasets import resize_image
    from compass.models import image_size_for_model, load_model, predict_batch

    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=False)
    runner = load_model("yolo", str(weights), "cpu")
    graph = output / "compass_raw_heads.onnx"
    names = policy["raw_outputs"]
    inputs_by_name = {}
    module_sizes = {}
    records = []
    raw_paths = {}

    def capture(module, args, result):
        dense, (levels, coefficients, prototypes) = result
        # NMS can modify box coordinates in place after this forward hook.
        captured.update(image=args[0].detach().clone(), decoded=dense.detach().clone())
        captured.update(zip(names, [*levels, coefficients, prototypes]))

    def measure_module(name):
        def record(module, args, result):
            if isinstance(result, torch.Tensor):
                module_sizes[name] = {"shape": list(result.shape), "elements": result.numel()}

        return record

    captured = {}
    with zipfile.ZipFile(assets / "deep_comet_annotation.zip") as z, torch.inference_mode():
        for index, field in enumerate(manifest["members"]):
            member = field["image"]
            stem = Path(member).stem
            with Image.open(io.BytesIO(z.read(member))) as image:
                img = resize_image(to_tensor(image.convert("RGB")), image_size_for_model("yolo"))
            hook = runner.model.register_forward_hook(capture)
            memory_hooks = (
                [
                    m.register_forward_hook(measure_module(name))
                    for name, m in runner.model.named_modules()
                    if name
                ]
                if index == 0
                else []
            )
            try:
                prediction = predict_batch("yolo", runner, [img], device="cpu", **SETTINGS)[0]
            finally:
                hook.remove()
                for h in memory_hooks:
                    h.remove()
            if list(captured["image"].shape) != policy["shape"]:
                raise ValueError("Unexpected native model input shape")
            raw_paths[stem] = output / (stem + ".native.npz")
            original_shape = tuple(img.shape[1:])
            masks = prediction["masks"].numpy().reshape(-1, *original_shape) >= 0.5
            np.savez(
                raw_paths[stem],
                **{k: v.numpy() for k, v in captured.items()},
                labels=prediction["labels"].numpy(),
                masks_packed=np.packbits(masks, axis=-1),
                original_shape=np.array(original_shape),
            )
            inputs_by_name[stem] = array_sha(captured["image"].numpy())
            records.append(
                {
                    "field": stem,
                    "member": member,
                    "stratum": field["stratum"],
                    "image_sha256": field["image_sha256"],
                    "native_sha256": file_hash(raw_paths[stem]),
                }
            )
            captured.clear()
            del prediction, img, masks
            print("Captured native heads", stem, flush=True)

    class RawOutputs(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, x):
            _, (levels, coefficients, prototypes) = self.network(x)
            return levels[0], levels[1], levels[2], coefficients, prototypes

    with np.load(raw_paths[records[0]["field"]], allow_pickle=False) as saved:
        first = torch.from_numpy(saved["image"])
    with torch.inference_mode():
        torch.onnx.export(
            RawOutputs(runner.model).eval(),
            first,
            str(graph),
            opset_version=11,
            input_names=["image"],
            output_names=names,
            dynamic_axes=None,
        )
    onnx.checker.check_model(str(graph))
    model = onnx.load(str(graph))
    if [v.name for v in model.graph.output] != names:
        raise RuntimeError("Raw-head identity or order changed")
    float_initializers = sum(
        int(np.prod(t.dims))
        for t in model.graph.initializer
        if t.data_type == onnx.TensorProto.FLOAT
    )
    ops = dict(sorted(Counter(n.op_type for n in model.graph.node).items()))
    del model
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    def session(path):
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    old_session = session(original)
    for row in records:
        with np.load(raw_paths[row["field"]], allow_pickle=False) as saved:
            original_ort = old_session.run(["detections", "prototypes"], {"image": saved["image"]})
            row["original_graph"] = compare(
                [saved["decoded"], saved[names[-1]]],
                original_ort,
                policy["decoded_outputs"],
                policy,
            )
    del old_session
    gc.collect()
    raw_session = session(graph)
    head = runner.model.model[-1]

    def decode(tensors):
        scales = [torch.from_numpy(x) for x in tensors[:3]]
        return torch.cat((head._inference(scales), torch.from_numpy(tensors[3])), dim=1)

    with zipfile.ZipFile(assets / "deep_comet_annotation.zip") as z, torch.inference_mode():
        for row in records:
            stem = row["field"]
            with np.load(raw_paths[stem], allow_pickle=False) as saved:
                inputs, ref_dense = saved["image"], saved["decoded"]
                original_raw = [saved[name] for name in names]
                started = time.perf_counter()
                ort_raw = raw_session.run(names, {"image": inputs})
                row["raw_ort_runtime_s"] = time.perf_counter() - started
                row["raw_outputs"] = compare(original_raw, ort_raw, names, policy)
                reference_decode = decode(original_raw)
                row["native_host_bitwise"] = array_sha(ref_dense) == array_sha(
                    reference_decode.numpy()
                )
                started = time.perf_counter()
                candidate_decode = decode(ort_raw)
                row["host_decode_s"] = time.perf_counter() - started
                row["common_host_decode"] = compare(
                    [ref_dense, original_raw[-1]],
                    [candidate_decode.numpy(), ort_raw[-1]],
                    policy["decoded_outputs"],
                    policy,
                )
                with Image.open(io.BytesIO(z.read(row["member"]))) as img:
                    host_img = resize_image(
                        to_tensor(img.convert("RGB")), image_size_for_model("yolo")
                    )
                host_image = (host_img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)

                native_labels, native_masks = saved["labels"], saved["masks_packed"]
                control = host_masks(
                    runner.predictor, inputs, host_image, reference_decode, original_raw[-1]
                )
                row["native_host_postprocess_control"] = semantics(
                    native_labels, native_masks, *control
                )
                candidate = host_masks(
                    runner.predictor, inputs, host_image, candidate_decode, ort_raw[-1]
                )
                row["common_host_semantics"] = semantics(native_labels, native_masks, *candidate)
                row["raw_input_sha256"] = inputs_by_name[stem]
                result_path = output / (stem + ".ort.npz")
                np.savez(
                    result_path,
                    **dict(zip(names, ort_raw)),
                    decoded=candidate_decode.numpy(),
                    labels=candidate[0],
                    masks_packed=candidate[1],
                )
                row["ort_evidence_sha256"] = file_hash(result_path)
                print("Compared fresh heads", stem, row["common_host_semantics"], flush=True)
    largest_name = max(module_sizes, key=lambda name: module_sizes[name]["elements"])
    raw_elements = sum(o["elements"] for o in records[0]["raw_outputs"])
    dense_elements = int(np.prod(policy["shape"])) + raw_elements + float_initializers
    passed = all(
        row["native_host_bitwise"]
        and row["native_host_postprocess_control"]["passed"]
        and no_exceptions(row["raw_outputs"])
        and no_exceptions(row["common_host_decode"])
        and row["common_host_semantics"]["passed"]
        for row in records
    )
    write_json(
        output / "head_receipt.json",
        {
            "schema": policy["version"],
            "runtime": runtime,
            "passed": passed,
            "policy_sha256_lf": POLICY_SHA,
            "manifest_sha256": file_hash(manifest_path),
            "weight_sha256": file_hash(weights),
            "original_onnx_sha256": file_hash(original),
            "raw_onnx_sha256": file_hash(graph),
            "raw_onnx_bytes": graph.stat().st_size,
            "source_commit": policy["source_commit"],
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
            "onnx": onnx.__version__,
            "requested_torch_threads_before_predictor": 4,
            "torch_threads_at_receipt": torch.get_num_threads(),
            "ort_intra_op_threads": options.intra_op_num_threads,
            "operators": ops,
            "memory": {
                "float_initializer_elements": float_initializers,
                "input_elements": int(np.prod(policy["shape"])),
                "raw_output_elements": raw_elements,
                "largest_observed_torch_module": largest_name,
                "largest_observed_module_output": module_sizes[largest_name],
                "dense_int8_unaligned_weights_and_io_bytes": dense_elements,
                "dense_int16_unaligned_weights_and_io_bytes": 2 * dense_elements,
                "device_allocation": "unmeasured; compiler packing, work buffers and queues require vendor evidence",
            },
            "fields": records,
        },
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "policy", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        passed = audit(args.assets, args.policy, args.manifest, args.output)
    except Exception as exc:
        if args.output.is_dir():
            write_json(args.output / "failure.json", {"error": repr(exc), "protocol": POLICY_SHA})
        raise
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
