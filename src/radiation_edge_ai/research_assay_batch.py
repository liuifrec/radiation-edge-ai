"""Run new acquisitions on a registered FP32 CPU model and preserve case-level evidence."""
import argparse
import hashlib
import json
from functools import lru_cache
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image

from .audit_utils import sha256_file
from .dna_fiber.field_record import EXPECTED_MODEL_SHA256
from .dna_fiber.research_reference_cpu import GRAPH, SHAPE, checked
from .hardware.deployment_catalogue import DNAI, NASA, REFERENCES, RESNET16
from .research_acquisition import prepare_burden
from .research_batch import _exclusive, _json, _table
from .research_manifest import META, load_acquisitions

GRAPHS = {
    NASA: ("models/nasa_bps_53bp1/r1_v2_deployment/onnx/r1_countnet_v2_final_fp32_1x3x256x256_opset11.onnx",
           "a65718a8f07d5bcd8707bae78d8f730d56047db21e575fa55ba5396adc49a07e"),
    RESNET16: ("models/nasa_bps_53bp1/multimodel_v1_onnx_20261118T011220Z_f49930f7/resnet18/"
               "fold_female_role/resnet18_fold_female_role_fp32_opset11.onnx",
               "277ba0acd6c9e17200948d8f979cabe4fc56069b0e3885c7854d244667a706a2"),
    DNAI: (GRAPH, EXPECTED_MODEL_SHA256),
}


# Only specialize the app for the verified DNAi fcf20c7 wrappers. An editable
# checkout with different loader or decoder behavior must run its own code.
_DNAI_WRAPPERS = {
    "data/utils.py": "48d66fa90559dd60ff4a041a6de721038c80675e0fe5623c4c6eb00de64e6072",
    "inference.py": "e9bdf8b843c4ddd5d1e6c4c4eabb6cc54e9f45ac4a4e2d1b93b67e4355218ac6",
}


# SHA-256 of MONAI 1.5.2 compute_importance_map((512, 512), mode="gaussian",
# sigma_scale=0.125, device="cpu", dtype=torch.float32), in row-major order.
_GAUSSIAN_SHA256 = "dd3a363382214815caf46e16a5d958af226e25f20696f4170455ef28535d132b"


def _dnai_root():
    spec = find_spec("dnafiber")
    if spec is None or not spec.origin:
        raise ValueError("Cannot locate the installed DNAi processing sources")
    return Path(spec.origin).parent


def _fixed_dnai():
    upstream = _dnai_root()
    return (version("monai") == "1.5.2" and version("albumentations") == "2.0.8"
            and all(sha256_file(upstream / name) == digest for name, digest in _DNAI_WRAPPERS.items()))


def processing_identity(model):
    """Bind the numerical adapters and their libraries, including the editable DNAi code."""
    package = Path(__file__).parent
    sources = {}
    libraries = ["numpy", "Pillow"]
    if model == DNAI:
        import cv2

        local = ["dna_fiber/prepare_bie_validation_windows_512.py",
                 "dna_fiber/evaluate_bie_biological_fidelity_512.py"]
        upstream = _dnai_root()
        paths = [upstream / name for name in
                 ("data/utils.py", "data/preprocess.py", "data/readers.py", "inference.py")]
        paths.extend((upstream / "postprocess").glob("*.py"))
        for path in paths:
            sources["dnafiber/" + path.relative_to(upstream).as_posix()] = sha256_file(path)
        libraries += ["dnafiber", "torch", "torchvision", "monai", "albumentations", "albucore",
                      "numba", "llvmlite", "scikit-image", "scipy", "tifffile", "pandas"]
    else:
        local = ["research_acquisition.py"]
    for name in local:
        sources[name] = sha256_file(package / name)
    versions = {name: version(name) for name in libraries}
    if model == DNAI:
        versions["opencv"] = cv2.__version__
        return {"sources_sha256": sources, "versions": versions,
                "input_adapter": "fixed_512_v1" if _fixed_dnai() else "upstream"}
    return {"sources_sha256": sources, "versions": versions}


def plane(row, key):
    path = Path(row[key])
    if sha256_file(path) != row[key+"_sha256"]:
        raise ValueError(f"{key} file changed")
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with Image.open(path) as image:
        if image.n_frames != 1:
            raise ValueError("Select one native two-dimensional plane for each fluorescence channel")
        return np.asarray(image)


class CPU:
    def __init__(self, model, root, *, limited_threads=False):
        import onnxruntime as ort

        path = checked(root, *GRAPHS[model])
        opts = ort.SessionOptions()
        if model == DNAI:
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            if limited_threads:
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                for scope in ("intra_op", "inter_op"):
                    opts.add_session_config_entry(f"session.{scope}.allow_spinning", "0")
        else:
            if limited_threads:
                raise ValueError("The limited-thread comparison is defined for DNAi only")
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        node, = self.session.get_inputs()
        output, = self.session.get_outputs()
        shape = SHAPE if model == DNAI else (1, 3, 256, 256)
        if node.shape != list(shape) or node.type != "tensor(float)" or output.type != "tensor(float)":
            raise ValueError("The registered CPU graph interface differs from the selected model")
        self.input_name = node.name
        self.output = output.name
        self.identity = {"provider": self.session.get_providers(), "onnxruntime": ort.__version__,
                         "graph_sha256": sha256_file(path), "graph": str(path), "dtype": "float32",
                         "intra_op_num_threads": opts.intra_op_num_threads,
                         "inter_op_num_threads": opts.inter_op_num_threads,
                         "graph_optimization_level": opts.graph_optimization_level.name}
        if limited_threads:
            self.identity["allow_spinning"] = {
                scope: self.session.get_session_options().get_session_config_entry(f"session.{scope}.allow_spinning")
                for scope in ("intra_op", "inter_op")
            }

    def infer(self, array):
        result, = self.session.run([self.output], {self.input_name: array})
        if result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError("Nonfinite or incompatible network output")
        return result


def field_preview(row):
    path = Path(row["image"])
    if sha256_file(path) != row["image_sha256"]:
        raise ValueError("Field changed since import")
    with Image.open(path) as raw:
        if row["pixel_size_um"] != .26 or raw.mode != "RGB" or raw.size != (1024, 1024) or getattr(raw, "n_frames", 1) != 1:
            raise ValueError("DNAi requires one native 1024 × 1024 RGB field at 0.26 µm/pixel")
        return raw.copy()


_RGB_MEAN = (.485, .456, .406)
_RGB_STD = (.229, .224, .225)


def _setup_contract():
    from .dna_fiber import prepare_bie_validation_windows_512 as w

    geometry = (w.EXPECTED_IMAGE, w.PIXEL_SIZE_UM, w.TILE, w.STRIDE, w.OVERLAP, w.CLARITY)
    if geometry != ((1, 3, 1024, 1024), .26, 512, 256, .5, 1.):
        raise ValueError("DNAi field geometry differs from the verified model")
    return (DNAI, EXPECTED_MODEL_SHA256, REFERENCES[DNAI]["artifacts"]["nef"][1],
            geometry, tuple(_DNAI_WRAPPERS.items()))


def _rgb_transform():
    import albumentations as A

    return _cached_rgb_transform(_setup_contract(), _RGB_MEAN, _RGB_STD,
                                 A.Compose, A.Normalize, A.ToTensorV2)


@lru_cache(maxsize=1)
def _cached_rgb_transform(_contract, mean, std, compose, normalize, to_tensor):
    return compose([normalize(mean=mean, std=std), to_tensor()])


def dnai_setup_counts():
    return {name: {"hits": info.hits, "misses": info.misses} for name, info in (
        ("rgb_transform", _cached_rgb_transform.cache_info()),
        ("field_importance", _cached_field_importance.cache_info()),
    )}


def _field_tensor(path):
    if _fixed_dnai():
        # The app always uses native RGB and no channel reversal. Load just
        # the image operations, without Streamlit or the training framework.
        from dnafiber.data.preprocess import preprocess
        from dnafiber.data.readers import read_img

        image = preprocess(read_img(path), pixel_size=.26, verbose=False, clarity=1.)
        transform = _rgb_transform()
    else:
        from dnafiber.data.utils import load_image
        from dnafiber.inference import transform

        image = load_image(path, reverse_channel=False, pixel_size=.26, verbose=False, clarity=1.)
    return transform(image=image)["image"].unsqueeze(0).numpy().astype(np.float32, copy=False)


def prepared_field(row):
    from .dna_fiber.prepare_bie_validation_windows_512 import starts

    preview = field_preview(row)
    tensor = _field_tensor(Path(row["image"]))
    if tensor.shape != (1, 3, 1024, 1024) or not np.isfinite(tensor).all():
        raise ValueError("The upstream DNAi preparation did not preserve the 1024-pixel native field")
    return preview, [(y, x, np.ascontiguousarray(tensor[:, :, y:y+512, x:x+512])) for y in starts(1024) for x in starts(1024)]


def field(row, cpu, base, *, save_probabilities=False):
    start = perf_counter()
    preview, inputs = prepared_field(row)
    pre_ms = (perf_counter()-start)*1000
    logits_dir = base/"logits"
    logits_dir.mkdir()
    windows = []
    for index, (y, x, tensor) in enumerate(inputs):
        tic = perf_counter()
        values = cpu.infer(tensor)
        ms = (perf_counter()-tic)*1000
        if values.shape != SHAPE:
            raise ValueError("Invalid DNAi output geometry")
        name = f"00_{index:02d}_field.npy"
        np.save(logits_dir/name, values, allow_pickle=False)
        windows.append({"index": index, "y": y, "x": x, "tensor_bytes_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
                        "logits_file": "logits/"+name, "logits_sha256": sha256_file(logits_dir/name), "neural_ms": ms})
    case = reconstruct_field(row, preview, base, windows, save_probabilities=save_probabilities)
    return dict(case, preprocessing_ms=pre_ms, neural_ms=sum(w["neural_ms"] for w in windows))


def _field_importance():
    from .dna_fiber.evaluate_bie_biological_fidelity_512 import SIGMA_SCALE, TILE

    if (TILE, SIGMA_SCALE) != (512, .125):
        raise ValueError("DNAi stitching geometry or sigma differs from the verified model")
    return _cached_field_importance(_setup_contract(), TILE, SIGMA_SCALE, _GAUSSIAN_SHA256)


@lru_cache(maxsize=1)
def _cached_field_importance(_contract, tile, sigma_scale, expected_digest):
    """Reuse only the fixed window weights. Fall back on different CPU rounding."""
    import torch

    axis = torch.arange(tile, dtype=torch.float32, device="cpu") - (tile - 1) / 2
    weights = torch.exp(axis.square() / (-2 * (tile * sigma_scale) ** 2))
    importance = (weights[:, None] * weights[None, :]).clamp_min_(1e-3).numpy()
    if hashlib.sha256(importance).hexdigest() != expected_digest:
        return None
    importance.setflags(write=False)
    return importance


def _three_class_labels(probs):
    """Match first-index argmax for the registered three finite probability planes."""
    if (probs.ndim != 4 or probs.shape[:2] != (1, 3) or probs.dtype != np.float32
            or not np.isfinite(probs).all()):
        raise ValueError("Expected three finite FP32 DNAi probability planes")
    first, second, third = probs[0]
    labels = (second > first).astype(np.uint8)
    labels[third > np.maximum(first, second)] = 2
    return labels


def _field_maps(records, directory):
    import torch

    from .dna_fiber.evaluate_bie_biological_fidelity_512 import (
        stitch_probabilities,
        stitch_with_importance,
    )

    importance = _field_importance() if _fixed_dnai() else None
    if importance is not None:
        import cv2

        probs = stitch_with_importance(records, directory, importance)
        labels = _three_class_labels(probs)
        seg = cv2.morphologyEx(labels, cv2.MORPH_DILATE, kernel=np.ones((3, 3), dtype=np.uint8))
        return probs, seg, "fixed_512_v1"

    from dnafiber.inference import probas_to_segmentation

    probs = stitch_probabilities(records, directory, "floating")
    return probs, probas_to_segmentation(torch.from_numpy(probs)), "upstream"


def reconstruct_field(row, preview, base, windows, *, save_probabilities=False):
    from dnafiber.postprocess import refine_segmentation

    tic = perf_counter()
    records = [{"window_index": w["index"], "image_index": 0, "sample_id": "field", "y": w["y"], "x": w["x"]}
               for w in windows]
    probs, labels, decoder = _field_maps(records, base/"logits")
    seg = np.asarray(labels, dtype=np.uint8)
    if seg.shape != (1024, 1024) or not np.isin(seg, [0, 1, 2]).all():
        raise ValueError("Unexpected reconstructed class map")
    fibers = refine_segmentation(seg).valid_copy()
    fiber_table = fibers.to_df(pixel_size=.26, img_name=row["item_id"])
    post_ms = (perf_counter()-tic)*1000
    Image.fromarray(seg).save(base/"classes.png")
    rgb = np.array(preview)
    palette = np.array([[0,0,0], [255,158,63], [64,209,204]], np.uint8)
    fg = seg != 0
    rgb[fg] = np.rint(.35*rgb[fg] + .65*palette[seg[fg]]).astype("uint8")
    Image.fromarray(rgb).save(base/"overlay.png")
    fiber_table.to_csv(base/"fibers.csv", index=False)
    _json(base/"windows.json", windows)
    files = ["classes.png", "overlay.png", "fibers.csv", "windows.json"]
    if save_probabilities:
        np.save(base/"probabilities.npy", probs, allow_pickle=False)
        files.append("probabilities.npy")
    return {"valid_fibers": len(list(fibers)), "windows": len(windows), "postprocessing_ms": post_ms,
            "reconstruction_adapter": decoder, "files": {f: sha256_file(base/f) for f in files}}


def burden(row, cpu, base):
    start = perf_counter()
    x = prepare_burden(plane(row, "fitc"), plane(row, "dapi"))
    pre = perf_counter()
    prediction = cpu.infer(x)
    inferred = perf_counter()
    if prediction.size != 1 or not np.isfinite(prediction).all():
        raise ValueError("Expected one finite scalar burden")
    value = float(prediction.item())
    done = perf_counter()
    # Show the model inputs on the padded canvas, FITC in green and DAPI in blue.
    overlay = np.zeros((256,256,3), dtype=np.uint8)
    overlay[:,:,1] = np.rint(x[0,0]*255).astype("uint8")
    overlay[:,:,2] = np.rint(x[0,1]*255).astype("uint8")
    Image.fromarray(overlay).save(base/"overlay.png")
    np.save(base/"burden.npy", prediction, allow_pickle=False)
    return {"latent_burden": value, "input_bytes_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "preprocessing_ms": (pre-start)*1000, "neural_ms": (inferred-pre)*1000,
            "postprocessing_ms": (done-inferred)*1000, "files": {f: sha256_file(base/f) for f in ("overlay.png", "burden.npy")}}


def run(args):
    root = args.data_root.resolve(strict=True)
    source, out = args.input.resolve(strict=True), args.out.resolve()
    if root not in out.parents or out == source or (source.is_dir() and source in out.parents):
        raise ValueError("Choose an external results folder outside the input collection")
    rows = load_acquisitions(source, args.model)
    plan = {"schema": "research_acquisitions_v2", "model": args.model, "backend": "cpu_onnx", "rows": rows,
            "source": str(source), "code": sha256_file(Path(__file__)), "model_sha256": GRAPHS[args.model][1]}
    if args.resume and not (out/"plan.json").is_file():
        raise ValueError("Resume requires the original research batch directory")
    out.mkdir(parents=True, exist_ok=args.resume)
    with _exclusive(out):
        if args.resume:
            original = json.loads((out/"plan.json").read_bytes())
            if "processing" not in original:
                raise ValueError("Original plan lacks processing provenance; start a fresh run")
        plan["processing"] = processing_identity(args.model)
        if not args.resume:
            _json(out/"plan.json", plan)
        elif original != plan:
            raise ValueError("Inputs, metadata, model, processing or code changed")
        previous = json.loads((out/"receipt.json").read_bytes()) if args.resume and (out/"receipt.json").exists() else {}
        if args.resume and not previous.get("runtime") and any(out.glob("case-*")):
            raise ValueError("Completed cases lack original runtime provenance; start a fresh run")
        if previous:
            if previous.get("plan_sha256") != sha256_file(out/"plan.json"):
                raise ValueError("Previous receipt belongs to another plan")
            for index,item in enumerate(previous["items"]):
                folder = out/f"case-{index:05d}"
                if sha256_file(folder/"case.json") != item["case_sha256"]:
                    raise ValueError("Previously completed case record changed")
                for name,digest in item["files"].items():
                    if sha256_file(folder/name) != digest:
                        raise ValueError("Previously completed case export changed")
                if "windows.json" in item["files"]:
                    for window in json.loads((folder/"windows.json").read_bytes()):
                        if sha256_file(folder/window["logits_file"]) != window["logits_sha256"]:
                            raise ValueError("Previously saved DNAi logits changed")
            if previous["status"] == "complete":
                if any(sha256_file(out/f) != digest for f,digest in previous["outputs"].items()):
                    raise ValueError("Completed measurements changed")
                return previous
        state = {"schema": "research_acquisition_measurements_v2", "scope": "new research inputs",
                 "engineering_qualification": False, "independent_biological_validation": False,
                 "physical_execution": False, "model": args.model, "backend": "cpu_onnx", "total": len(rows),
                 "completed": 0, "items": [], "attempts": previous.get("attempts", []),
                 "outputs": {}, "plan_sha256": sha256_file(out/"plan.json"), "status": "running",
                 "runtime": previous.get("runtime")}
        attempt = {"model_loads": 0}
        state["attempts"].append(attempt)
        runtime = None
        active = None
        started = perf_counter()
        try:
            for i, row in enumerate(rows):
                active = row["item_id"]
                base = out/f"case-{i:05d}"
                if base.exists():
                    case = json.loads((base/"case.json").read_bytes())
                    if (case.get("runtime") != state["runtime"] or case.get("plan_sha256") != state["plan_sha256"]
                            or case["input"] != row or any(sha256_file(base/f) != h for f,h in case["files"].items())
                            or case["model_sha256"] != GRAPHS[args.model][1]):
                        raise ValueError("Previously completed case changed")
                    if "windows.json" in case["files"]:
                        for window in json.loads((base/"windows.json").read_bytes()):
                            if sha256_file(base/window["logits_file"]) != window["logits_sha256"]:
                                raise ValueError("Previously saved DNAi logits changed")
                else:
                    if args.cancel_file and args.cancel_file.exists():
                        state["status"] = "cancelled"
                        break
                    if runtime is None:
                        tic = perf_counter()
                        runtime = CPU(args.model, root)
                        attempt.update(model_loads=1, model_load_ms=(perf_counter()-tic)*1000, runtime=runtime.identity)
                        if not runtime.identity or (state["runtime"] is not None and state["runtime"] != runtime.identity):
                            raise ValueError("Runtime identity missing or changed since the initial attempt")
                        state["runtime"] = runtime.identity
                        # A crash after a case rename can leave only this pre-inference receipt.
                        _json(out/"receipt.json", state)
                    temp = out/(".case-"+uuid4().hex)
                    temp.mkdir()
                    tic = perf_counter()
                    case = (field if args.model==DNAI else burden)(row, runtime, temp)
                    case.update(input=row, model_sha256=GRAPHS[args.model][1], host_to_files_ms=(perf_counter()-tic)*1000,
                                runtime=state["runtime"], plan_sha256=state["plan_sha256"])
                    _json(temp/"case.json", case)
                    temp.rename(base)
                state["items"].append({**case, "item_id": active, "overlay": base.name+"/overlay.png",
                                       "case_sha256": sha256_file(base/"case.json")})
                state["completed"] = i+1
                print(json.dumps({"event":"progress", "item_id":active, "completed":i+1, "total":len(rows)}), flush=True)
            else:
                state["status"] = "complete"
            measures = [{**i["input"], **i} for i in state["items"]]
            metric = "valid_fibers" if args.model == DNAI else "latent_burden"
            _table(out/"measurements.csv", ["item_id",*META,metric,"preprocessing_ms","neural_ms","postprocessing_ms","host_to_files_ms"], measures)
            state["outputs"]["measurements.csv"] = sha256_file(out/"measurements.csv")
            groups = {}
            for r in measures:
                groups.setdefault(r["sample_id"], []).append(r)
            sample_rows = [{**{k: group[0][k] for k in META if k != "acquisition_id"},
                            "images": len(group), "mean_"+metric: sum(r[metric] for r in group)/len(group)} for group in groups.values()]
            _table(out/"sample_measurements.csv", [*(k for k in META if k != "acquisition_id"),"images","mean_"+metric], sample_rows)
            state["outputs"]["sample_measurements.csv"] = sha256_file(out/"sample_measurements.csv")
        except Exception as exc:
            state.update(status="failed", failed_item=active, error=str(exc))
            raise
        finally:
            attempt["elapsed_ms"] = (perf_counter()-started)*1000
            _json(out/"receipt.json", state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=GRAPHS, required=True)
    for key in ("input", "out", "data-root"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cancel-file", type=Path)
    return 0 if run(parser.parse_args())["status"] == "complete" else 130


if __name__ == "__main__":
    raise SystemExit(main())
