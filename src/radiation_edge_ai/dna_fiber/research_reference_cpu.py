"""Replay the three frozen FP512 fields and compare to the original CPU logits and reconstruction."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.dna_fiber.field_record import EXPECTED_MODEL_SHA256

BASE = Path("models/dnai/unet_mobileone_s1/kneron")
EVIDENCE = BASE / "int8_512_v3_pct100/hardware_biological_fidelity"
GRAPH = BASE / "unet_mobileone_s1_512x512_opset11_optimized.onnx"
PANEL = BASE / "int8_512/validation_512_overlap50/validation_windows_manifest.json"
INPUTS = Path("audits/dnai_physical_panel_20260916/dnai_physical_panel_checksum_inventory.csv")
MASKS = Path("audits/dnai_characterization_sensitivity_20260916/artifact_hash_inventory.csv")
FIELDS = EVIDENCE / "per_image.csv"
IDENTITIES = {
    GRAPH: EXPECTED_MODEL_SHA256,
    PANEL: "fa1eed5231bc9362231eb59f34ea7bf45fa6012e584ea2af1deda0282ab01711",
    INPUTS: "54473ad94c06b7f2cfca24d6de724986928ac25e17907a80bad3da01d7dd8e58",
    MASKS: "d6ee8f5f0abcffe65a25947b0bec3e425b20d8e3b5c1dbb15fa8891de25d9b9d",
    FIELDS: "0ba76bd7ef768d7baea2ab899f2ac04a6e43f69002debad38862eaa531abdb91",
}
# For each field, SHA256 of nine concatenated lowercase logit-file SHA256 strings, then the NPZ SHA256.
ARCHIVES = {
    "1__tile_4": ("14eb379f4315f14753f401fc7543e19386095190543d90b10892ee6fe9b50dd2",
                  "84ffdb70292e08b6ea58ff153e761be6550b2c41019d92710a72f367b4af78b4"),
    "2__tile_9": ("efa9238f956851be70be658aa6a286c6a0850ba28737fccecb456b0c1548d57a",
                  "dd3141c364d6cb078a4cb6b274cdd60b7708ed29225de31eb46bdbeed11ed6fe"),
    "16__tile_5": ("dc38b7e4d12593f6f98dd65f625c0fc3f6e5391f3a44c17a3c2b460986eba5ec",
                   "8ad8351f2d2602eece0df0b56b115d5f7fa3e29fc87c9293a42caf13e5311f75"),
}
SHAPE = (1, 3, 512, 512)


def checked(root, relative, expected):
    path = (root / relative).resolve(strict=True)
    if root not in path.parents or sha256_file(path) != expected:
        raise ValueError(f"Frozen FP512 artifact identity failed: {relative}")
    return path


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def delta(a, b):
    if a.shape != b.shape or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError("FP512 arrays differ in shape or dtype")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite FP512 array")
    errors = np.abs(np.subtract(a, b, dtype=np.float64))
    return {"bit_equal": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
            "max_abs": float(errors.max()), "mean_abs": float(errors.mean())}


def sources(root):
    paths = {rel: checked(root, rel, sha) for rel, sha in IDENTITIES.items()}
    records = json.loads(paths[PANEL].read_bytes())["records"]
    inp = {(r["sample_id"], int(r["window_index"])): r["input_sha256"] for r in table(paths[INPUTS])}
    masks = {r["sample_id"]: r["sha256"] for r in table(paths[MASKS]) if r["artifact"] == "floating512_segmentation"}
    fibers = {r["sample_id"]: int(r["floating_512_valid_fibers"]) for r in table(paths[FIELDS])}
    result = {}
    for field, (expected, psha) in ARCHIVES.items():
        selected = [r for r in records if r["sample_id"] == field]
        if [r["window_index"] for r in selected] != list(range(9)):
            raise ValueError("Unexpected frozen DNAi window membership")
        window_rows = []
        for r in selected:
            path = checked(root, PANEL.parent / r["tensor"], inp[(field, r["window_index"])])
            ref = root / EVIDENCE / "floating_reference_outputs" / path.name
            window_rows.append((r, path, ref, inp[(field, r["window_index"])], sha256_file(ref)))
        inventory = "".join(w[-1] for w in window_rows).encode("ascii")
        if hashlib.sha256(inventory).hexdigest() != expected:
            raise ValueError(f"Archived FP512 logits changed for {field}")
        prob = checked(root, EVIDENCE/field/"floating512_stitched_probabilities.npz", psha)
        mask = checked(root, EVIDENCE/field/"floating512_segmentation_class_ids.png", masks[field])
        result[field] = (window_rows, prob, mask, fibers[field])
    return result


def replay(root, out):
    import onnxruntime as ort
    import torch
    from dnafiber.inference import probas_to_segmentation
    from dnafiber.postprocess import refine_segmentation
    from PIL import Image, ImageDraw

    from radiation_edge_ai.dna_fiber.evaluate_bie_biological_fidelity_512 import (
        stitch_probabilities,
    )
    from radiation_edge_ai.dna_fiber.evaluate_kl720_hardware_biological_fidelity_512 import (
        make_session,
    )

    root, out = Path(root).resolve(strict=True), Path(out).resolve()
    if root not in out.parents:
        raise ValueError("Use a fresh run folder under the external data root")
    out.mkdir(parents=True, exist_ok=False)
    state = {"schema": "dnai_fp512_cpu_reference_v1", "status": "running", "backend": "onnx_cpu",
             "model": "dnai-fiber-v3", "mode": "frozen_fp512_reference", "new_usb_execution": False,
             "onnxruntime": ort.__version__, "torch": torch.__version__, "script_sha256": sha256_file(Path(__file__)),
             "original_files": {k.as_posix(): v for k, v in IDENTITIES.items()}, "model_loads": 0,
             "total": 27, "completed": 0, "items": [], "outputs": {}}
    windows = []
    fields = []
    try:
        all_sources = sources(root)
        base = out / "window_logits"
        base.mkdir()
        start = perf_counter()
        session = make_session(root / GRAPH)
        state.update(model_loads=1, model_load_ms=(perf_counter()-start)*1000, providers=session.get_providers())
        for field, (records, prob_path, mask_path, n_fibers) in all_sources.items():
            for record, path, old, ihash, ohash in records:
                tensor = np.load(path, allow_pickle=False)
                if tensor.shape != SHAPE or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
                    raise ValueError("Invalid frozen FP512 input")
                tick = perf_counter()
                logits, = session.run(None, {session.get_inputs()[0].name: tensor})
                infer_ms = (perf_counter()-tick)*1000
                error = delta(logits, np.load(old, allow_pickle=False))
                dest = base / path.name
                np.save(dest, logits, allow_pickle=False)
                windows.append({"field": field, "window_index": record["window_index"], "input_sha256": ihash,
                                "archived_logit_sha256": ohash, "replay_logit_sha256": sha256_file(dest),
                                "onnx_ms": infer_ms, **error})
                state["completed"] += 1
                print(json.dumps({"event": "progress", "completed": state["completed"], "total": 27,
                                  "item_id": field}), flush=True)
            probs = stitch_probabilities([r[0] for r in records], base, "floating")
            with np.load(prob_path, allow_pickle=False) as old:
                error = delta(probs[0], old["probabilities"])
            seg = np.asarray(probas_to_segmentation(torch.from_numpy(probs)))
            if seg.shape != (1024, 1024) or not np.isin(seg, [0, 1, 2]).all():
                raise ValueError("Unexpected reconstructed DNAi classes or field size")
            count = len(list(refine_segmentation(seg).valid_copy()))
            with Image.open(mask_path) as image:
                historical = np.array(image)
            mismatches = int(np.count_nonzero(seg != historical))
            colors = np.asarray([[17, 20, 26], [243, 158, 63], [64, 209, 204]], dtype=np.uint8)
            canvas = Image.new("RGB", (1024, 544), "white")
            draw = ImageDraw.Draw(canvas)
            for i, (values, label) in enumerate(((historical, "Archived FP512"), (seg, "Current FP512"))):
                image = Image.fromarray(colors[values.astype(np.uint8)])
                image.thumbnail((512, 512), getattr(Image, "Resampling", Image).NEAREST)
                canvas.paste(image, (512*i, 30))
                draw.text((512*i+5, 8), field+"  "+label, fill="black")
            name = field + ".png"
            canvas.save(out / name)
            mask_name = field + "_classes.png"
            Image.fromarray(seg.astype(np.uint8)).save(out / mask_name)
            field_windows = [r for r in windows if r["field"] == field]
            summary = {"item_id": field, "archived_valid_fibers": n_fibers, "valid_fibers": count,
                       "exact_logit_windows": sum(r["bit_equal"] for r in field_windows),
                       "logit_max_abs": max(r["max_abs"] for r in field_windows), "probability_bit_equal": error["bit_equal"],
                       "probability_max_abs": error["max_abs"], "probability_mean_abs": error["mean_abs"],
                       "class_pixel_differences": mismatches, "median_neural_ms": float(np.median([r["onnx_ms"] for r in field_windows]))}
            fields.append(summary)
            state["items"].append({**summary, "overlay": name, "archived_probability_sha256": sha256_file(prob_path),
                                   "archived_mask_sha256": sha256_file(mask_path)})
            state["outputs"].update({f: sha256_file(out/f) for f in (name, mask_name)})
        state["bitwise_reproduced"] = all(r["exact_logit_windows"] == 9 and r["probability_bit_equal"]
                                          and r["class_pixel_differences"] == 0 and r["valid_fibers"] == r["archived_valid_fibers"]
                                          for r in fields)
        state["status"] = "complete" if state["bitwise_reproduced"] else "differences_observed"
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        for name, rows in (("windows.csv", windows), ("measurements.csv", fields)):
            if rows:
                write_table(out / name, rows)
                state["outputs"][name] = sha256_file(out/name)
        (out/"receipt.json").write_text(json.dumps(state, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    result = replay(args.data_root, args.out)
    return 0 if result["bitwise_reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
