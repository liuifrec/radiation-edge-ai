"""Export scoped measurements from the four authenticated physical reference receipts."""
import argparse
import csv
import json
from pathlib import Path

from .desktop_runtime import sha256
from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT, catalogue

EVIDENCE = {NASA: "physical_replay", DNAI: "physical_replay", SPOT: "physical_panel",
            RESNET16: "repeatability_audit"}
MASK_INDEX = ("audits/dnai_characterization_sensitivity_20260916/artifact_hash_inventory.csv",
              "d6ee8f5f0abcffe65a25947b0bec3e425b20d8e3b5c1dbb15fa8891de25d9b9d")


def checked(root, relative, digest):
    path = (root / relative).resolve(strict=True)
    if root not in path.parents or sha256(path) != digest:
        raise ValueError(f"Registered artifact failed authentication: {relative}")
    return path


def measurements(model, receipt):
    if model == DNAI:
        return [dict(item_id=field, **values) for field, values in receipt["fields"].items()]
    if model == NASA:
        return [dict(item_id="historical_replay", **receipt["historical_comparison"],
                     mean_usb_ms=receipt["mean_hardware_send_receive_ms"])]
    if model == SPOT:
        return [dict(item_id=r["case_id"], crop_count=r["physical_counts"]["crop"],
                     target_count=r["physical_counts"]["target"], reference_crop=r["reference_counts"]["crop"],
                     reference_target=r["reference_counts"]["target"], usb_ms=r["timings_ms"]["send_receive"],
                     host_ms=r["timings_ms"]["end_to_end"]) for r in receipt["rows"]]
    return [dict(item_id=f"training_replay_{r['trial']}", inputs=r["inputs"], exact_words=r["exact_words"],
                 exact_float32=r["exact_float32"], max_absolute_error=r["max_absolute_error"], mae=r["mae"],
                 upload_calls=r["successful_upload_calls"], usb_median_ms=r["usb"]["median_ms"],
                 host_median_ms=r["host"]["median_ms"]) for r in receipt["measured_trials"]]


def mask_figure(root, out, field, inventory, model_dir):
    from PIL import Image, ImageDraw
    import numpy as np
    names = ("floating512", "physical_kl720")
    canvas = Image.new("RGB", (1024, 548), "white")
    draw = ImageDraw.Draw(canvas)
    inputs = {}
    for side, name in enumerate(names):
        digest = inventory[(field, name + "_segmentation")]
        relative = model_dir / "hardware_biological_fidelity" / field / (name + "_segmentation_class_ids.png")
        path = checked(root, relative, digest)
        inputs[relative.as_posix()] = digest
        with Image.open(path) as image:
            labels = np.array(image)
        if labels.ndim != 2 or not np.isin(labels, [0, 1, 2]).all():
            raise ValueError("Unrecognized DNAi class map")
        colors = np.array([[17, 20, 26], [243, 158, 63], [64, 209, 204]], dtype=np.uint8)
        panel = Image.fromarray(colors[labels])
        panel.thumbnail((512, 512), Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST)
        canvas.paste(panel, (512 * side, 34))
        draw.text((8 + 512 * side, 10), f"{field}   {name}   |   red tract: orange   green tract: teal", fill="black")
    filename = field + ".png"
    canvas.save(out / filename)
    return filename, inputs


def export(model, root, out):
    root, out = Path(root).resolve(strict=True), Path(out).resolve()
    if root not in out.parents:
        raise ValueError("Use a new results directory under the data root.")
    row = catalogue()[model]
    artifacts = row["artifacts"]
    identity = {n: artifacts[n] for n in ("nef", EVIDENCE[model])}
    for relative, digest in identity.values():
        checked(root, relative, digest)
    receipt = json.loads((root / artifacts[EVIDENCE[model]][0]).read_bytes())
    rows = measurements(model, receipt)
    out.mkdir(parents=True, exist_ok=False)
    result = {"schema": "research_reference_export_v1", "status": "incomplete", "model": model,
              "backend": "archived_physical_measurements", "physical_execution_this_run": False,
              "input_artifacts": dict(identity), "biological_accuracy": row["biological_accuracy"],
              "independent_source_validation": row["independent_source_validation"], "items": [], "outputs": {}}
    receipt_path = out / "receipt.json"
    try:
        with (out / "measurements.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result["outputs"]["measurements.csv"] = sha256(out / "measurements.csv")
        inventory = {}
        if model == DNAI:
            with checked(root, *MASK_INDEX).open(encoding="utf-8-sig", newline="") as handle:
                inventory = {(r["sample_id"], r["artifact"]): r["sha256"] for r in csv.DictReader(handle)}
            result["input_artifacts"]["mask_inventory"] = MASK_INDEX
        for r in rows:
            item = {"item_id": r["item_id"]}
            if model == DNAI:
                model_dir = Path(artifacts["nef"][0]).parents[1]
                name, inputs = mask_figure(root, out, r["item_id"], inventory, model_dir)
                item.update(overlay=name, mask_sha256=inputs)
                result["outputs"][name] = sha256(out / name)
            result["items"].append(item)
        result.update(status="complete", completed=len(rows), total=len(rows))
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        receipt_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=EVIDENCE, required=True)
    for name in ("data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    print(export(args.model, args.data_root, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
