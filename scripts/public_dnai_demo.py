"""Compare the three archived DNAi v3 fields to all four deposited grader masks."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from radiation_edge_ai.desktop_runtime import sha256
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, catalogue
from radiation_edge_ai.reference_results import MASK_INDEX, checked

URL = "https://zenodo.org/records/18868353/files/DNAI_Data_V2.zip?download=1"
IMAGES = {
    "1/tile_4": "0a486569f339a6b0a49fa1b19e97c3387fc40701ff4341a09763ec10cc57dbfd",
    "2/tile_9": "131f1b4f4dcd3c0c5bacc2d1d0908da63a527977c2fdc373e9c803a6dcc1110c",
    "16/tile_5": "1b11468634536c62036ad45361a41b1bbda5a615bdfc3026d91681af44bea6a1",
}
GRADERS = ("H1", "H2", "H3", "H4")


def compare_masks(labels, annotation):
    if annotation.mode not in ("RGB", "RGBA"):
        raise ValueError("Expected an RGB grader annotation")
    rgb = np.asarray(annotation.convert("RGB"))
    target = (rgb[:, :, 0] > 150) | (rgb[:, :, 1] > 150)
    if labels.shape != target.shape:
        raise ValueError("The archived mask and annotation must share their original acquisition geometry")
    predicted = labels > 0
    denominator = int(predicted.sum()) + int(target.sum())
    return 2 * int((predicted & target).sum()) / denominator if denominator else 1.0


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def run(root, out, archive, download):
    root, out = root.resolve(strict=True), out.resolve()
    if root not in out.parents:
        raise ValueError("Choose a new external results directory under the data root")
    out.mkdir(parents=True, exist_ok=False)
    assets = catalogue()[DNAI]["artifacts"]
    model_path, model_sha = assets["nef"]
    checked(root, model_path, model_sha)
    evidence = Path(model_path).parents[1] / "hardware_biological_fidelity"
    inventory = {(r["sample_id"], r["artifact"]): r["sha256"] for r in read_csv(checked(root, *MASK_INDEX))}
    original_sha = "d0d76a4ea8786e7c7475f68edef9da1e4f98b0a78d9729719fb526b2f913593b"
    original = {(r["sample_id"], r["grader"], r["condition"]): r for r in read_csv(
        checked(root, evidence / "ai_vs_human.csv", original_sha))}
    if download:
        archive = out / "DNAI_Data_V2.zip"
        with urlopen(URL, timeout=90) as response, archive.open("xb") as target:
            shutil.copyfileobj(response, target)
    result = {"status": "running", "data_doi": "10.5281/zenodo.18868353", "data_license": "CC BY 4.0",
              "nef_sha256": model_sha, "source": URL, "archive": str(archive),
              "mask_inventory_sha256": MASK_INDEX[1], "original_comparison_sha256": original_sha,
              "input_sha256": {}, "outputs": {}, "physical_execution_this_run": False}
    measures = []
    try:
        with ZipFile(archive) as package:
            def extract(name, expected):
                raw = package.read("zenodo/intergrader/" + name)
                digest = hashlib.sha256(raw).hexdigest()
                if digest != expected:
                    raise ValueError("Public member hash mismatch: " + name)
                result["input_sha256"][name] = digest
                dest = out / "inputs" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
                return dest

            for key, image_sha in IMAGES.items():
                field = key.replace("/", "__")
                path = extract("images/" + key + ".jpeg", image_sha)
                montage = Image.new("RGB", (768, 556), "white")
                draw = ImageDraw.Draw(montage)
                def panel(image, i, label):
                    x, y = (i % 3) * 256, (i // 3) * 278
                    draw.text((x + 4, y + 2), label, fill="black")
                    montage.paste(image.resize((256, 256), Image.Resampling.NEAREST
                                               if hasattr(Image, "Resampling") else Image.NEAREST), (x, y + 22))
                with Image.open(path) as image:
                    panel(image.convert("RGB"), 0, field + " input")
                masks = {}
                for name in ("floating512", "physical_kl720"):
                    relative = evidence / field / (name + "_segmentation_class_ids.png")
                    digest = inventory[field, name + "_segmentation"]
                    with Image.open(checked(root, relative, digest)) as im:
                        masks[name] = np.array(im)
                    result["input_sha256"][relative.as_posix()] = digest
                colors = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0]], dtype=np.uint8)
                panel(Image.fromarray(colors[masks["physical_kl720"]]), 1, "KL720 class mask")
                for i, grader in enumerate(GRADERS):
                    annot = extract(f"annotations/{grader}/common/{key}.png", inventory[field, grader + "_annotation"])
                    with Image.open(annot) as image:
                        panel(image.convert("RGB"), i + 2, grader)
                        for backend, labels in masks.items():
                            condition = "physicalKL720" if backend == "physical_kl720" else "floating512"
                            reference = original[field, grader, condition]
                            dice = compare_masks(labels, image)
                            if abs(dice - float(reference["foreground_dice"])) > 1e-12:
                                raise ValueError("Recomputed foreground Dice differs from the deposited comparison")
                            measures.append(dict(field=field, grader=grader, backend=backend, foreground_dice=dice,
                                                 archived_instance_f1=reference["detection_f1"],
                                                 model_fibers=reference["ai_valid_fibers"],
                                                 grader_fibers=reference["human_valid_fibers"]))
                montage.save(out / (field + ".png"))
                result["outputs"][field + ".png"] = sha256(out / (field + ".png"))
        with (out / "measurements.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(measures[0]))
            writer.writeheader()
            writer.writerows(measures)
        result["outputs"]["measurements.csv"] = sha256(out / "measurements.csv")
        result.update(status="complete", fields=len(IMAGES), annotations=12, dice_verified=len(measures))
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.data_root, args.out, args.archive, args.download)
