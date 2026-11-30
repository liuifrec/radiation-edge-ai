"""Render an authenticated figure for the expanded public COMPASS test panel."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from radiation_edge_ai.comet_demo import file_hash, write_json


def render(manifest_path, native, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = json.loads(manifest_path.read_text("utf-8"))
    receipt = json.loads((native / "native_receipt.json").read_text("utf-8"))
    if manifest["schema"] != "compass-deepcomet-test-sixteen-v2" or receipt[
        "manifest_sha256"
    ] != file_hash(manifest_path):
        raise ValueError("Expanded test membership or native receipt mismatch")
    table = native / "fields.csv"
    if file_hash(table) != receipt["output_sha256"][table.name]:
        raise ValueError("Per-field table identity mismatch")
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    names = [Path(f["image"]).stem for f in manifest["members"]]
    if [r["field"] for r in rows] != names:
        raise ValueError("Figure fields must follow the complete frozen membership")
    out.mkdir(parents=True, exist_ok=False)
    figure, axes = plt.subplots(1, 3, figsize=(12.7, 4.1), layout="constrained")
    sources = {}
    for ax, group in zip(axes[:2], ("normal", "hard")):
        row = next(r for r in rows if r["stratum"] == group)
        image = native / (row["field"] + ".overlay.png")
        sources[image.name] = file_hash(image)
        if sources[image.name] != receipt["output_sha256"][image.name]:
            raise ValueError("Overlay identity mismatch")
        with Image.open(image) as opened:
            ax.imshow(np.asarray(opened.convert("RGB")))
        ax.set_title(f"{group.capitalize()} field · {row['field']}", fontsize=10)
        ax.set_axis_off()
    ax = axes[2]
    colors = {"normal": "#176583", "hard": "#9b3d63"}
    for group, marker in [("normal", "o"), ("hard", "x")]:
        selected = [r for r in rows if r["stratum"] == group]
        ax.scatter(
            [int(r["references"]) for r in selected],
            [int(r["detections"]) for r in selected],
            color=colors[group],
            marker=marker,
            s=44,
            label=group.capitalize(),
        )
    hi = 1 + max(int(r[k]) for r in rows for k in ("references", "detections"))
    ax.plot([0, hi], [0, hi], linewidth=1, color="#697078", linestyle="--", zorder=0)
    ax.set(
        xlim=(-0.5, hi),
        ylim=(-0.5, hi),
        aspect="equal",
        xlabel="Expert comet instances",
        ylabel="Native COMPASS detections",
        title="Counts across 16 fields",
    )
    ax.legend(frameon=False)
    figure.suptitle(
        "Comet-assay segmentation on the original DeepComet test partition", fontsize=14
    )
    figure.supxlabel(
        "Cyan outlines show expert annotations. Magenta outlines show native CPU predictions.",
        fontsize=10,
    )
    png = out / "comet_test_fields.png"
    figure.savefig(png, dpi=220, facecolor="white")
    plt.close(figure)
    write_json(
        out / "figure_receipt.json",
        {
            "schema": "compass-public-test-figure-v2",
            "membership_sha256": file_hash(manifest_path),
            "native_receipt_sha256": file_hash(native / "native_receipt.json"),
            "table_sha256": file_hash(table),
            "representatives": "first frozen field per stratum",
            "overlay_sha256": sources,
            "figure_sha256": file_hash(png),
            "source_data": "Hong et al., Zenodo 6395303, CC BY-NC-SA 4.0",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.manifest, args.native, args.output)


if __name__ == "__main__":
    main()
