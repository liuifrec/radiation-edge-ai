# DeepFoci native volumetric screen

The published PyTorch 3D U-Net has 2,188,211 parameters. Its input is a volume with ordered 53BP1, γH2AX and DAPI channels. The three outputs encode the two focus markers and their overlap. The screen measures the two marker-specific endpoints. We kept the separately derived overlap endpoint out of those counts. The authors' dataset contains irradiated NHDF and U-87 cell cultures with annotated 3D focus coordinates. The data release specifies CC BY 4.0. The pinned GitHub source and serialized detector have no explicit redistribution license in the inspected repository. This runner obtains the source and weights from the publisher and retains the scientific artifacts externally. [DeepFoci study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8668444/) · [Pinned author detector](https://github.com/tomasvicar/DeepFoci/tree/c22b752569e4ef582e32c9158a522aeae5b9234a/python/foci_detection_training) · [Published part 2 dataset](https://zenodo.org/records/5549971).

The platform designated NHDF field 0001 at 0.5 Gy and 30 minutes as training material in November. Attribution to an original publication-level train/test split for this particular field is unresolved. The 49.57 GB ZIP lists all four members under one acquisition. The acquire command verifies exact bounded byte ranges, per-member SHA256 and the source URL. It reads approximately 151 MB. An existing registered DAPI and γH2AX pair can also be used, with the separately authenticated 53BP1 range. The point conversion follows the authors' one-based XYZ to zero-based row, column and depth mapping, followed by rounding to their resized grid.

Native inference strictly authenticates the 8,940,355-byte checkpoint and source revision. PyTorch uses restricted `weights_only=True` loading with a scoped list of the named upstream layers and required standard types. The detector's stored mode is evaluation. Each 1010 × 1362 × 50 stack is resized to 505 × 681 × 48 and percentile-normalized with the authors' function across the whole field. A crop receives a single forward pass. Its exposure to the border of the crop differs from the author's full-field, overlapping-window reconstruction. Each head uses the threshold, peak prominence and separation stored in the checkpoint. Matching uses the authors' ten-voxel distance on the resized grid.

The center 96 × 96 × 48 volume contained zero 53BP1 and zero γH2AX annotations. Native inference returned zero 53BP1 and four γH2AX peaks. Two CPU threads measured 6.419 seconds for full-field preprocessing and 3.729 seconds for the forward pass. The initial Windows process hit paging error 1455 while loading a PyTorch dependency. Its receipt is preserved alongside the subsequent complete CPU receipt.

## Reproduce

Four disjoint quadrant-center regions were frozen in commit `b9ef4f4` before scoring. The model produced 5 53BP1 detections for 3 annotations, matching all 3 (F1 0.750). It produced 15 γH2AX detections for 27 annotations, with 13 matches (F1 0.619). In the fourth quadrant, 7 of 21 γH2AX foci matched. A single model load and 3.266 seconds of whole-field processing served all four crops. Forward times were 0.631, 0.605, 0.639 and 0.662 seconds in frozen order. These four volumes share an acquisition. [Membership and matching](DEEPFOCI_TRAINING_QUADRANTS_V1.json) · [Artifact identities](../src/radiation_edge_ai/hardware/deepfoci_screen.json).

Use the compatible PyTorch 2.7.0, NumPy 2.4.6, SciPy, tifffile, imagecodecs 2025.11.11, Pillow and scikit-image environment. These optional requirements are separate from the MNFinder TensorFlow environment. Install this repository into that environment. Assign an external release and output directory to `$d`, and its Python to `$py`.

```powershell
git clone --filter=blob:none --no-checkout https://github.com/tomasvicar/DeepFoci.git "$d/upstream"
git -C "$d/upstream" sparse-checkout set python/foci_detection_training python/utils
git -C "$d/upstream" checkout c22b752569e4ef582e32c9158a522aeae5b9234a
& $py -m radiation_edge_ai.deepfoci_public acquire "$d/channels"
& $py -m radiation_edge_ai.deepfoci_public $d "$d/channels" "$d/channels/labels.json" "$d/center"
& $py -m radiation_edge_ai.deepfoci_public $d "$d/channels" "$d/channels/labels.json" "$d/quadrants" --quadrants
```

Each output records native arrays, restricted-checkpoint and input identities, point coordinates, exact thresholds, timings and channel-specific projection overlays. One model load and one full-field preprocessing pass serve the four disjoint quadrant centers. Use a fresh output for each run.

The December 2 rank-five export reproduced both center-crop marker peak lists and passed the FP32 score tolerance. The pinned KL720 evaluator stopped at its initial model stage and named the first convolution output. Full placement, downstream deployment and independent biological validation remain open. [Operator inventory and bounded vendor screen](CANDIDATE_INVESTIGATIONS_20261202.md)
