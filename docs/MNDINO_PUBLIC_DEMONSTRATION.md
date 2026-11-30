# mnDINO public micronucleus demonstration

The released mnDINO model predicts micronucleus and primary-nucleus masks from one DNA-stained plane. The demonstration measures micronuclei per 100 visible primary nuclei and checks segmentation against the original authors' masks. A cell-level fraction with micronuclei would also require parent-cell assignments. [Author implementation](https://github.com/CaicedoLab/micronuclei-detection/tree/a11074f6397e1d81041299fa58f5dc95fa322a2a) · [Original paper](https://doi.org/10.64898/2026.03.09.710648)

## Releases and panel

| Item | Identity |
|---|---|
| Native model and license | mnDINO v1, MIT, 173,526,506-byte PyTorch checkpoint. SHA256 `cefd08c6a5dfcc636d8c2ff888ec0dd6ddcc9127295b05e9b2aa8c8be0cb6a7d`. [Released checkpoint](https://huggingface.co/CaicedoLab/mnDINO/tree/ae6385d9384bc4a607ee4c1e2e2af3a8581475cb) |
| Network construction | MIT mnDINO source `a11074f6397e1d81041299fa58f5dc95fa322a2a`. The authors call the upstream DINOv2 ViT-S/14 with four registers via a moving GitHub reference. The experiment resolves that dependency to Apache-2.0 commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`. The offline constructor strictly loads the complete released state dictionary. [Backbone](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) |
| Public data | BioImage Archive S-BIAD2809, CC0, 232 images with 5,685 annotated micronuclei across the deposit. Archive SHA256 `f3f37206540771db5e7896bc5882d388167958c35a8a7901baff87b0bfb69e41`. [Study and license](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2809) |
| Source partitions | The archive has 121 training, 47 validation and 64 test images. Only original test-directory fields enter this demonstration. The previously decoded platform training image came from the same deposit and has a different field identity. |
| Membership | Lexicographically first test TIFF in each of three filename families, with the center 320 × 320 pixels retained. File identities, both mask hashes, source metadata, criteria and region rule are in the generated `membership.json`. Cross-platform SHA256 over its canonical JSON is `b21a0919fceb300e8f9c00eee653ef599d64a06c6aacf41c06dcb6a4c82999e3`. |

The U2OS BBBC039 field is `IXMtest_A09_s1_w1CE70AD49-290D-4312-82E6-CDC717F32637.tif`, the U2OS MNFinder field is `2022-10-14_U2OS-4.tif`, and the HeLa mnDINO data 01 field is `20X_c0-DAPI_A1_Tile-130.tif`. These three regions provide a bounded software demonstration on previously published material. Biological replicates, corresponding irradiation doses and experiment-level effects cannot be inferred from these crops.

The authors' Figure 3 notebook reports precision/recall of 0.74/0.62 on BBBC039, 0.89/0.92 on mnDINO data 01, 0.83/0.88 on data 02, and 0.77/0.75 on MNFinder data. These are original-domain results with the authors' scoring and full study panels. [Authors' Figure 3 notebook](https://github.com/CaicedoLab/micronuclei-detection/blob/a11074f6397e1d81041299fa58f5dc95fa322a2a/figures/figure3.ipynb)

## Measured native results

| Region | MN predicted / reference | Matched MN | MN F1 | Nuclear count predicted / reference | MN per 100 nuclei predicted / reference | False MN per 100 reference nuclei | Native seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| BBBC039 U2OS | 2 / 2 | 1 | 0.500 | 39 / 37 | 5.13 / 5.41 | 2.70 | 22.733 |
| MNFinder U2OS | 30 / 39 | 23 | 0.667 | 39 / 45 | 76.92 / 86.67 | 15.56 | 0.498 |
| mnDINO data 01 HeLa | 2 / 1 | 1 | 0.667 | 29 / 29 | 6.90 / 3.45 | 3.45 | 0.501 |

Across the three regions, 25 MN matched, 9 predictions were unmatched and 17 annotations were missed. The pooled MN F1 was 0.658. The BBBC039 crop illustrates why counts alone are insufficient. Although both counts were two, the model missed one annotated MN and added another object. Nuclear-mask Dice ranged from 0.917 to 0.971. The absolute error in MN per 100 nuclei averaged 4.49 across the three regions.

The RTX 2070 Super run used PyTorch 2.7.0+cu128, torchvision 0.22.0+cu128, NumPy 2.4.6, SciPy 1.17.1, scikit-image 0.26.0 and wandb 0.24.2. Cold model construction and loading took 165.530 seconds on this Windows host, including upstream dependency imports and source verification. The table measures synchronized author prediction per region, including creation of host vote maps. The first field includes cold framework initialization. Peak PyTorch-allocated CUDA memory was 522,026,496 bytes. The original native receipt SHA256 is `322aebc3d0f3dbeed39c411b1994834354d4525aa25c3b0c3eca0bb14d6808ff`.

## Reproduce

Use a separate Python environment with PyTorch, torchvision, NumPy, pandas, scikit-image, SciPy, Pillow, tifffile, tqdm, wandb, ONNX and ONNX Runtime. Git is required to retrieve and verify both authors' code revisions. Install Radiation Edge AI in that environment with `python -m pip install -e .`. Run from the repository root, using a new external directory for each result.

```powershell
$data = 'D:\radiation-edge-ai-data\scratch\mndino-public-reproduction'
python -B -m radiation_edge_ai.mndino_demo acquire $data
python -B -m radiation_edge_ai.mndino_demo prepare "$data/annotated_mn_datasets.tar.gz" "$data/panel"
python -B -m radiation_edge_ai.mndino_demo native $data "$data/panel/membership.json" "$data/native" --device cuda
python -B -m radiation_edge_ai.mndino_demo export $data "$data/native" "$data/onnx" --device cuda
python -B -m radiation_edge_ai.mndino_demo export $data "$data/native" "$data/fixed-position" --fixed-position --device cuda
```

The native command accepts `--device cpu` on a CPU-only workstation. Normalize against the minimum and maximum of each full original image before selecting the fixed region. At scale 1, the author's prediction function scans nine 256 × 256 windows per region with step 32 and batches of four. It replicates the DNA plane into three channels, thresholds each upsampled logit at zero, averages overlapping binary votes, then applies a strict majority of more than 0.5.

The analysis retains supplied nuclear instance labels when available and counts 8-connected regions in binary masks. Objects clipped by the region are included in both counts. Matches are one-to-one at IoU ≥ 0.5. Empty per-head F1 and Dice have undefined denominators and are recorded as null. The model and reference use their own nuclear counts for their respective burden rates. False-positive burden uses the annotated nuclear count. These rules differ from the paper's author overlap measure with a threshold of 0.1.

Each overlay shows micronuclei on the left and primary nuclei on the right. Orange outlines are reference masks, cyan outlines are predictions, and white outlines are exact boundary overlaps. The display applies a square-root stretch to normalized DNA intensity. The native measurements use the unmodified normalized values.

## Conversion evidence

The original opset-13 export failed on PyTorch's `aten::_upsample_bicubic2d_aa` during positional interpolation. For the fixed 256 × 256 input the released network always invokes the encoder at 448 × 448 and generates the same 32 × 32 positional grid. The second export computes that exact table using the released backbone and checkpoint and stores it in the graph. PyTorch's scaled-dot-product attention exporter requires opset 14 or later. The exported input and output shapes are `[1,3,256,256]` and `[1,2,128,128]`.

On the upper-left native window of each of the three predefined regions, ONNX Runtime CPU and the original, unmodified PyTorch CUDA graph agreed within the predeclared absolute and relative tolerances of 0.0001. The largest absolute differences were 0.000315, 0.000395 and 0.000265 logits. All 98,304 component signs agreed. This comparison covers three neural windows. The host's nine-window majority maps belong to the native benchmark. The 150,916,931-byte opset-14 graph SHA256 is `1a654828c886552d1ae3e0869b92ec491c7112589a715398721ad65f1898e27b`. ONNX Runtime was 1.29.0 and ONNX was 1.22.0. Both the original export failure and the fixed-position parity receipt are registered in the model catalogue.

The KL720 screening command used the pinned Kneron 0.33.1 image, with 2 CPUs, 3 GiB and a 240-second container budget. Its ONNX 1.7.0 checker rejected the first Resize's empty optional input. The run returned exit code 1 after 218.609 seconds including Docker startup. A separate pinned-checker inventory found 76 rejections across 1,049 nodes. Both Resize nodes accept named empty float vectors for ROI and scales. The other failures involve 26 Reshape nodes carrying `allowzero`, 12 Split nodes with a second input, and 36 Squeeze nodes with a second input. KL720 graph placement, memory fit, BIE fidelity and device timing remain undetermined. No checkpoint or graph was tuned using these three public test fields.

```powershell
python scripts/analysis/screen_mndino_kl720.py "$data/fixed-position" "$data/vendor"
python scripts/analysis/screen_mndino_kl720.py "$data/fixed-position" "$data/schema" --schema-only
python scripts/analysis/screen_mndino_kl720.py "$data/fixed-position" "$data/resize" --resize-parity
```

An isolated ONNX Runtime replay with uniquely numbered input pixels checked both Resize geometries and attribute sets. Explicit empty ROI and scales reproduced all 602,112 input-resize values and 1,572,864 decoder-resize values exactly. The 74 schema failures in other operators persist. A future port would need an explicit legacy-schema transformation and another native parity readout before optimizer and placement testing. The inventory leaves attention partitioning and hardware memory requirements open.

## Alternative candidates

MNFinder supplies a 128 × 128 attention U-Net, original training and test images, and paired human annotations. A standalone classification head is a smaller *input-geometry* alternative. Its size and KL720 feasibility require measurement. The full published MNFinder assay also uses instance classification and postprocessing for parent-cell association. A KL720 screen should identify the particular released submodel and the exact host stages. [Author release and model choices](https://github.com/hatch-lab/mnfinder) · [Original evaluation](https://elifesciences.org/articles/101579)

MicronuclAI scores the number of micronuclei associated with each supplied primary-nucleus crop. It offers a distinct endpoint and requires a compatible upstream cellular or nuclear mask and count labels. Its publication selected EfficientNetV2-S. A first reproducible comparison should retain the authors' test split and parent-cell supervision. [Author implementation](https://github.com/SchapiroLabor/micronuclAI) · [Original paper and data](https://www.nature.com/articles/s42003-025-07796-4)
