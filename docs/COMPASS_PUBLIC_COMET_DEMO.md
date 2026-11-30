# COMPASS comet-assay research demonstration

The released COMPASS YOLO11x segmentation network supplies comet instances. The authors' host code estimates head and tail DNA content from the fluorescence profile and applies selection flags. The native workflow exports each detection, including rejected detections, so a treatment-dependent selection rule cannot improve the segmentation score by excluding difficult cells. The six fields have no curated quantitative tail-DNA values in the VIA table. Native percentage estimates are descriptive measurements.

## Materials and use

| Material | Identity and provenance |
| --- | --- |
| COMPASS implementation | Commit `ad406c77f9e42dc74e9622de1e7f9104d975e40c`. MIT software. [Authors' repository](https://github.com/rsinghlab/COMPASS/tree/ad406c77f9e42dc74e9622de1e7f9104d975e40c) |
| Default released checkpoint | `best_yolo11x_seg.pt`, 124,837,082 bytes, SHA256 `4792f1af1dfeeb038541790bfafc22fb0661c4c98765fce82774eda6b2a51dfd`. The `best/data.pkl` metadata declares AGPL-3.0, Ultralytics 8.3.226, a 960-pixel training size and the Non-Ghost and Ghost classes. The drive download stays private. [Authors' weights](https://drive.google.com/drive/folders/11R1PAq6_QYcVv7e1Ka_tNiX41VYs6YKQ) · [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/v8.3.226/LICENSE) |
| DeepComet data | Hong and colleagues, canine peripheral blood mononuclear cell fields, original annotation and image split. Record 6395303. The included LICENSE is CC BY-NC-SA 4.0. ZIP SHA256 `c071348cdf027bf0eaf433fb57d9cddeee1dc3272401649bdb3ff52f228a09a8`. [Data and license](https://zenodo.org/records/6395303) · [Original paper](https://doi.org/10.1038/s41598-020-75592-7) |
| Authors' evaluation | Training used DeepComet. The COMPASS authors report box mAP of 0.713 overall and mask mAP of 0.593 on the hard test subset. They separately evaluated 15 bat and painted turtle images. Their study's summaries have different denominators and definitions from the six-field screen. [COMPASS preprint](https://arxiv.org/html/2610.04680v1) · [Additional public field deposit](https://doi.org/10.5281/zenodo.20880511) |

## Reproduce on Windows

Run from the repository root with Git, Python 3.11, and uv installed. Source, downloaded weights, images, masks, captured tensors and figures belong on the external data drive. Each freeze or inference stage requires a fresh destination. The actual host used the authors' locked PyTorch 2.5.1+cu121 and Ultralytics 8.3.226 environment on CPU.

```powershell
$assets = 'D:\radiation-edge-ai-data\scratch\compass_public_demo'
$env:PYTHONPATH = (Resolve-Path .\src).Path
New-Item -ItemType Directory -Force $assets | Out-Null
git clone https://github.com/rsinghlab/COMPASS.git "$assets\COMPASS"
git -C "$assets\COMPASS" checkout --detach ad406c77f9e42dc74e9622de1e7f9104d975e40c
$env:UV_PROJECT_ENVIRONMENT = "$assets\venv"
uv sync --project "$assets\COMPASS" --frozen --python 3.11
$py = "$assets\venv\Scripts\python.exe"
$env:YOLO_CONFIG_DIR = "$assets\ultralytics-config"
New-Item -ItemType Directory -Force $env:YOLO_CONFIG_DIR | Out-Null
$env:YOLO_AUTOINSTALL = 'false'
& $py -m radiation_edge_ai.comet_demo acquire $assets
& $py -m radiation_edge_ai.comet_demo freeze $assets "$assets\membership.json"
& $py -m radiation_edge_ai.comet_demo native $assets "$assets\membership.json" "$assets\COMPASS" "$assets\native"
& $py -m radiation_edge_ai.comet_demo audit-units "$assets\native" "$assets\tail_dna_units"
uv pip install --python $py onnx==1.17.0 onnxruntime==1.20.1
& $py -m radiation_edge_ai.comet_onnx $assets "$assets\membership.json" "$assets\COMPASS" "$assets\native" "$assets\onnx"
```

## Measurements

| Frozen field | Difficulty | Expert instances | Detections | Mask matches | Foreground Dice |
| --- | --- | ---: | ---: | ---: | ---: |
| seq0757 | Normal | 13 | 14 | 11 | 0.7824 |
| seq0828 | Normal | 11 | 10 | 9 | 0.8715 |
| seq0818 | Normal | 11 | 11 | 9 | 0.8166 |
| CC072_H0_23 | Hard | 4 | 3 | 2 | 0.6643 |
| CN001_ACD_H100_47 | Hard | 3 | 6 | 3 | 0.5367 |
| CN004_ACD_H0_30 | Hard | 15 | 16 | 15 | 0.8879 |

Pooled instance F1 was 0.837607. Mean field Dice was 0.759919. On the Intel Core i9-10900K, the launcher requested four PyTorch threads before prediction and the completed receipt recorded eight. Model load took 13.609 s after imports. Median native predictor time was 1.836 s per field, including a 10.919 s first field. Median host time from image read through overlay and mask writes was 7.866 s per field. Windows reported a peak process working set of 2,408,378,368 bytes. The observed network input was FP32 NCHW `[1,3,704,960]`.

Three normal and three hard fields were selected by ascending SHA256 of filename within the authors' TEST_DATA partition before native inference. Training and test sources can overlap. Biological independence and radiation-dose response cannot be inferred from this sample. The 57 reference objects include ghosts, overlaps and border objects. All six images have 2,880 × 2,048 pixels. The VIA head circle and tail boundary are rasterized at this resolution. Circle radii in polyline annotations derive from the annotated head center and bottom landmarks. Keep the original annotations with the archive.

The adapter calls the upstream RGB reader-equivalent transforms, antialiased resize to 2,048 × 2,880, host mask-cropping patch, maximum dimension 960, confidence 0.2, NMS IoU 0.5, class-agnostic NMS, retina masks and enclosed-box filter. The inference model receives the predictor's actual tensor captured at its forward boundary. Mask matching uses descending mask IoU at 0.50 with one reference and one candidate per match. Whole-field Dice uses the unions of all masks. An overlap and a false detection can have different consequences for the two metrics. Overlays use cyan for annotation and magenta for prediction.

All six fields receive the upstream filename fallback baseline treatment for optional selection flags. The benchmark uses every retained predicted instance. Tail-DNA values, tail moments and other measurement columns come from the authors' head-finding and background correction. Read the exported selection and cutoff flags whenever interpreting individual cells.

In the upstream CSV and first native receipt, the field named `tail_dna_percent` holds a fraction between zero and one. The separate unit audit recomputed the fraction for all 60 detections from the tail and whole-comet integrated intensities. Median tail DNA was **12.8188%** (fraction 0.128188). The audit writes both units explicitly. The original failed environment-startup attempt and successful native readout occupy separate external folders.

Native receipts report per-field timings for preprocessing-through-artifact-writing and for the native predictor call. The latter includes preprocessing internal to Ultralytics, neural inference, mask postprocessing and first-call warmup. The ONNX comparison checks the decoded dense head and mask prototypes on the six captured network input tensors, before host NMS, masks and measurement. Its gate requires every finite FP32 element to satisfy `abs(ORT - torch) <= 0.0001 + 0.0001 * abs(torch)` with equal tensor shapes.

## Engineering decision

The static opset-11 export passed the ONNX structural checker. The 248,465,314-byte graph contains four MatMul, three Softmax and one ConvTranspose operation. Comparing ONNX Runtime 1.20.1 against native PyTorch failed the frozen tolerance on three of 3,160,080 detection-head scalars, one on seq0818 and two on CN001_ACD_H100_47. All 8,110,080 mask-prototype scalars passed. The original receipt retains the failed decision. The vendor IP, PTQ, NEF and physical stages remain untested. The packaged candidate card identifies the graph, receipts and six-field membership by SHA256. Each run keeps raw observations outside Git.

To inspect the individual exception coordinates using the existing graph, append `--replay-onnx "$assets\onnx"` to the ONNX command above and choose a fresh output directory. This reuses the exact graph and native inputs and writes the individual native values, ORT values and allowed absolute errors.

The exact-graph replay reproduced all three exceptions. With the released Ultralytics head setting `end2end=False`, the first four channels are center x, center y, width and height in network-input pixels. All exceptions occurred in channel 2, decoded box width. Class scores, mask coefficients and mask prototypes passed the elementwise gate.

| Field | Anchor index | Native width (px) | ORT width (px) | Absolute error (px) | Allowed (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| seq0818 | 9913 | 50.41186523 | 50.40625000 | 0.00561523 | 0.00514119 |
| CN001_ACD_H100_47 | 1370 | 29.40954590 | 29.41275024 | 0.00320435 | 0.00304095 |
| CN001_ACD_H100_47 | 1490 | 30.86889648 | 30.87258911 | 0.00369263 | 0.00318689 |

A targeted future experiment can compare the four box-distance distributions and the DFL decoding step on new engineering inputs to localize the earliest layer introducing this width error. [Pinned head implementation](https://github.com/ultralytics/ultralytics/blob/v8.3.226/ultralytics/nn/modules/head.py)

## Smaller alternatives

The published YOLO11x-seg checkpoint contains C3k2 bottlenecks, SPPF, C2PSA attention, a DFL box head and a prototype-mask head. The dense coefficients and mask prototypes must both survive graph conversion. The source model's size, attention blocks or an operator inventory alone cannot establish KL720 placement.

CometAnalyser supplies a MATLAB ResNet18-based segmentation path. Inspection of the v1.4 source ZIP (SHA256 `bc6a3b3721940070abdbe3cae9a6e5c1c28eb96163fe77d7c589de7881300191`) and the fluorescence sample archive confirmed a 3-clause BSD license text, 33 training fields, their masks and two separately named network files. The earlier fluorescence network is `Fluo_RN18_20220213T142115_preTrainedNetwork_0.94534.mat`. Its verified MATLAB 5.0 file is 61,264,563 bytes, SHA256 `12a1b7540e0cbc8cfaa375422cc826700b083fa9493480c2ca251e60f873e2e5`. The 2026 final model is a separate 115,461,785-byte file. Filename scores lack a verified independent evaluation denominator. MATLAB was absent on this host. The next test is an original-application reference run and export for the earlier ResNet18 model. [Original paper](https://doi.org/10.1016/j.csbj.2022.07.053) · [Release files](https://sourceforge.net/projects/cometanalyser/files/)

OpenComet provides a low-compute, host-side segmentation and intensity-profile baseline. It is a classical image-processing method. A smaller YOLO width variant would be a new trained candidate and would require comet-specific weights and its own biological screening. [OpenComet](https://cometbio.org/) · [COMPASS released backends](https://github.com/rsinghlab/COMPASS)
