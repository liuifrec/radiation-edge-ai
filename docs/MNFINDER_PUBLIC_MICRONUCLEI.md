# Public micronucleus and nuclear segmentation benchmark

Three released models processed the same central 320 × 320 regions of all 16 TIFFs in MNFinder v1.2.3's test directory. MNFinder Attention segmented 137 micronuclei against 142 annotated objects, and 202 primary nuclei against 203. The two mask counts give 67.82 micronuclei per 100 predicted primary nuclei against 69.95 by annotation. Parent-to-micronucleus assignment requires a separate model. These records support visual review and measurement of public examples. Their metadata support no dose-response estimate. [Study and data availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC12129451/) · [Tagged software and annotations](https://github.com/hatch-lab/mnfinder/tree/3b38ec991895b152e98af2b320ac5219edda1399).

| Model and endpoint | Annotated | Predicted | IoU ≥ 0.5 matches | Object F1 | Pixel Dice | Count MAE per field |
|---|---:|---:|---:|---:|---:|---:|
| MNFinder Attention, micronuclei | 142 | 137 | 99 | 0.710 | 0.591 | 3.56 |
| mnDINO v1, micronuclei | 142 | 116 | 93 | 0.721 | 0.665 | 2.13 |
| MNFinder Attention, primary nuclei | 203 | 202 | 190 | 0.938 | 0.967 | 1.19 |
| mnDINO v1, primary nuclei | 203 | 192 | 179 | 0.906 | 0.944 | 1.44 |
| StarDist versatile fluorescence, nuclei | 203 | 250 | 187 | 0.826 | 0.940 | 3.19 |

All three used the original pixel grid. We scored clipped objects, retained each visible reference identity and matched instances one-to-one. Object F1 and pixel Dice pool counts across fields. MAE weights fields equally. The reference-to-prediction scatterplot, field-level tables, native probability or instance arrays, orange reference and cyan prediction overlays (white overlap) are external outputs. An independent summary pass recalculates the field metrics from the saved masks and checks artifact digests. The previous three-region S-BIAD2809 demonstration has a different source and membership. Neither result establishes prospective source-independent performance. [mnDINO study materials](https://github.com/CaicedoLab/micronuclei-detection/tree/a11074f6397e1d81041299fa58f5dc95fa322a2a).

The December 2 instrumented run completed the KL720 IP evaluation. Its two fresh report copies agree that the CPU executes eight feature-map upsampling operations. The detailed layer table also assigns a reciprocal from the original Softmax to a mixed NPU/CPU path. The released classifier therefore fails the all-neural placement requirement. [Detailed decision, source files and replay commands](CANDIDATE_INVESTIGATIONS_20261202.md)

## Inputs and model identities

The pooled MNFinder count conceals two different field errors. The high-burden U2OS field had 44 annotated micronuclei and 32 predictions. The MCC13 s43, s45 and s47 crops had 0, 1 and 0 annotations against 7, 8 and 9 predictions. The s43 overlay shows small predictions along dim structures. Review individual fields together with the pooled ratio.

* The tagged MNFinder repository has 30 training, 3 validation and 16 test TIFFs. We enumerated only the test partition for inference. The 16 fields occupy two named test folders. Fifteen fields have exact matches in the original acquisition table. The unidentified `2023-05-31_misc/images/1.tif` retains null metadata. The publication describes 46 source images across its study. The versioned repository TIFF count is the benchmark denominator. This microscope data accompanied a study of chemically induced missegregation. The software license is MIT. The weight archive and microscopy files lack a separate redistribution grant among the inspected files, so acquisition reads from the authors and scientific artifacts stay local. [MNFinder release](https://github.com/hatch-lab/mnfinder/tree/3b38ec991895b152e98af2b320ac5219edda1399) · [Software license](https://github.com/hatch-lab/mnfinder/blob/3b38ec991895b152e98af2b320ac5219edda1399/LICENSE.py).
* MNFinder Attention has 31,902,183 parameters. Every weight loaded strictly into the released Attention U-Net. The two input channels are fourth-to-99th percentile-normalized DNA fluorescence and separately normalized Sobel magnitude. The three 128 × 128 softmax maps encode background, nucleus and micronucleus. The author classifier scans 96-pixel strides with padding, blends overlapping maps, applies argmax, reassigns small nuclei using the original 250-pixel area rule, and applies the opening and convex-hull operations. Four-connected host components provide object counts. The DistSegmenter parent-assignment model falls outside this experiment. [Classifier and model URL](https://github.com/hatch-lab/mnfinder/blob/3b38ec991895b152e98af2b320ac5219edda1399/src/mnfinder/classifiers.py).
* mnDINO uses the registered v1 PyTorch checkpoint and full-source-image min–max normalization, with the published stride, threshold and eight-connected component convention used in this platform's original reference. The authors also examined MNFinder data. This transfer comparison does not establish an unseen source. [Original benchmark](MNDINO_PUBLIC_DEMONSTRATION.md).
* StarDist 0.9.1 used the released `2D_versatile_fluo` network, 1,425,185 parameters, one fluorescence channel, 32 radial predictions and an object probability on a 2 × 2 grid. We used percentile 1/99.8 normalization, the archived thresholds and the native polygon/nonmaximum-suppression decoder. The authors trained the model on fluorescent nuclei from the 2018 Data Science Bowl. Individual original training filenames for the released model were not authenticated here. Its nuclear endpoint excludes micronucleus classification. Code is BSD-3-Clause. The downloaded ZIP contains weights/configuration/thresholds, with no separate licensing file. [Model and training description](https://github.com/stardist/stardist) · [Software license](https://github.com/stardist/stardist/blob/0.9.1/LICENSE.txt) · [Model release](https://github.com/stardist/stardist-models/releases/tag/v0.1).

## Timings

| Backend | Model load (s) | First crop (s) | Median of remaining 15 crops (s) |
|---|---:|---:|---:|
| MNFinder, TensorFlow 2.16.1 CPU | 13.912 | 321.987 | 2.422 |
| mnDINO, RTX 2070 Super CUDA | 745.267 | 31.970 | 0.508 |
| StarDist, TensorFlow 2.16.1 CPU | 249.261 | 5.750 | 0.307 |

The Windows host concurrently served other campaigns and experienced heavy memory pressure. These times include model-specific processing through masks. They exclude public input import, scoring, file output and overlay generation. Give the first crop and model load separately when comparing with a warmed batch.

## Reproduction

The policy in commit `e045448` specified the neural boundary and fidelity gates before prediction. Fixed NCHW opset 11 ONNX matched the original network on 786,432 probabilities across 16 first windows. Maximum absolute error was 0.000001196. All 262,144 pixel argmax decisions agreed. The graph is 127,631,007 bytes. The pinned KL720 checker and optimizer returned and the IP evaluator started. Its 240-second container budget expired with an empty evaluation log and no placement artifact (exit 124, 425.94 s host time including Docker startup). At that point the vendor stage remained unresolved. The completed December 2 evaluation above supersedes that placement uncertainty.

Use a fresh external directory and CPython 3.11, with the project installed from this source revision. The optional dependencies are in `scripts/analysis/mnfinder_requirements.txt`. The mnDINO command uses the separate CUDA environment from its original demonstration. Each output argument must name a new directory. Set `$data` to an external experiment location, `$py` to the TensorFlow environment's Python, `$mnPy` to the original mnDINO environment's Python and `$mnRoot` to its authenticated release directory.

```powershell
& $py -m pip install -r scripts/analysis/mnfinder_requirements.txt
& $py -m radiation_edge_ai.mnfinder_screen acquire $data
& $py -m radiation_edge_ai.mnfinder_screen prepare $data "$data/panel"
& $py -m radiation_edge_ai.mnfinder_screen native $data "$data/panel/panel.json" "$data/attention" --model mnfinder
& $mnPy -m radiation_edge_ai.mnfinder_screen native $data "$data/panel/panel.json" "$data/dino" --model mndino --mndino-root $mnRoot
& $py -m radiation_edge_ai.mnfinder_screen native $data "$data/panel/panel.json" "$data/star" --model stardist
& $py -m radiation_edge_ai.mnfinder_screen summarize "$data/panel/panel.json" "$data/comparison" "$data/attention" "$data/dino" "$data/star"
& $py -m radiation_edge_ai.mnfinder_screen export $data "$data/attention" "$data/onnx"
```

The immutable public membership fingerprint is `84ab1f52b3c5ee81e4fa1ec529b42c02334606831818f37b99aac3d98e52ee64`. It binds each original image and both annotation hashes, dimensions and crop coordinates. The generated experiment records environment, per-input timing, weight identities and prediction hashes. [Prospective engineering policy](MNFINDER_ENGINEERING_V1.json).

To replay the bounded vendor experiment on the archived, identity-checked graph, run `python scripts/analysis/screen_mndino_kl720.py <archived-onnx-directory> <new-external-directory> --mnfinder`. The accepted ONNX SHA256 is `620f3992612aa4cb3d90ad95ce146e62a8107d9ad682d68698b52b5f54b939ec`. The worker authenticates its existing parity receipt. A newly exported graph would first need its own identity check and authorization chain. The published catalogue carries the complete measured identities. [MNFinder catalogue record](../src/radiation_edge_ai/hardware/mnfinder_screen.json) · [StarDist catalogue record](../src/radiation_edge_ai/hardware/stardist_screen.json).

## Instrumented placement probe

The next probe preserves the authenticated graph, parity receipt, immutable vendor image, two-CPU and 3 GiB container settings. Its default worker budget remains 240 seconds. It adds stage timestamps, immediately written progress, a separate worker log, evaluator output, and observations of worker/child resident memory and available container memory. These diagnostics have offline process tests; the proprietary MNFinder placement run has **not** been repeated by this software change.

From the current source checkout on the configured Windows host, use the existing scientific interpreter. Docker Desktop must be running its Linux engine with the pinned toolchain image already present. No packages, models or images are downloaded by the probe.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $data = 'D:\radiation-edge-ai-data'
    $python = Join-Path $data 'envs\nasa39\Scripts\python.exe'
    $export = Join-Path $data 'scratch\mission_platform_v2\mnfinder\onnx-01'
    $out = Join-Path $data ('scratch\mnfinder_placement_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
    $env:PYTHONPATH = (Resolve-Path src).Path
    & $python -m radiation_edge_ai.mnfinder_placement $export $out --execute
    if ($LASTEXITCODE -notin @(0, 2, 3, 124)) {
        throw "Placement did not finish normally. Inspect $out\screen.json and container.log."
    }
    Get-Content -LiteralPath (Join-Path $out 'screen.json')
}
```

Omit `--execute` for a graph/receipt and command preflight without starting Docker. Use a new output directory for the subsequent execution. The probe mounts only this source package read-only into `/code/radiation_edge_ai`, preserving the container's own scientific dependencies, and runs the pinned `/workspace/miniconda/bin/python`; both the host and the vendor worker use standard-library-only orchestration compatible with the historical Python 3.7 runtime. The KL720 USB device is not accessed.

`screen.json` reports the execution disposition separately from placement support. Read it together with `probe.json`, `stages.jsonl`, `progress.json`, `resources.jsonl`, `worker.log` and `evaluation.log` when those stages were reached. Summed process RSS can count shared pages more than once; it is a diagnostic observation, not a device memory estimate. The container's final state, including Docker's OOM flag when available, is retained before the named container is removed. A timeout or missing placement evidence remains `unknown`, even if partial reports exist. Fresh partial compiler files are retained as diagnostics and do not authorize PTQ.

If the recorded progression justifies a longer independent experiment, pass, for example, `--timeout-seconds 900 --reason "Prior trace showed continued evaluator progress; see the previous receipt"` with another fresh output directory. This is an explicit resource-budget change recorded in that run; it does not change numerical gates or the disposition of the original 240-second experiment. A complete supported placement report is required before planning training-only calibration, PTQ or any physical deployment. A successful process exit alone cannot supply that evidence.
