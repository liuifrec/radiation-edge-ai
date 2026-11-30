# COMPASS raw-head diagnosis and expanded public test

The released YOLO11x-seg weights, first six-field native receipt and three historical ONNX box-width exceptions remain frozen. The separately declared v2 boundary returns the P3/P4/P5 pre-DFL box and class logits, mask coefficients and mask prototypes. The host calls the released Ultralytics 8.3.226 head's own `_inference` method and its segmentation predictor. This retains the native grid anchors, strides, DFL weights, class transform, NMS and COMPASS mask-crop patch. [Original decision](COMPASS_PUBLIC_COMET_DEMO.md) · [Frozen v2 protocol](COMPASS_RAW_HEADS_V2.json) · [Upstream head](https://github.com/ultralytics/ultralytics/blob/v8.3.226/ultralytics/nn/modules/head.py)

The eight numerical witnesses were drawn from the original DeepComet **training** split, four from each difficulty stratum. Their input tensors were captured from the actual native forward. The public biological demonstration uses the next eight **test** fields per stratum after the original three. The 30 image SHA256 values across the original six, fresh engineering eight and fresh public sixteen were distinct. The latter sixteen contain 102 annotated instances. Source independence and quantitative tail-DNA accuracy require additional reference data. [Dataset and CC BY-NC-SA 4.0 license](https://zenodo.org/records/6395303)

The split names describe the deposited archive. The pretrained checkpoint identifies a private training YAML path, so complete image-level training membership for the released COMPASS network remains unverified. The image repository supplies instance contours and head landmarks. It provides neither per-cell tail-DNA assay reference values nor a calibrated radiation exposure/time series for this demonstration.

The full decoded graph and raw-head graph have separate identities and gate decisions. On each fresh engineering input the program checks every finite raw and decoded FP32 scalar with `abs(error) <= 0.0001 + 0.0001*abs(native)`. Native raw tensors must reproduce native decoded floats bitwise. Native segmentation postprocessing must reproduce the original ordered IDs and binary masks before it can compare the candidate. The candidate must retain the same counts, classes and binary masks. The raw tensors, decoded outputs, packed masks and per-output exception coordinates stay in the external evidence directory.

The supplementary arithmetic probe copies all 43 original ONNX decoder operators and their constants, stopping at the three raw feature levels and concatenated mask coefficients. It runs the original decoder on native raw tensors and on raw-graph ORT tensors. Its per-coordinate difference decomposition records the decoder change with inputs held fixed, upstream change with decoder held fixed, and the residual between split and original graph execution. Zero-logit synthetic controls gave widths of 120, 240 and 480 network-input pixels on the three strides and a class probability of 0.5.

## Reproduce

Use the previously authenticated COMPASS asset directory containing the released checkpoint, untouched source checkout, original failed ONNX and scalar-audit receipt. The v2 output directory must be fresh. The publication figure uses the first frozen field in each public stratum. It and the data-derived overlays belong on the external drive.

```powershell
$assets = 'D:\radiation-edge-ai-data\scratch\platform_research_20261130_v1\comet'
$run = 'D:\radiation-edge-ai-data\scratch\mission_platform_v2\comet-reproduction'
$py = "$assets\venv\Scripts\python.exe"
$env:PYTHONPATH = (Resolve-Path .\src).Path
$policy = (Resolve-Path .\docs\COMPASS_RAW_HEADS_V2.json).Path
$env:YOLO_CONFIG_DIR = "$run\ultralytics"
$env:YOLO_AUTOINSTALL = 'false'
New-Item -ItemType Directory -Force $env:YOLO_CONFIG_DIR | Out-Null
& $py -m radiation_edge_ai.comet_demo freeze $assets "$run\engineering-v2.json" --cohort engineering-v2
& $py -m radiation_edge_ai.comet_demo freeze $assets "$run\public-test-v2.json" --cohort public-test-v2
& $py -m radiation_edge_ai.comet_demo native $assets "$run\public-test-v2.json" "$assets\COMPASS" "$run\public_native" --cohort public-test-v2
& $py -m radiation_edge_ai.comet_demo audit-units "$run\public_native" "$run\public_units"
& $py -m radiation_edge_ai.comet_public_figure "$run\public-test-v2.json" "$run\public_native" "$run\public_figure"
& $py -m radiation_edge_ai.comet_heads $assets $policy "$run\engineering-v2.json" "$run\raw_head_run"
& $py -m radiation_edge_ai.comet_decoder_probe "$assets\onnx_v1\compass_yolo11x_seg.onnx" "$run\raw_head_run" "$run\decoder_probe"
& $py scripts/analysis/screen_comet_capacity.py "$assets\Fluo_RN18_20220213T142115_preTrainedNetwork_0.94534.mat" "$run\lighter_capacity.json"
& $py scripts/analysis/report_comet_screen.py $run "$run\screen_summary.json"
```

The numerical command returns exit code 2 for a completed failed gate. The separate diagnostic command accepts the sealed readout and preserves the original graph and both qualification receipts.

## Smaller comet model

The 61,264,563-byte CometAnalyser fluorescence checkpoint was inspected locally. Its SHA256 is `12a1b7540e0cbc8cfaa375422cc826700b083fa9493480c2ca251e60f873e2e5`. The MATLAB v5 container holds an MCOS `DAGNetwork` variable named `net`, with an 82,678,600-byte serialized workspace containing ResNet-stage, ASPP and pixel-classification identifiers. The local SciPy reader returns an opaque MATLAB object. Native reference inference and an export from a supported MATLAB release are outstanding. The 33 fields in the authors' training folder supply source-domain examples. [Original publication](https://doi.org/10.1016/j.csbj.2022.07.053) · [Released model and software](https://sourceforge.net/projects/cometanalyser/files/)
