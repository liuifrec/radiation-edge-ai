# COMPASS raw-head diagnosis and expanded public test

The released YOLO11x-seg weights, first six-field native receipt and three historical ONNX box-width exceptions remain frozen. The separately declared v2 boundary returns the P3/P4/P5 pre-DFL box and class logits, mask coefficients and mask prototypes. The host calls the released Ultralytics 8.3.226 head's own `_inference` method and its segmentation predictor. This retains the native grid anchors, strides, DFL weights, class transform, NMS and COMPASS mask-crop patch. [Original decision](COMPASS_PUBLIC_COMET_DEMO.md) · [Frozen v2 protocol](COMPASS_RAW_HEADS_V2.json) · [Upstream head](https://github.com/ultralytics/ultralytics/blob/v8.3.226/ultralytics/nn/modules/head.py)

The eight numerical witnesses were drawn from the original DeepComet **training** split, four from each difficulty stratum. Their input tensors were captured from the actual native forward. The public biological demonstration uses the next eight **test** fields per stratum after the original three. The 30 image SHA256 values across the original six, fresh engineering eight and fresh public sixteen were distinct. The latter sixteen contain 102 annotated instances. Source independence and quantitative tail-DNA accuracy require additional reference data. [Dataset and CC BY-NC-SA 4.0 license](https://zenodo.org/records/6395303)

The split names describe the deposited archive. The pretrained checkpoint identifies a private training YAML path, so complete image-level training membership for the released COMPASS network remains unverified. The image repository supplies instance contours and head landmarks. It provides neither per-cell tail-DNA assay reference values nor a calibrated radiation exposure/time series for this demonstration.

The full decoded graph and raw-head graph have separate identities and gate decisions. On each fresh engineering input the program checks every finite raw and decoded FP32 scalar with `abs(error) <= 0.0001 + 0.0001*abs(native)`. Native raw tensors must reproduce native decoded floats bitwise. Native segmentation postprocessing must reproduce the original ordered IDs and binary masks before it can compare the candidate. The candidate must retain the same counts, classes and binary masks. The raw tensors, decoded outputs, packed masks and per-output exception coordinates stay in the external evidence directory.

The supplementary arithmetic probe copies all 43 original ONNX decoder operators and their constants, stopping at the three raw feature levels and concatenated mask coefficients. It runs the original decoder on native raw tensors and on raw-graph ORT tensors. Its per-coordinate difference decomposition records the decoder change with inputs held fixed, upstream change with decoder held fixed, and the residual between split and original graph execution. Zero-logit synthetic controls gave widths of 120, 240 and 480 network-input pixels on the three strides and a class probability of 0.5.

## Expanded public segmentation demonstration

| Original DeepComet test stratum | Fields | Expert instances | Native detections | Matched at mask IoU ≥0.5 | Pooled instance F1 | Mean field foreground Dice | Mean absolute field count error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 8 | 55 | 60 | 49 | 0.8522 | 0.7886 | 0.8750 |
| Hard | 8 | 47 | 51 | 46 | 0.9388 | 0.8503 | 0.5000 |
| Combined | 16 | 102 | 111 | 95 | 0.8920 | 0.8195 | 0.6875 |

The 111 background-corrected intensity ratios had a median tail-DNA percentage of 20.3351%. Quantitative tail-DNA accuracy remains unmeasured. On this shared Windows CPU, the median predictor call took 1.7063 s per field and the median time from input read through evidence writing was 8.4125 s. The single model load took 147.35 s and the first predictor call, including cold startup, took 229.95 s. Peak process working set was 1,865,535,488 bytes. The original six-field biological result remains separately indexed.

The sixteen-field native receipt has SHA256 `f90bed3abbec2e73632d6d9b8f2945fde92216db942c393647869a76cdb3634a`. The independent intensity-unit audit has SHA256 `511ce1319a4e5ddb6f1016e85562d913b97f027b5f7a41c4fdf7386f9dce419a`.

## Fresh engineering readout

The revised boundary failed. Native raw tensors reproduced the original native decoded floats bitwise on 8/8 fields. Ordered class IDs and every binary mask pixel also matched on all 75 observed instances after applying the common host decoder to the candidate graph. The intermediate float tensors exceeded the declared tolerance.

| Raw graph output | Elements across eight fields | Outside tolerance | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| P3 box and class logits | 5,575,680 | 1,327 | 0.00124168 |
| P4 box and class logits | 1,393,920 | 159 | 0.00050354 |
| P5 box and class logits | 348,480 | 0 | 0.00008821 |
| Mask coefficients | 3,548,160 | 0 | 0.00011182 |
| Mask prototypes | 10,813,440 | 0 | 0.00019288 |

Three of the 4,213,440 decoded detection-head scalars exceeded tolerance with either the original graph or the common host decoder. All three were box widths on the stride-8 grid. The mask prototypes passed on all eight fields.

| Fresh training field | Anchor | Native width (input pixels) | Common-host ORT width | Absolute difference | Allowed |
| --- | ---: | ---: | ---: | ---: | ---: |
| seq1039 | 4571 | 92.306519 | 92.315956 | 0.009438 | 0.009331 |
| seq1039 | 8364 | 54.185669 | 54.179688 | 0.005981 | 0.005519 |
| CC071_H0_39 | 7598 | 62.588287 | 62.596222 | 0.007935 | 0.006359 |

Replaying the 43 original decoder nodes on native raw tensors produced zero exceptions across 4,213,440 detection scalars. With the ONNX decoder held fixed, substituting ORT raw tensors reproduced the same three exceptions. Reassembling the graph reproduced all 4,213,440 values from the original ONNX path exactly. The signed upstream contributions at those three coordinates were +0.00946045, −0.00598145 and +0.00796509 pixels. The decoder-only contributions were 0, 0 and −0.00003052 pixels. Every raw-logit exception was in a box-distance channel. Left/right bins accounted for 1,257 of the 1,486 exceptions. These data locate the substantive width discrepancy upstream of DFL decoding at or before the raw P3 logits. The exact causal backbone or box-head convolution remains unknown. The original-decoder replay receipt has SHA256 `08fef29094c2b58d8ca0beee86c91941212d046cf35dd82b7918dcafee275186`. The linked summary and independent raw-channel audit has SHA256 `d0c181896da88e68d33da6fc3d46edabbca8dab9f09e409eab80bf8f88da8d48`.

The original six-field receipt and its three box-width exceptions retain their separate decision. The revised raw-head graph is 248,188,827 bytes, SHA256 `6b36ad0816ef44373e636fa67ae0025cc7b553bc7129a4b5a8540cec058a577c`. The eight-field gate receipt SHA256 is `400944b41fc44de628faa1bb5e6b1c02dca9c0672de0e00a4e3b71e1859f5803`. The receipt's `torch_threads` field records the initial request of four threads. The public native process observed eight after the predictor selected its CPU runtime. The independently verified wheel and decoder-source identities are in the catalogue's raw-head runtime receipt.

On December 2, the native P3 neck feature from the existing `seq1039` training witness was fed through the untouched raw graph's box-head suffix. This removed all 203 original out-of-tolerance P3 box logits on that field. The full failed graph and its eight-field numerical decision remain archived. [Layer-boundary substitution and its limits](CANDIDATE_INVESTIGATIONS_20261202.md)

### KL720 resource screen

The raw graph contains 62,004,422 FP32 initializer elements, 2,027,520 input elements and 2,709,960 output elements. Their unaligned one-copy total would occupy 66,741,902 bytes at INT8 or 133,483,804 bytes at INT16. The largest observed native module output came from the first convolution and contained 16,220,160 elements (`1×96×352×480`). A compiler may tile or reuse this buffer. These scenarios exclude workspace, alignment, firmware, queue multiplicity and compiler-specific compression. Kneron documents separate model, work and USB allocations. Its general KL720 guidance quotes approximately 70–75 MB. Compiled placement and device peak memory remain unmeasured. The raw graph retains four MatMul and two Softmax operations. The failed numerical gate blocks IP evaluation, PTQ and hardware execution. [Vendor DDR allocation](https://doc.kneron.com/docs/plus_python/feature_guide/chapter/device_ddr_management/) · [KL720 support note](https://www.kneron.com/forum/discussion/538/voice-inference-with-kl720) · [Hardware operator conditions](https://doc.kneron.com/docs/toolchain/appendix/operators/)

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

Instantiating and fusing a two-class YOLO11n-seg architecture with the pinned Ultralytics release yielded 2,834,958 parameter elements. Dense parameter storage would be 2,834,958 bytes at INT8 or 5,669,916 bytes at INT16 before working memory, I/O and compiler packing. The nano graph still contains attention and transposed convolution. This is an untrained capacity comparator. A trained comet checkpoint and a separate public training/evaluation protocol are prerequisites for any accuracy claim. The capacity receipt has SHA256 `d3d13b700ea316af71599838b94fdc810e26aaaedcffa236f3234727db542298`.
