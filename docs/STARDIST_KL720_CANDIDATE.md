# StarDist 2D versatile fluorescence on 320 × 320 nuclear fields

The released network predicts a probability and 32 distances on a 160 × 160 grid for each grayscale field. The host applies StarDist 0.9.1's thresholds, sparse nonmaximum suppression and polygon rasterization. Nuclear counts and mean area are reported in objects per field and pixels² per object. The model has no output for micronucleus classification. [Released model](https://github.com/stardist/stardist-models/releases/tag/v0.1) · [Native endpoints and annotations](MNFINDER_PUBLIC_MICRONUCLEI.md)

The protocol froze the readout and stage-specific acceptance criteria at `18ec947` before opening new results. The readout contains all 16 central 320 × 320 regions from the registered MNFinder v1.2.3 test set. The StarDist archive, config, weights, thresholds, test membership, prior native masks and derived input arrays are authenticated. Each new report binds both returned heads, source metadata and the paired instance masks. [Engineering protocol](STARDIST_ENGINEERING_V1.json) · [Model and artifact identities](../src/radiation_edge_ai/hardware/stardist_screen.json)

| Fixed FP32 ONNX vs native | Observed on 16 fields |
| --- | ---: |
| Maximum absolute object-probability error, 409,600 values | 0.000001371 |
| Maximum absolute ray error, 13,107,200 values | 0.00006104 pixels |
| Complete nuclear instances recovered at IoU ≥ 0.5 | 250 / 250 |
| Changed label pixels across 1,638,400 | 1 |
| Minimum foreground Dice across fields | 0.9999543 |
| Maximum relative change in field mean nuclear area | 0.00009135 |

The reconstructed native masks reproduced every archived label pixel. The ONNX model returned the original count in each field. Against the public annotations, 187 of the 250 predicted nuclear instances matched 203 annotated nuclei at IoU ≥ 0.5. Original StarDist training includes Data Science Bowl imagery, with exact training membership unverified here. Weight redistribution terms were unavailable in the inspected archive. [Native scientific comparison and overlap notes](MNFINDER_PUBLIC_MICRONUCLEI.md)

The vendor-optimized graph passed the same 16-field checks with the same maximum errors. The compiler then assigned 18 operations to CPU across three nearest-neighbor expansion blocks (nine reshapes, six tiles, three transposes). Its estimated 23.1695 FPS includes a graph with those assignments. The automated partition classifier returned unknown on the vendor’s combined list. The fresh report identifies every CPU operator by name and type. [Fixed replication protocol and original placement evidence](STARDIST_FIXED_REPEAT_V1.md)

The alternative frozen at `e5c7c59` implements each 2× expansion with a constant all-one grouped transposed convolution. At all three registered feature shapes the original block and its replacement matched direct pixel repetition bitwise on 1,433,600 test values. On the full 16-field readout, every probability, every radial distance and every nuclear label reproduced the original ONNX outputs bitwise.

## Reproduce the two FP32 stages

Run on the configured Windows host from the source checkout. The first command requires the existing TensorFlow/StarDist CPU environment, including the historical setuptools compatibility directory when needed. Supply a fresh output directory for each run. The original graph and parity report used by the pinned vendor experiment are identified in the catalogue.

```powershell
$root = 'D:\radiation-edge-ai-data\scratch\mission_platform_v2\mnfinder'
$campaign = 'D:\radiation-edge-ai-data\scratch\installed_kl720_campaign_20261202_r01'
$py = "$root\env\Scripts\python.exe"
$env:PYTHONPATH = (Resolve-Path .\src).Path + ';' + "$root\star-deps"
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
& $py -B -u scripts/analysis/check_stardist_kl720.py $root "$campaign\stardist_fp32_repeat"
& $py -B -u scripts/analysis/screen_stardist_kl720.py optimize "$campaign\stardist_fp32_01" "$campaign\stardist_opt_repeat"
$optimized = "$campaign\stardist_opt_repeat\optimized.onnx"
$expected = (Get-Content -Raw "$campaign\stardist_opt_repeat\screen.json" | ConvertFrom-Json).artifacts.'optimized.onnx'
& $py -B -u scripts/analysis/check_stardist_kl720.py $root "$campaign\stardist_optimized_parity_repeat" --optimized $optimized --optimized-sha256 $expected
```

Only a complete optimized FP32 pass is eligible for the separate placement command. Both vendor phases use the pinned v0.33.1 image and allow two CPUs, 3 GiB of container memory and 240 seconds inside the container. The host checks the preceding evidence before launch.

```powershell
& $py -B -u scripts/analysis/screen_stardist_kl720.py place "$campaign\stardist_opt_repeat" "$campaign\stardist_place_repeat" --optimized-parity "$campaign\stardist_optimized_parity_repeat\parity.json"
```

The calibration plan reserves 14 original training TIFFs from five RPE1 acquisition folders. Both test acquisition folders and all validation images are excluded. Two training images share an acquisition folder with one unused validation image. Retain source and file membership for any future quantization run. The public test set supplies engineering characterization and is excluded from calibration and tuning.

## Reproduce the fixed-repeat candidate

Use the same `$py`, `$root`, `$campaign` and `PYTHONPATH` as above. The comparison reads the authenticated initial neural heads, normalized inputs and masks. Each new output path must be unused. The optimizer expects the registered fixed-repeat graph and its original comparison receipt in the measured `stardist_repeat_01` directory.

```powershell
& $py -B -u scripts/analysis/stardist_fixed_repeat.py $root "$campaign\stardist_fp32_01" "$campaign\stardist_repeat_proof_new"
& $py -B -u scripts/analysis/screen_stardist_kl720.py optimize "$campaign\stardist_repeat_01" "$campaign\stardist_repeat_opt_new"
$repeatGraph = "$campaign\stardist_repeat_opt_new\optimized.onnx"
$repeatHash = (Get-Content -Raw "$campaign\stardist_repeat_opt_new\screen.json" | ConvertFrom-Json).artifacts.'optimized.onnx'
& $py -B -u scripts/analysis/stardist_fixed_repeat.py $root "$campaign\stardist_fp32_01" "$campaign\stardist_repeat_parity_new" --optimized $repeatGraph --optimized-sha256 $repeatHash
& $py -B -u scripts/analysis/screen_stardist_kl720.py place "$campaign\stardist_repeat_opt_new" "$campaign\stardist_repeat_place_new" --optimized-parity "$campaign\stardist_repeat_parity_new\parity.json"
```
