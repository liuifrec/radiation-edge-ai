# StarDist 2D versatile fluorescence on 320 × 320 nuclear fields

**Status on December 15, 2026.** V5, V6 and V7 failed the unchanged training-only numerical screen. V7 missed both the relative count-error and instance F1 limits. The four qualified routes remain unchanged. [Training results, precision trials and proposed decoder checks](KL720_SUCCESSIVE_RUNS_20261215.md#stardist-qualification)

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

The fixed-repeat vendor optimizer preserved all 13,516,800 ancestor head values and all instance labels. Its fresh whole-graph IP report returned **zero CPU nodes**, with an estimate of 73.9706 frames/s. Physical timing requires a working qualified NEF and device measurements. [Fixed-repeat graph and placement identities](../src/radiation_edge_ai/hardware/stardist_screen.json)

### Calibration split correction

The original Git tree identified 14 training TIFFs in five RPE1 acquisition folders distinct from the two test folders. Each file had a distinct Git blob and SHA256. Independent decoding found that training `2022-05-26_RPE1/images/1.tif` and test `2023-05-31_misc/images/1.tif` contain the same complete 768 × 869 uint16 image. Their 320 × 320 crops and staged tensors were identical. The first generated BIE, `07fd8300296c3a8da1efe4d407b4c5b8006073928d0be5902abefd1999dfc737`, is disqualified and has no readout.

The corrected candidate removes that entire training acquisition, including its second field. All 12 remaining training fields and all 16 original engineering fields have distinct full-image pixels, crop pixels, normalized tensors and file identities. A separate decoder verified all 28. The loader binds the source, the staged arrays and the readout order to the split audit. The numerical and instance criteria remain those frozen before any BIE results. [Revised split protocol](STARDIST_CALIBRATION_V2.json) · [Decoded-pixel audit](../scripts/analysis/audit_stardist_splits.py)

### Default INT8 simulation

The clean 6,403,660-byte BIE returned both ordered heads on all 16 fields. Kneron's quantization report records INT8 input, output, weights, datapath and CPU precision. The native StarDist decoder produced 260 simulated instances against 250 native instances, with 243 one-to-one matches at IoU ≥ 0.5. The pooled count difference was 4% (limit 2%) and F1 was 0.95294 (minimum 0.98). One field met every field criterion. An independent implementation reproduced the field metrics and pooled results from the returned arrays and archived native masks. The failed BIE gate stops NEF compilation and physical qualification for this candidate. [Score, inputs and model identities](../src/radiation_edge_ai/hardware/stardist_screen.json)

| Per-field fidelity check | Worst across 16 fields | Frozen limit | Fields outside limit |
| --- | ---: | ---: | ---: |
| Mean absolute probability error | 0.01865 | ≤0.02 | 0 |
| Maximum absolute probability error | 0.64999 | ≤0.20 | 14 |
| Mean absolute ray error | 0.90551 px | ≤0.50 px | 5 |
| 95th percentile absolute ray error | 4.75068 px | ≤2.00 px | 5 |
| Absolute instance count error | 2 | ≤1 | 2 |
| Foreground Dice | 0.79028 | ≥0.95 | 15 |
| Relative change in mean nucleus area | 37.77% | ≤5% | 15 |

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

### Verify the clean calibration and read the BIE

The measured source cache is `$campaign\stardist_training_sources_01`. Its `source.json` records the pinned upstream raw URL, Git blob ID and SHA256 for every original training TIFF. The separate prior `stardist_ptq_inputs_01` directory is used only to audit the original contaminated split. The following commands create fresh output paths. Calibration uses the independently audited 12 training fields.

```powershell
& $py -B scripts/analysis/audit_stardist_splits.py $root "$campaign\stardist_training_sources_01" "$campaign\stardist_fp32_01" "$campaign\stardist_ptq_inputs_01" "$campaign\split_audit_repeat.json"
& $py -B scripts/analysis/stardist_bie.py prepare "$campaign\stardist_repeat_place_01" "$campaign\stardist_training_sources_01" "$campaign\stardist_fp32_01" "$campaign\split_audit_repeat.json" "$campaign\stardist_clean_inputs_new"
& $py -B scripts/analysis/stardist_bie.py quantize "$campaign\stardist_repeat_place_01" "$campaign\stardist_repeat_opt_01" "$campaign\stardist_clean_inputs_new" "$campaign\stardist_clean_bie_new"
& $py -B scripts/analysis/stardist_bie.py readout "$campaign\stardist_clean_bie_new" "$campaign\stardist_clean_inputs_new" "$campaign\stardist_clean_readout_new"
& $py -B scripts/analysis/stardist_bie.py score $root "$campaign\stardist_fp32_01" "$campaign\stardist_clean_bie_new" "$campaign\stardist_clean_inputs_new" "$campaign\stardist_clean_readout_new" "$campaign\stardist_clean_score_new.json"
```

To resume a partial `readout`, repeat the same command and add `--resume`. For scheduled segments, use a zero-based half-open interval such as `--start 0 --stop 4` followed by `--resume --start 4 --stop 16`. Each completed field binds its input, BIE, two floating-point heads and raw outputs. An interrupted field keeps its attempt directory. The scorer requires all 16 fields and checks the actual vendor-reported precision and BIE file identity.

### Reproduce the training-only precision diagnostic

On the 12 training fields, projecting the input to its INT8 codebook, projecting the two FP32 heads to their output codebooks, and applying both projections each passed the four frozen raw-head limits on every field. Their worst probability errors were 0.04065, 0.00391 and 0.04073, respectively. The actual clean BIE exceeded the peak probability limit on six training fields, across all four acquisition groups, reaching 0.60750. The largest training-field input clipping fraction was zero. These results locate an error beyond the modeled external boundaries. They provide no basis for widening either external representation alone. [Training diagnostic and native quantization descriptors](../src/radiation_edge_ai/hardware/stardist_screen.json)

The training simulator reads the same byte-verified BIE and issues 12 separate inference calls on the calibration fields. The analysis compares the fixed-repeat FP32 graph with the real BIE and with three modeled boundary conditions using the quantization scales stored in the BIE. Run these commands on the measured artifacts, using fresh output paths. [Diagnostic procedure and decision criteria](STARDIST_PRECISION_DIAGNOSIS_V1.md)

```powershell
$cleanGeneration = "$campaign\stardist_clean12_int8_01"
$cleanInputs = "$campaign\stardist_ptq_inputs_clean12_01"
$trainingReadout = "$campaign\stardist_clean12_training_readout_new"
& $py -B scripts/analysis/stardist_bie.py training-readout $cleanGeneration $cleanInputs $trainingReadout
& $py -B scripts/analysis/stardist_training_precision.py "$campaign\stardist_repeat_opt_01\optimized.onnx" "$cleanGeneration\stardist_fixed_repeat.bie" $cleanInputs $trainingReadout "$campaign\stardist_training_precision_new.json"
```

### Trace internal features on four training fields

The topology probe uses the first training field in each acquisition that exceeded the peak probability bound in the preceding training-only report. The pinned vendor SDK exported 60 tensor descriptors. Twenty-one ReLU, fixed-repeat and sigmoid outputs matched the optimized ONNX graph by unique tensor or operator identity and NCHW shape. Actual Kneron dump filenames use the tensor name. Scale metadata uses its mapped operator name. The compact captures preserve signed features and validate them against native dequantized dumps and both prior floating-point BIE heads. [Probe membership and acceptance](STARDIST_LAYER_PROBE_V1.json)

The 84 feature comparisons expose seventeen signed 8-bit and four signed 15-bit intermediate tensors per field. All 21 taps had at least one departure larger than one local quantization step in every field. At the first ReLU this affected 14,859 of 13,107,200 values (0.1134%). The field-level 95th-percentile errors were 0.4895–0.5137 steps. A small tail reached 99.998–188.857 steps. The FP32 source value lay more than one step beyond its representable range at 4,009 of those 14,859 points. The other 10,850 source values were within range. These comparisons use the declared nearest representable input. Actual input words were outside the saved feature set. [Feature score and signed-buffer inventory](../src/radiation_edge_ai/hardware/stardist_screen.json)

The original first-ReLU output fed into the extracted FP32 remainder reproduced both complete heads bitwise on all four training fields. Clipping only that activation to its existing upper range reproduced shifts of +0.442, +0.245, +0.095 and +0.210 at the actual worst probability-error pixel in each field. The BIE shifts at those pixels were +0.453, +0.260, +0.333 and +0.227. Actual signed first-ReLU activations reproduced 96.7%, 97.3%, 28.9% and 92.4% of the corresponding shifts when passed through the same FP32 remainder. This identifies first-layer range clipping as sufficient to exceed the probability limit on three of the four selected training fields. The third acquisition retained a substantial additional residual. [Four-field causal comparison](../src/radiation_edge_ai/hardware/stardist_screen.json)

```powershell
$optimized = "$campaign\stardist_repeat_opt_01\optimized.onnx"
$diagnosis = "$campaign\stardist_clean12_training_precision.json"
$trainingReadout = "$campaign\stardist_clean12_training_readout_01"
$metadata = "$campaign\stardist_internal_metadata_new"
$capture = "$campaign\stardist_internal_capture_new"
& $py -B scripts/analysis/stardist_internal_features.py $cleanGeneration $metadata
& $py -B scripts/analysis/stardist_internal_features.py capture $optimized $cleanGeneration $cleanInputs $diagnosis $trainingReadout $metadata $capture
& $py -B scripts/analysis/score_stardist_features.py $optimized $cleanGeneration $cleanInputs $diagnosis $trainingReadout $metadata $capture "$campaign\stardist_internal_score_new.json"
& $py -B scripts/analysis/score_stardist_features.py intervene $optimized $cleanGeneration $cleanInputs $diagnosis $trainingReadout $metadata $capture "$campaign\stardist_clean12_internal_score.json" "$campaign\stardist_stem_intervention_new.json"
```

### One first-ReLU range pilot

The standard KL720 wrapper in v0.33.1 drops its `quan_config` argument. Its lower-level `sys_flow.run.gen_fx_model` writes a supplied dictionary to `user_config.json`. The shipped SNR code maps a named operator to its output tensors and decodes per-channel scale/radix lists. A single lower-level pilot retained the default INT8 settings and requested the smallest radix change needed to cover the first-ReLU maximum in each of 32 channels across the 12 clean training fields. Thirteen channels retained radix 9, fifteen requested radix 8 and four requested radix 7. Each request retained its original scale. [Frozen pilot protocol](STARDIST_STEM_RANGE_V3.json) · [Kneron PTQ parameter reference](https://doc.kneron.com/docs/toolchain/quantization/1.2_Flow_and_Steps/)

The generated BIE retained full neural placement, the original external I/O and all five nominal INT8 bitwidths. It emitted **radix 7 and scale 1.5410311 for every first-ReLU channel**. One scale and four radices matched individually. None of the 32 complete pairs or effective quantization steps matched. The emitted steps ranged from 0.687 to 83.06 times their requested values. All 32 training maxima were covered. The convolution before the ReLU acquired changed output, weight and bias codebooks. The following convolution acquired changed weight and bias codebooks in addition to its changed input domain. The BIE failed the prespecified isolation check. Its fieldwise accuracy is unmeasured. The four-field training readout, 16-field engineering readout, NEF and physical trials stopped at that gate. [Actual and requested channel values, descriptors and generation receipts](../src/radiation_edge_ai/hardware/stardist_screen.json)

```powershell
$graphDir = "$campaign\stardist_repeat_opt_01"
$config = "$campaign\stardist_stem_range_config_new"
$generation = "$campaign\stardist_stem_range_bie_new"
$baselineMetadata = "$campaign\stardist_clean12_internal_metadata_01"
$intervention = "$campaign\stardist_clean12_stem_intervention.json"
& $py -B scripts/analysis/stardist_range_pilot.py prepare $graphDir $cleanGeneration $cleanInputs $baselineMetadata $intervention $config
& $py -B scripts/analysis/stardist_range_pilot.py generate $graphDir $cleanInputs $config $generation
& $py -B scripts/analysis/check_stardist_range_pilot.py descriptor "$graphDir\optimized.onnx" $cleanInputs "$cleanGeneration\stardist_fixed_repeat.bie" $baselineMetadata "$config\config.json" $generation "$campaign\stardist_stem_range_descriptor_new.json"
```

The synthetic two-convolution test uses one named four-channel ReLU, one CPU, 3 GiB and an eight-minute limit. Run it from the checkout in a fresh folder. The following section gives the results and the second encoding.

```powershell
$probe = (Resolve-Path scripts/analysis/probe_kl720_named_range.py).Path
$synthetic = New-Item -ItemType Directory "$campaign\synthetic_named_range_new"
$image = 'sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041'
docker run --rm --pull never --network none --cpus 1 --memory 3g --memory-swap 3g -v "${probe}:/probe.py:ro" -v "$($synthetic.FullName):/evidence" -w /tmp --entrypoint /usr/bin/timeout $image -k 10 480 /workspace/miniconda/bin/python -B /probe.py /evidence/results
```

### Training-only channel alignment on 15 December 2026

The two synthetic requests asked for the same effective factors of 128, 64, 32 and 16. The backend emitted 16 for all four channels with distinct requested radices, and 128 for all four with a common radix and distinct requested scales. This result concerns these two encodings on the pinned toolchain. The fixture uses explicit ONNX Constant producers and inferred feature shapes. Its FP32 output equals 0.25 × ReLU(input). The early fixture attempts stopped inside vendor graph inspection before producing interpretable constraints. To run the second form use a fresh evidence directory and append `--shared-radix` to the synthetic command above.

**[V4](STARDIST_STEM_EQUALIZE_V4.json)** scaled down 15 first-convolution channels by two and four by four, leaving 13 unchanged. The next convolution applied the exact inverse. The resulting FP32 graph passed full-neural placement. Clean12 default INT8 PTQ retained the external interfaces and local arithmetic scope. Recalibration moved the first-ReLU radix to 10. Projecting the clean inputs through the FP32 graph gave 13,535 activations above the emitted signed range out of 39,321,600, spanning 22 of 32 channels and all 12 fields. The maximum exceeded its limit by a factor of 3.03. These are comparisons with descriptor limits, not observed BIE saturation counts. The range check rejected v4 before BIE inference.

**Shared-step sensitivity** asked whether realigning the channels could make a common grid useful. On only the 12 clean training fields, the smallest power-of-two step covering the largest projected peak was 1/128. Each nonzero channel used the largest power-of-two gain that kept its peak within 127 steps. The [offline probe](../scripts/analysis/stardist_shared_step.py) rounded that one feature to nearest even and removed the gain before feeding the unchanged FP32 suffix. The unmodified graph cut gave bit-identical heads. Against unprojected source FP32, the intervention met all seven field and two pooled limits. It preserved 219 predicted and 219 reference nuclei with 218 matches at IoU ≥ 0.5. The lowest field Dice was 0.9696. This sensitivity test omits weight quantization and the rest of the fixed-point arithmetic.

**[V5](STARDIST_ALIGNED_V5.json)** applied the exact same gains to the first convolution and inverted them on the sole consuming convolution. It requested radix 7 and scale 1 for each of the 32 channels through the pinned low-level flow. Both v4 and v5 gave byte-identical heads on the clean and projected training tensors and identical training labels on the original inputs. Each separately passed the 16-field native FP32 requirements, with zero differing head words or label pixels and all 250 instances matched against the optimized ancestor. Neither calibrated on these 16 readout fields.

V5 achieved full neural placement, a distinct INT8 BIE, unchanged external I/O, no unexpected descriptor changes and the exact requested grid on all 32 channels. All training maxima were within range. The training BIE screen therefore proceeded using only the 12 approved inputs.

**Decision — reject before the 16-field BIE readout.** The simulator completed all 12 training inputs. Six met every field limit. The frozen [v1 thresholds](STARDIST_ENGINEERING_V1.json) compare the deployed outputs with the unprojected FP32 parent for this training screen. No NEF was built and no StarDist artifact reached the device.

| Training measure | Worst field | Required | Fields meeting limit |
| --- | ---: | ---: | ---: |
| Mean absolute probability error | 0.00267 | ≤ 0.02 | 12/12 |
| Maximum absolute probability error | 0.59187 | ≤ 0.20 | 8/12 |
| Mean absolute radial error, px | 0.18159 | ≤ 0.50 | 12/12 |
| 95th percentile absolute radial error, px | 0.48822 | ≤ 2.00 | 12/12 |
| Absolute count difference, nuclei | 2 | ≤ 1 | 10/12 |
| Foreground Dice | 0.95774 | ≥ 0.95 | 12/12 |
| Relative mean area change | 13.15% | ≤ 5% | 8/12 |

The BIE predicted 211 nuclei against 219 FP32, with 208 matches at IoU ≥ 0.5. Pooled count error was 3.65% (maximum 2%) and F1 was 0.96744 (minimum 0.98). Rechecking every saved head and recomputing all scores reproduced the decision. The training receipt SHA-256 is `45252cb8cbb2ad8752de716196a3da140e4d6b06c583ffccbf551e18404cfe9c`.

An exploratory replay substituted each FP32 head in turn before the unchanged host decoder. BIE probabilities with FP32 rays gave 214 nuclei and 213 matches. FP32 probabilities with BIE rays gave 212 nuclei and 210 matches. Both count errors still exceeded 2%. The replay cannot assign the source of the errors to a single layer. The [two-layer replay](#v5-feature-localization-on-four-training-fields) below tests whether these losses are already present before the two output heads.

### Local evidence and offline replay

All v4 and v5 model files, input arrays, vendor logs and field results remain outside Git. The four accepted application routes are unchanged. The pinned identities below tie each measurement to its graph and checks.

| Artifact | V4 SHA-256 | V5 SHA-256 |
| --- | --- | --- |
| Optimized graph | `9380dd361e601e6631818290642beaa1257f4868e01f59cfd46ab6777b5a41a7` | `c534960175c069c9f3c32716df6b9e0749277bdfea1ea031c500a9ecd22b2dd2` |
| BIE | `578036e7773fc09addccffd79b9dab0910798396c9c422c70188b3f0551aa9e3` | `b75dc86c8b8eeff6f15902511d36dbfd23e8109ac2bab8cb6b6a428c1733862f` |
| Descriptor receipt | `43efbab049d2b450130cab39e11b7856ec982c2eba03cd697d1116239068af62` | `9b5a140af525648d5e7553f9225e950498ae8f731a9aed67aa8751faa4dd55be` |

Replay the descriptor checks in the original worktree using the existing archives. Each command requires a fresh output path. The expected v4 exit is 1 with only `all_peaks_in_range` false. V5 should exit 0. These checks use the archived vendor metadata and training FP32 graph taps without calling the simulator or hardware. Generation receipts bind the paths and executed code. New runs have new identities and require their own review.

```powershell
$data = 'D:\radiation-edge-ai-data'
$campaign = "$data\scratch\installed_kl720_campaign_20261202_r01"
$probeRoot = "$data\scratch\kl720_resident_20261215"
$release = "$data\scratch\mission_platform_v2\mnfinder"
$py = "$release\env\Scripts\python.exe"
$env:PYTHONPATH = (Resolve-Path src).Path + ";" + "$release\star-deps"
$tag = [guid]::NewGuid().ToString('N')
& $py -B scripts/analysis/check_stardist_equalize.py $campaign $probeRoot "$probeRoot\v4-$tag.json"
& $py -B scripts/analysis/check_stardist_aligned.py $campaign $probeRoot "$probeRoot\v5-$tag.json"
```

The training-only intervention is in `shared-step.json`. The respective `stem-v4` and `stem-v5` folders contain graph and training receipts. Sibling folders ending in `-place`, `-fp32` and `-bie` hold placement, native panel comparisons and generated models. The full training simulator result is `stem-v5-training/training.json`. These diagnostics evaluate conversion fidelity and support no new biological claim.

### V5 feature localization on four training fields

The [capture driver](../scripts/analysis/stardist_aligned_features.py) reused historical training indices 1, 4, 7 and 10, one from each source group. It exposed only those input arrays to the pinned, offline simulator and checked both terminal outputs for each field against the stored BIE training run. The two signed feature buffers in each case were checked against the vendor's own floating-point decode. The toolchain took 365.39 seconds for these four instrumented cases. This is a diagnostic simulator duration.

The [replay](../scripts/analysis/score_stardist_aligned_features.py) fed each captured feature separately to the remaining FP32 layers and the unchanged host decoder. The unmodified cuts had to reproduce both public FP32 heads bit for bit. The input to the FP32 control used the same nearest representable projection as the simulator. A second control rounded the clean FP32 activation to the nearest signed code with ties to even, clipping to that layer's own emitted range. This tests the local grid in isolation. All field limits below use the original unprojected FP32 ancestor as the reference.

| Training index | FP32 nuclei | First ReLU, layer 42 | Last shared ReLU, layer 87 | Full BIE | Area change at 87 / full BIE | Max probability error at 87 / full BIE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 12 | 11 | 11 | 12.58% / 13.15% | 0.4560 / 0.4507 |
| 4 | 14 | 14 | 15 | 15 | 4.02% / 3.70% | 0.1380 / 0.1580 |
| 7 | 24 | 24 | 23 | 23 | 5.48% / 5.79% | 0.3349 / 0.3310 |
| 10 | 12 | 12 | 12 | 12 | 2.60% / 2.38% | 0.1863 / 0.1864 |

Each substitution at layer 42 met all seven per-field limits and preserved counts. It matched 61/62 reference instances at IoU ≥ 0.5. On field 4 a count match still left one unmatched reference nucleus. Substitution at layer 87 reproduced the BIE's count and match totals on each field, including 59 matched instances in 61 predictions against 62 reference nuclei. Both exceeded the maximum probability and relative mean area limits on fields 1 and 7. The ideal rounding controls at both layers met all seven field limits on all four fields. Ideal rounding at layer 87 preserved all 62 reference instances.

At layer 42, 1,066 of 13,107,200 activations were more than one local quantization step from projected FP32. At layer 87 the corresponding count was 2,143,592, of which only 1,976 discrepancies were unavoidable given that layer's signed range. The channel count and spatial dimensions differ between taps even though the total number of values agrees. A local step has different units at each layer.

The selected failures are present by the last shared activation. Rounding that clean activation alone did not reproduce them. These cuts include accumulated upstream errors and do not isolate a particular operator. A next precision experiment should first capture the shared decoder path and its matching skip inputs on the same four witnesses, using complete graph boundaries. Require exact untouched-suffix controls before attributing the error to an interval. No new readout, compilation or deployment follows from this diagnosis. V5 retains its original 12-field rejection.

#### Offline replay on the original workstation

With the paths from the previous section, run the following command from this checkout. The score command first authenticates the capture and both terminal heads. No USB or Docker session is required.

```powershell
$follow = "$data\scratch\kl720_host_followup_20261215"
$capture = "$follow\stem-v5-features"
$launch = '0355dbbba6faaef96c4b4b64eb153a3cc145aa6add52766728822c5b280ea34c'
& $py -B scripts/analysis/score_stardist_aligned_features.py $campaign $release $probeRoot $capture "$follow\replay-$([guid]::NewGuid().ToString('N')).json" --launch-sha256 $launch
```

The complete report `stem-v5-features-control.json` has SHA-256 `d24dc458c0f7ef626b4860235dd213978e2eb3266eeee98cbd701fbaea612cca`. Its original captured-feature measurements agree with the earlier score before the rounding-only control was added.
