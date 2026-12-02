# deepBlink smFISH model, exploratory γH2AX screen

The authors released a 2D fully convolutional spot detector with one intensity channel. It predicts spot probability and intra-cell coordinates on a spatial grid. The host uses the original implementation to normalize each plane to zero mean and unit variance and convert grid cells with probability greater than 0.5 into coordinates. A pretrained smFISH model provides a lightweight transfer candidate. An individual γH2AX focus in a volumetric human cell assay is a different reference endpoint. [Method and reported six-dataset evaluation](https://doi.org/10.1093/nar/gkab546) · [Author source](https://github.com/BBQuercus/deepBlink/tree/5de381a763395765a75d77c3205dd0970599a3a4)

**Materials.** The source and the Figshare model record specify MIT. The authors' CLI downloads file 25737164 for `smfish1`. Its 9,522,496 bytes have SHA256 `5098573c46d8948b55dfb9fae96c300de7089326362fd56028928bdcb6aa2713`. The original benchmarking release includes byte-identical `deepblink_smfish.h5`, file 25737113, MD5 `30596a5bbf7387c163e56cf3d88eb482`. The six original benchmark datasets contain separately named training, validation and test partitions. The published smFISH test split has 129 images. Our local radiation screen uses a separate DeepFoci acquisition. [Benchmark weights](https://doi.org/10.6084/m9.figshare.12958127.v1) · [Original partitions](https://doi.org/10.6084/m9.figshare.12958037.v1) · [Public NHDF training field](https://zenodo.org/records/5549971)

**Readout fixed before inference.** Use the geometric central 256 × 256 square on the quarter, middle and three-quarter z planes of the previously decoded NHDF field 0001, 0.5 Gy, 30 minutes after irradiation. Retain the recorded γH2AX channel and same-depth point identities. Use the released checkpoint, unchanged probability threshold and one-to-one maximum-cardinality matching within the existing 5-pixel radius. Report raw detections, references, matched points, overlaps, phase timing and the checkpoint identity. The design estimates neither cell-level kinetics nor a dose-response relationship. Avoid choosing focal planes after viewing labels or detections.

**Conversion screen.** The serialized graph contains 22 Conv2D, 14 Dense, seven GlobalAveragePooling2D, seven Multiply, four MaxPooling2D and two UpSampling2D operations in addition to activations, dropout and concatenation. Memory consumed by inference includes activations, so weight size alone cannot establish KL720 fit. Before vendor work, any 256 × 256 FP32 graph export must match all three original dense outputs within absolute tolerance 0.00001 plus relative tolerance 0.0001, with identical selected grid-cell membership and maximum absolute coordinate shift ≤0.01 pixels. Record failed exports without substituting a new boundary.

## Measured results

The 568,975-parameter model produced zero, one and zero detections at depths 12, 25 and 37. There were no annotated points in these three regions, so sensitivity cannot be estimated. Neural wall times on this CPU were 2.538, 0.472 and 0.459 seconds. The file stores 50 depth samples interleaved within one TIFF page. The original Keras 3 deserialization failure and the single-page Pillow decoding failure have independent receipts. The passing run used TensorFlow 2.16.1, legacy tf-keras 2.16.0, tifffile and imagecodecs 2024.12.30.

The 2,300,965-byte FP32 ONNX graph passed on all 36,864 probability and coordinate values. Maximum absolute numerical error was 0.00000370. The selected cells were identical and the largest coordinate change was below 0.000001 pixel. The pinned v0.33.1 toolchain then completed evaluation in a host interval of 48.34 s. It assigned two distinct neural GlobalAveragePool operators to the CPU, named `model/global_average_pooling2d/Mean` and `model/global_average_pooling2d_4/Mean`. The 6.68247 FPS in its report is a vendor estimate for the partitioned graph. The graph fails the platform's all-neural-NPU placement policy. PTQ and USB therefore remain blocked on this graph. [Hash registry](../src/radiation_edge_ai/hardware/deepblink_screen.json)

Run from the source checkout using the licensed external inputs, the checked-out author release and a compatible Python environment. Each output path must be new. Set `TF_USE_LEGACY_KERAS=1` before importing TensorFlow.

```powershell
python scripts/screen_deepblink_foci.py $author $h5 $gammaTiff $pointArchive $native
python scripts/compare_deepblink_onnx.py $h5 $native $export
python scripts/screen_deepblink_vendor.py $native $export $screen
```

## Fixed-pooling candidate, 2 December 2026

The two CPU-assigned reductions both receive a 1 × 32 × 256 × 256 tensor. The original graph also contains 128 × 128 global reductions that the toolchain placed on KL720. At each of the two blocked nodes, the fixed-shape candidate first averages disjoint 2 × 2 windows with stride 2, then averages the resulting 128 × 128 plane. Every original pixel contributes with equal weight and the channel and output shapes are preserved. Floating-point accumulation order changes.

The rewritten graph (`897879fb3902353fde772a168c405b9747e8070c6d73304a4deafd7e4a69217e`) passed the original numerical gate against the three archived native sections. All 36,864 probability and coordinate values met their per-value limits. Maximum absolute error was 0.00000417233. Selected-cell counts were 0, 1 and 0 with identical membership. The one predicted coordinate differed by at most 0.000000716 pixels per axis. The three sections had zero annotated reference points.

Use the original native and ONNX directories from the commands above. Each output directory must be new. The placement command checks the original artifacts, the candidate graph and its registered parity receipt before starting the pinned offline container.

```powershell
python scripts/compare_deepblink_pooling.py $native $export $pooling
python scripts/screen_deepblink_vendor.py $native $export $placement --fixed-pooling $pooling
python scripts/compare_deepblink_pooling.py $native $export $optimizedParity --placement $placement
```

Both fresh KL720 evaluation reports listed the CPU-node field as `N/A`. The pinned v0.33.1 toolchain estimated 6.71494 FPS and completed this placement run in 11.64 seconds. The optimized graph also passed the same 36,864 native scalars and coordinate checks. The three original γH2AX sections share a source and provide no annotated positive points.

### Positive-source smFISH pilot

The authors' fixed-cell smFISH archive contains 411 training, 103 validation and 129 test images of 512 × 512 pixels, with point coordinates. The project verified the published MD5 (`ae4831687ef432122b81a8ec03da783f`) and recorded SHA256 (`e12c09014235de58904b926874246f98f05964f5e82688109d6f0e03c85ebd76`). The Figshare release lists MIT terms. Each registered pilot input is one central 256 × 256 region of one source image. The archive supplies image indices without donor identifiers. [Author benchmark and split definitions](https://doi.org/10.6084/m9.figshare.12958037.v1)

The frozen pilot sampled 32 training indices for calibration and eight validation indices for engineering readout before opening quantized predictions. The validation crops contained 94 annotated points and 92 native model detections. Each fixed-pooling and optimized FP32 graph compared all 98,304 dense outputs to the released Keras model on these crops and preserved selected-cell membership and coordinates within the original FP32 limits. The 129-image test split was excluded from the pilot. The predeclared BIE checks cover per-channel errors, count drift, one-pixel point correspondence and change in the two-pixel annotation F1 on the eight development crops. These measurements concern smFISH image spots. [Declared source identities, limits and rationale](DEEPBLINK_FIXED_POOLING_PTQ_V1.json)

After obtaining the author archive (Figshare file 25737254), run preparation with the original author source, NumPy 1.26.4, TensorFlow 2.16.1, legacy tf-keras 2.16.0 and ONNX Runtime 1.19.2. A second reader reproduced all 40 normalized smFISH tensors bit for bit with NumPy 1.26.4. Changing NumPy can change the floating-point standard deviation of a crop. The BIE command authenticates the prepared tensors and uses the pinned container. Score its saved outputs with NumPy and SciPy.

```powershell
python scripts/prepare_deepblink_smfish_ptq.py $archive $author $h5 $placement $native $export $pooling $inputs
$inputsHash = '42586d94b2b4797712743ec4ad7ab2fb4a4b9475af26e4a4a8b07b083123bdbf'
python scripts/deepblink_smfish_bie.py $placement $inputs $bieRun --inputs-sha256 $inputsHash
python scripts/score_deepblink_smfish_bie.py $inputs $bieRun $scoreJson --inputs-sha256 $inputsHash
```

The first wrapper stopped on its container script path before vendor analysis. The corrected run calibrated once, produced a 4,869,794-byte BIE and saved 14 of the 22 requested SDK output arrays before its 900-second wall limit. Three pauses for the shared vendor environment accounted for about 228 seconds of that interval. The toolchain reports INT8 for the input, output, weights, datapath and CPU bit-width settings, and lists the CPU-node field as `N/A`. Its 5.56556 FPS is a toolchain estimate. The SDK returns one float32 dense array and one integer-code array in int32 storage per field.

To continue that measured interruption, use its existing directory and a new output directory. The wrapper hashes each available complete array, mounts the previous output read-only, skips calibration and runs the remaining simulator calls on the archived BIE.

```powershell
$bieHash = '6e12319b2339de44aa7fc4f72d5fc5ca4c3d1cf90321304dfef7e372e9ea9cb6'
python scripts/deepblink_smfish_bie.py $placement $inputs $readout --inputs-sha256 $inputsHash --resume $bieRun --bie-sha256 $bieHash
python scripts/score_deepblink_smfish_bie.py $inputs $readout $scoreJson --inputs-sha256 $inputsHash
```

| Frozen smFISH readout, eight development crops | Measured result | Limit |
| --- | --- | --- |
| Worst per-crop probability MAE / absolute error | 0.000446 / 0.89758 | ≤0.02 / ≤0.15, maximum failed |
| Worst per-crop row-offset MAE / absolute error | 0.05802 / 0.37310 | ≤0.03 / ≤0.20, both failed |
| Worst per-crop column-offset MAE / absolute error | 0.05891 / 0.29363 | ≤0.03 / ≤0.20, both failed |
| Detections, native / INT8 BIE | 92 / 89 | Absolute count change ≤1 for each crop |
| Largest individual count change | 2, from 2 to 0 on `valid_070` | ≤1, failed |
| Sum of absolute count changes / native detections | 3/92 (3.26%) | ≤5%, passed |
| Native-to-BIE matches within one pixel | 88, precision 98.88%, recall 95.65% | Both ≥95%, passed |
| Agreement with 94 author points within two pixels | Native 88 matches, F1 0.94624. BIE 87 matches, F1 0.95082. | F1 drop ≤0.02, passed |

The BIE lost detections on two crops. On `valid_057`, both the original annotation count and BIE count were zero, while native FP32 produced one point. On `valid_070`, native FP32 produced two detections and matched one of five annotations. The BIE produced zero. The pooled F1 reflects both changes and has no donor-level or γH2AX validation interpretation.

All eleven engineering fields failed at least one dense-head limit. The three NHDF sections changed from 0, 1 and 0 native detections to 0, 0 and 0 BIE detections. These regions have zero reference annotations. The completed 22-array readout failed the joint gate, stopping NEF compilation and physical qualification for this artifact. The hash registry binds the BIE, scheduling events, prior array checkpoint, full raw-output manifest and frozen score. [Artifact identities](../src/radiation_edge_ai/hardware/deepblink_screen.json)

### Training-only diagnosis

The first registered calibration crop, `train_006`, was used to compare the observed BIE error with ideal rounding of the optimized FP32 output. Fit a separate affine relationship between the SDK's fixed codes and decoded floats in each channel. Compare an FP32 value only when its nearest code falls inside that channel's observed range. The code steps were approximately 1/126. On all 4,096 row-offset cells, ideal terminal rounding gave MAE 0.00202, while the BIE gave 0.04426. For column offsets the corresponding values were 0.00200 and 0.04994. Respectively 3,847 and 3,888 cells exceeded half a code step. On the probability channel, none of the 4,094 in-range cells exceeded that bound.

Ideal rounding at the output explains only a small fraction of the offset error on this training crop. A next localization experiment can compare homologous training activations at the final convolution (`model/conv2d_21/BiasAdd`) and sigmoid (`model/activation_35/Sigmoid`) after verifying how the SDK maps both boundaries. The engineering limits and BIE are unchanged. The first diagnostic wrapper encountered an SDK cleanup error before simulation. The corrected wrapper isolated the SDK work directory and retained both official outputs.

```powershell
python scripts/diagnose_deepblink_training_rounding.py $placement $inputs $readout $newTrainingDiagnosis
```

