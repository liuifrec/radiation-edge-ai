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
```

