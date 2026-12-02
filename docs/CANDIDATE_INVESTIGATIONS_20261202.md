# December 2 candidate placement and failure investigations

These experiments retain the released model identities and the earlier failed graphs. External records are relative to the scientific data root. The original MNFinder release at `3b38ec991895b152e98af2b320ac5219edda1399` identifies 30 training, three validation and 16 test TIFFs. The 49 source Git blob IDs are distinct. Twelve training TIFFs belong to four acquisition folders absent from both the validation and test partitions. The external record `scratch/installed_kl720_campaign_20261202_r01/mnfinder_source_inventory.json` has SHA-256 `288894e562fc226358c8bf809c9c4f7440333d436f7dd19dea39925326c8e2bf`. It distinguishes Git-tree identities from locally materialized TIFF bytes.

A decoded-image check found that `training-data/2022-05-26_RPE1/images/1.tif` and `test-data/2023-05-31_misc/images/1.tif` contain the same 768 × 869 uint16 image. Their TIFF file hashes and acquisition folder names differ. The full pixel arrays have SHA-256 `be7bc29a86477fe3f48e1b5b0d58a5e79c5b5c81d0e97ac76473599b6887c033`. This was the sole exact duplicate among the 14 training and 16 test images checked. The corrected StarDist calibration excludes the entire May 26 training folder. Its 12 retained training fields and all 16 readout fields have distinct whole images, central crops and normalized tensors. Any future MNFinder calibration needs the same checks for its own model inputs. The external record `scratch/installed_kl720_campaign_20261202_r01/stardist_effective_split_audit.json` has SHA-256 `71374c53d46c2732ef0a719c782c0a32a803661e03fd2fa64cd2272cb37c429c`.

## MNFinder Attention

The original fixed 128 × 128 graph and its native parity receipt have SHA-256 `620f3992612aa4cb3d90ad95ce146e62a8107d9ad682d68698b52b5f54b939ec` and `7a08a4a9212324693274f7cb65b2ad8cf7fd633d68741e2b85b0c7da813055cf`. The placement worker uses the pinned image, checks staged artifacts, and tracks the evaluator and child process memory. A timed-out evaluation leaves placement unresolved. [Registered neural and host boundaries](MNFINDER_PUBLIC_MICRONUCLEI.md) · [Native parity tolerances](MNFINDER_ENGINEERING_V1.json)

On December 2 the evaluator completed within the default budget. The worker took 108.19 seconds and the host command took 143.75 seconds. The largest sampled container memory reading was 2,648,088,576 bytes. Docker recorded no OOM kill. Both fresh report copies have SHA-256 `ea1f4049f8cfdd202eb45b18c465e8252ec1a3adf98140091040c4f7720d1d30` and estimate 7.85989 FPS for the partitioned graph.

The report lists 25 CPU operators. There are 12 reshapes, four transposes, eight feature-map tiles and one reciprocal. Each tile doubles the number of feature values on a decoder axis. The detailed layer row also ties the mixed NPU/CPU reciprocal to the released network's Softmax. The complete target report therefore fails the all-neural gate. The original orchestration recorded `unknown` because its parser did not recognize the vendor's double-slash group delimiter. Offline review of the same files resolves the decision and preserves the original receipt. PTQ, NEF, physical testing and application registration stop at this gate.

The screen receipt is `scratch/installed_kl720_campaign_20261202_r01/mnfinder_240/screen.json`, SHA-256 `c0e1bc65153e0d50f119aff93b07f3b6ec89a66be4b0601a29b60349f5d1f42f`. The separate offline decision is `mnfinder_placement_review.json`, SHA-256 `0edfb99252224d48029f9f3f77ed6ad35fca299a06d2e39c3a0bb8af754563bd`, in its parent folder. A future candidate would need a train-only equivalent bound for its decoder and Softmax representation and a new model identity.

## Diagnostic boundaries

| Candidate | Question | Material and decision |
| --- | --- | --- |
| COMPASS | Does the P3 box error arise before the box head, within it, or across both boundaries? | Use the deposited training field `seq1039` and its previously reported anchors 4571 and 8364. Hold successive native activations fixed at the neck output and each of the two box-head blocks. Recompute the unchanged downstream operations using the original raw ONNX weights. Quantify the residual in the 64 box logits and reconstructed horizontal width with a common DFL calculation. |
| Perilipin2 | Can the compiler evaluate the joining Add when its two 12 × 512 × 512 operands are supplied directly? | The two single projection prefixes had returned IP estimates, and their joined prefix had raised a DMA address exception. Bind both original operand maps and the expected sum for synthetic seeds 720 and 721. Require bitwise equality of the full CPU output before evaluation. This diagnoses one merge. |
| DeepFoci | Can the authentic volumetric rank and convolution operators be represented and evaluated with their three marker maps intact? | Export the released 3D checkpoint at the native `1 × 3 × 96 × 96 × 48` shape. On the registered center crop, compare all FP32 output values using an absolute tolerance of 0.00001 plus a relative tolerance of 0.0001. Require identical coordinates from both marker peak decoders. Record each volumetric kernel and its input/output shapes. One center crop supplies a conversion witness. |

The prior COMPASS raw-head graph remains disqualified for PTQ. Its unaligned INT8 weight and I/O scenario alone totals 66,741,902 bytes, before workspace or device queues. The bounded diagnosis uses CPU computation. The Perilipin2 graph in this investigation contains a single addition. Its inputs are archived intermediate tensors. DeepFoci retains 53BP1, γH2AX and DAPI as distinct volumetric input channels. [COMPASS original failed decision](COMPASS_RAW_HEADS_V2.md) · [DeepFoci biological readout](DEEPFOCI_RELEASE_SCREEN.md)

## Measured diagnostic results

**COMPASS.** On `seq1039` the native instrumentation reproduced the archived final P3 box logits bit for bit. The original full graph had 203 out-of-tolerance box logits on that field. Feeding the native neck tensor into the original seven-node ONNX box-head suffix eliminated all 203. Substituting the native neck changed the common-calculation widths by +0.009391 and −0.006002 pixels at anchors 4571 and 8364. The difference remaining from the native widths was +0.000061 and −0.000024 pixels. Replaying suffixes after either subsequent native block also left zero raw box exceptions. The earliest boundary tested that removed the discrepancy was the input to the P3 box head. Full-graph execution and extracted-suffix kernel fusion can differ, so this result does not identify an individual causal neck layer. A next test could expose unchanged native and ONNX P3 neck tensors and verify the instrumented graph still reproduces the archived outputs. The diagnostic receipt is `compass_p3/receipt.json`, SHA-256 `a2abdacb82fae2ab6aefca78f1377769ccde47581f50e9c44cb098b5e2157fc3`.

**Perilipin2.** ONNX Runtime reproduced 3,145,728 original FP32 output values per seed, 6,291,456 in total. The pinned evaluator returned an IP estimate and zero CPU nodes for the isolated Add. Its reported 322.12 FPS applies only to this operator control. The original joined prefix still carries its DMA failure. The full-resolution addition with its two directly supplied operands was insufficient to reproduce that failure. The next isolation would retain one producer branch at a time while supplying the opposite branch externally. The CPU and IP receipts are `perilipin2_sum/receipt.json` and `perilipin2_ip/screen.json` under the same external campaign.

**DeepFoci.** The 8,755,977-byte fixed-shape ONNX retained 18 three-dimensional convolutions, three volumetric max pools and three volumetric transposed convolutions. The center witness passed all 1,327,104 score comparisons with maximum absolute error 0.000002623. Both marker peak lists matched exactly, with zero 53BP1 peaks and four γH2AX peaks. The pinned KL720 evaluator reported failure in `general/initial` and named `/conv1/conv1.0/conv/Conv_output_0`. It emitted no placement or partition report. This localizes the initial failure to the first convolution output named in the log. Its exact cause remains unresolved. An isolated authentic first-convolution probe would distinguish a frontend boundary failure from later graph-context effects. The full graph remains ineligible for PTQ or hardware. [Measured files and identities](../src/radiation_edge_ai/hardware/deepfoci_screen.json)

## Reproduce

Use a new `$out` directory for each campaign. Set `$env:PYTHONPATH` to the checkout's `src` directory. A placement command writes its own new result directory. Run each vendor job separately.

```powershell
$d = 'D:/radiation-edge-ai-data'
$src = "$d/scratch/mission_platform_v2"
$nasa = "$d/envs/nasa39/Scripts/python.exe"
$science = "$d/envs/dnai311/Scripts/python.exe"
$comet = "$d/scratch/platform_research_20261130_v1/comet"
$env:PYTHONPATH = (Resolve-Path src).Path

& $nasa -B -m radiation_edge_ai.mnfinder_placement "$src/mnfinder/onnx-01" "$out/mnfinder_240" --execute
& $nasa -B scripts/analysis/review_mnfinder_placement.py "$out/mnfinder_240" "$out/mnfinder_placement_review.json"
& "$comet/venv/Scripts/python.exe" -B scripts/analysis/probe_compass_p3_stages.py $comet "$src/comet/raw_head_run" "$out/compass_p3"
& $science -B scripts/analysis/probe_perilipin2_sum.py "$d/scratch/perilipin2_projection_prefixes_b542b66d8aca" "$out/perilipin2_sum"
& $nasa -B scripts/analysis/screen_bounded_diagnostics.py perilipin2 "$out/perilipin2_sum" "$out/perilipin2_ip"
& $science -B scripts/analysis/screen_deepfoci_rank.py "$src/mnfinder/deepfoci" "$out/deepfoci_rank"
& $nasa -B scripts/analysis/screen_bounded_diagnostics.py deepfoci "$out/deepfoci_rank" "$out/deepfoci_ip"
```
