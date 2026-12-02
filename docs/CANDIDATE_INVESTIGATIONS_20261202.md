# December 2 candidate placement and failure investigations

These experiments retain the released model identities and the earlier failed graphs. External records are relative to the scientific data root. The original MNFinder release at `3b38ec991895b152e98af2b320ac5219edda1399` identifies 30 training, three validation and 16 test TIFFs. The 49 source Git blob IDs are distinct. Twelve training TIFFs belong to four acquisition folders absent from both the validation and test partitions. Their filenames and Git identities are in the campaign source inventory.

## MNFinder Attention

The original fixed 128 × 128 graph and its native parity receipt have SHA-256 `620f3992612aa4cb3d90ad95ce146e62a8107d9ad682d68698b52b5f54b939ec` and `7a08a4a9212324693274f7cb65b2ad8cf7fd633d68741e2b85b0c7da813055cf`. The placement worker uses the pinned image, checks staged artifacts, and tracks the evaluator and child process memory. A timed-out evaluation leaves placement unresolved. [Registered neural and host boundaries](MNFINDER_PUBLIC_MICRONUCLEI.md) · [Native parity tolerances](MNFINDER_ENGINEERING_V1.json)

## Diagnostic boundaries

| Candidate | Question | Material and decision |
| --- | --- | --- |
| COMPASS | Does the P3 box error arise before the box head, within it, or across both boundaries? | Use the deposited training field `seq1039` and its previously reported anchors 4571 and 8364. Hold successive native activations fixed at the neck output and each of the two box-head blocks. Recompute the unchanged downstream operations using the original raw ONNX weights. Quantify the residual in the 64 box logits and reconstructed horizontal width with a common DFL calculation. |
| Perilipin2 | Can the compiler evaluate the joining Add when its two 12 × 512 × 512 operands are supplied directly? | The two single projection prefixes had returned IP estimates, and their joined prefix had raised a DMA address exception. Bind both original operand maps and the expected sum for synthetic seeds 720 and 721. Require bitwise equality of the full CPU output before evaluation. This diagnoses one merge. |
| DeepFoci | Can the authentic volumetric rank and convolution operators be represented and evaluated with their three marker maps intact? | Export the released 3D checkpoint at the native `1 × 3 × 96 × 96 × 48` shape. On the registered center crop, compare all FP32 output values using an absolute tolerance of 0.00001 plus a relative tolerance of 0.0001. Require identical coordinates from both marker peak decoders. Record each volumetric kernel and its input/output shapes. One center crop supplies a conversion witness. |

The prior COMPASS raw-head graph remains disqualified for PTQ. Its unaligned INT8 weight and I/O scenario alone totals 66,741,902 bytes, before workspace or device queues. The bounded diagnosis uses CPU computation. The Perilipin2 graph in this investigation contains a single addition. Its inputs are archived intermediate tensors. DeepFoci retains 53BP1, γH2AX and DAPI as distinct volumetric input channels. [COMPASS original failed decision](COMPASS_RAW_HEADS_V2.md) · [DeepFoci biological readout](DEEPFOCI_RELEASE_SCREEN.md)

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
& "$comet/venv/Scripts/python.exe" -B scripts/analysis/probe_compass_p3_stages.py $comet "$src/comet/raw_head_run" "$out/compass_p3"
& $science -B scripts/analysis/probe_perilipin2_sum.py "$d/scratch/perilipin2_projection_prefixes_b542b66d8aca" "$out/perilipin2_sum"
& $nasa -B scripts/analysis/screen_bounded_diagnostics.py perilipin2 "$out/perilipin2_sum" "$out/perilipin2_ip"
& $science -B scripts/analysis/screen_deepfoci_rank.py "$src/mnfinder/deepfoci" "$out/deepfoci_rank"
& $nasa -B scripts/analysis/screen_bounded_diagnostics.py deepfoci "$out/deepfoci_rank" "$out/deepfoci_ip"
```
