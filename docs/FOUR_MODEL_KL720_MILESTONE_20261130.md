# Four physical KL720 microscopy pipelines, 2026-11-30

The female-fold ResNet18 full-neural INT16 model reproduced its compiled simulator on two approved 48-witness USB batches. All 48 complete receive packets were byte-identical between batches. This milestone joins that measurement with the archived NASA R1 v2, DNAi v3 and Spotiflow general deployments. The November 20 freeze remains a separate source and evidence inventory.

## Qualification by endpoint

| Pipeline | Physical engineering evidence | Scientific performance | Independent-source evidence |
| --- | --- | --- | --- |
| NASA R1 v2 burden regression | 2,058 archived physical nucleus scores reproduced the earlier hardware predictions, maximum absolute difference 0. Its positive smoke matched the BIE at 2.498514175415039. | On 22 bags and 11 matched contrasts, seven original gates passed. Bag MAE was 0.7922 foci/nucleus, peak recovery 3/3 and reference direction agreement 10/11. One near-zero FP32 contrast changed sign on hardware. | Three held-out female sources within the original NASA study. Cross-study generalization remains unmeasured. |
| DNAi v3 fiber segmentation | 27/27 512-pixel windows reproduced the archived logits byte-for-byte on three fields. | Physical versus FP512 fiber counts were 12/14, 13/11 and 10/11. Matched-instance F1 was 0.846154, 0.750000 and 0.952381. Foreground Dice was 0.865300, 0.758757 and 0.844947. | Three frozen fields characterize model fidelity. Independent biological replication remains pending. |
| Spotiflow general point detection | 63/63 input crops, 4,128,768 signed values and decoded floats, 1,168 points and 47 target counts matched the qualified NEF reference. | Against released native inference, 1,157/1,172 spots matched with 11 extras and 15 misses, F1 0.988889. The mean absolute target-count difference was 0.06383 spots/nucleus. These are deployment-fidelity measurements. | The pretrained model has original-domain validation. NASA training-source screening did not qualify it for NASA aggregate burden measurement. Independent NASA validation is pending. |
| ResNet18 full-neural INT16 burden regression | One smoke and two 48-witness batches. Each batch matched every simulator word and float with maximum and mean absolute error 0. All 48 complete 2,608-byte packets also matched across batches. | All eight prospective engineering gates passed on the previously examined 2,400 nuclei, 24 bags and 12 contrasts. Against original FP32, mean absolute bag and contrast differences were 0.013386 and 0.007054 foci/nucleus. | Physical witnesses were training-source inputs. Independent biological confirmation requires new sources and blinded references. |

The two burden models predict a latent continuous score trained against a sample mean. The Spotiflow endpoint is the number and location of detected points. DNAi reconstructs tract instances and morphology on stitched fields. DNAi v4/v5 and the failed NASA standard INT8 and MobileNetV2 precision candidates retain their documented dispositions. [R1 validation](NASA_BPS_R1_V2_KL720_VALIDATION_RECORD.md) · [DNAi field measurements](DNAI_V3_KL720_REPLAY.md) · [Spotiflow runtime](SPOTIFLOW_RUNTIME_RECOVERY.md) · [ResNet18 development](NASA_RESNET18_NEURAL16_DEVELOPMENT_RESULTS.md)

## Precision and memory

All sizes are bytes. The allocation span extends from the first model region to the recorded DRAM end inside the NEF. It includes weights, input, output, scratch, commands, setup and alignment. It excludes host memory and firmware overhead. The offline reader interpreted the original binary with the PLUS firmware-info schema. Both available compiler text maps, Spotiflow and ResNet18, agreed on every region address and size.

| Model ID / version | NEF size | Input allocation | Output allocation | Weights | Working buffer | Address span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 v2, 32770 / 0x8b29 | 247,332 | 262,144 | 16 | 245,376 | 16 | 509,100 |
| DNAi v3, 32769 / 0x8b28 | 17,541,700 | 1,048,576 | 786,432 | 17,459,680 | 16,777,216 | 36,153,500 |
| Spotiflow general, 32821 / 1 | 42,597,028 | 524,288 | 131,072 | 42,554,112 | 3,145,728 | 46,397,728 |
| ResNet18 neural16, 32783 / 1 | 51,392,996 | 2,097,152 | 16 | 51,364,864 | 1,572,864 | 55,062,636 |

R1 v2 uses calibrated INT8 and a 256 × 256 three-channel input, signed `4W4C8B` at radix 7. DNAi v3 uses INT8 and 512 × 512 three-channel windows, the same input layout at radix 5, Gaussian probability stitching and host-side instance extraction. Spotiflow uses full-neural INT16 with four resize operations emitting eight-bit values. Its 128 × 128 single-channel input uses `1W16C8BHL` at radix 14. Its signed `8W1C16B` logit and flow heads use radices 10 and 14 respectively and separate scales.

ResNet18 uses `1W16C8BHL` at radix 15 with three 256 × 256 input planes. The native BIE scalar is signed with 15 effective bits at radix 12. Each observed signed 16-bit `8W1C16B` output used radix 13 and scale bits `0x3fa90a99`. Each batch observed 20 nonzero and 28 zero results. The device and the compiled simulator represent the positive smoke with transport word 7520.

## Physical timings

Times below are milliseconds from the archived host clocks. USB is measured from send through receive. A unit is one nucleus for burden regression, one window for DNAi and one crop for Spotiflow. Resident-model throughput is the number of units divided by summed durations in the indicated scope. Disk, host preprocessing, segmentation or model loading can change application throughput.

| Measurement | Load | USB median / p95 | USB units/s | Host median / p95 | Host units/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 v2, 2,058 nuclei, Nov 17 | 4.602 | 4.001 / 4.408 | 254.44 | Unrecorded | 144.27 over the measured 14.265 s loop |
| DNAi v3, 27 windows, Nov 20 | 1,423.378 | 111.877 / 112.432 | 8.93 | Unrecorded | 6.65 over the measured 4.062 s window loop |
| Spotiflow general, 63 crops, Nov 20 | 1,757.307 | 57.540 / 57.791 | 17.38 | 67.178 / 68.795 | 14.84 |
| ResNet18 first 48 nuclei, Nov 30 | 1,821.761 | 88.639 / 89.287 | 11.27 | 106.971 / 109.335 | 9.29 |
| ResNet18 repeat 48 nuclei, Nov 30 | 1,870.343 | 88.959 / 89.751 | 11.23 | 102.420 / 123.087 | 9.11 |

R1's loop includes image I/O, packing and prediction. DNAi's loop covers its submitted windows. Whole-field stitching, reconstruction and morphology timing is unavailable in that receipt. Spotiflow host timing ends after spot counting. ResNet18 host timing includes sealed tensor checks, packing, the USB exchange, raw packet preservation and verification. It excludes the one-time preflight and model load. Each ResNet18 batch recorded one successful load. The authenticated launcher calls the loading API once before the case loop. All three recent microscopy reference paths record KL720 `0xAA06244C`, firmware `2.2.0-build.615` and PLUS 3.2.0. The November 17 R1 replay records port 81 and model identity. Its aggregate receipt provides no serial number or firmware revision.

## Evidence identities

| Model | NEF SHA256 | Physical receipt SHA256 |
| --- | --- | --- |
| R1 v2 | `d04f02855a8a82ae7cb5ff48af91eee69c341142d1097469890385bd23ee097b` | `1f33253ae8c801354745d4de71b178fe9c3938b0c0aa0537076b1520bfb90bc7` |
| DNAi v3 | `4b3dfec9a61c99e186dd4b8482fa5b06e6a4958f325ed4a0db0546f1dcab2bfc` | Nov 20 `a1ffd3bedcd97311ce33d681ed3b00aa153bf7472562384297c7078ef0dd4911` |
| Spotiflow general | `dda7486fb693702ec784f3648d20ed195499bc5b038f5ecb72a9856d9a004ca1` | `24a7f6cd7ba0ee7eed42a271e1b7af24f4d537e652516ad6715669f91f87b142` |
| ResNet18 neural16 | `7f1843a62bb5244048f4df977051b6795f7a39320c6be890cc0fdd9a7f92d4ba` | First `0f85edd35b087a5ec4fcfc5a44ddb5078ccefda802200da101e352ba886c7d46`, repeat `6de7e989966739b975ed8a289239fb52905159c2369ff3c06673e19a431c9cc7` |

The November 20 manifest SHA256 is `3f14566649ebebc6dbf0c170fada28744c41ed4ec3622f1e6f142e9affe318ce`. Its Git bundle for source `fa5047fd20c104de98f62ad39641a17fee1489dc` and all 12 frozen evidence copies were rehashed. The separate ResNet18 execution source is `2d043a7bf893f046dacb5123e331a64b791f58a5`. Its passing two-batch repeatability receipt SHA256 is `b16dd458e8cf8ce70bad400bce7a16faa72458a1cb0f3c2e949f4769997006cb`.

Under the external data root, `milestones/resnet18_four_model_20261130/four_model_manifest.json` binds 397 named evidence entries by relative path and SHA256. Its SHA256 is `eeca18f1958072c3967b192988bbad079d1ad33864584965f50f7b04e72b2a66`. It covers the model and compiler evidence, individual archived packets, captured source identities, original qualification reports, timestamps, measurements, and offline replay receipts. The frozen R1 replay recorded the launcher and worker source hashes. The DNAi reconstruction source was `fcf20c7d6eb385675ff7d07da4fdf471589ce0cf`. The binary weights and scientific outputs remain at their original locations. Recovery after disk loss also requires independent copies of the external files.

## Reproduce on the Windows host

From this campaign checkout, use the following commands with the original data installation. A new destination protects previous outputs. The offline R1 check reopens the previously frozen smoke tensor, BIE result and measured physical scalar. It rechecks the full-panel aggregate receipt without reading historical holdout images or labels. DNAi's archive verifier authenticates all 27 original raw packets and logits. Spotiflow's replay regenerates the points and counts from the archived simulator words. The external four-model verifier also authenticates physical Spotiflow output archives and both ResNet18 batches.

```powershell
$base = 'D:\radiation-edge-ai-data'
$milestone = Join-Path $base 'milestones\resnet18_four_model_20261130'
$science = Join-Path $base 'envs\nasa39\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path .\src).Path
$index = Join-Path $milestone 'four_model_manifest.json'
if ((Get-FileHash $index).Hash -ne 'EECA18F1958072C3967B192988BBAD079D1AD33864584965F50F7B04E72B2A66') { throw 'Unexpected milestone index' }
$sealed = Get-Content -Raw $index | ConvertFrom-Json
foreach ($field in $sealed.evidence.psobject.Properties) {
    $item = $field.Value
    $root = if ($item.root -eq 'data') { $base } else { (Resolve-Path .).Path }
    if ((Get-FileHash -LiteralPath (Join-Path $root $item.path)).Hash -ne $item.sha256) { throw $field.Name }
}
& $science -B .\scripts\windows\run_dnai_hardware_baseline.py --data-root $base --verify-archive
.\scripts\windows\run_spotiflow_kl720.ps1 -DataRoot $base -ReplaySimulator -Out (Join-Path $base ('scratch\spot_replay_' + [guid]::NewGuid()))
.\scripts\windows\run_resnet_neural16_kl720.ps1 -DataRoot $base
& $science -B (Join-Path $milestone 'reference_paths\verify_four_references.py') --repo (Resolve-Path .) --data $base --milestone $milestone --out (Join-Path $milestone ('verified_' + [guid]::NewGuid() + '.json'))
```

The original acquisition commands and prerequisites are in the [R1 quickstart](NASA_LOCAL_NPU_QUICKSTART.md), [DNAi v3 replay](DNAI_V3_KL720_REPLAY.md), [Spotiflow replay](SPOTIFLOW_RUNTIME_RECOVERY.md) and [ResNet18 guarded launcher instructions](NASA_RESNET18_NEURAL16_WINDOWS.md). The combined repeatability receipt preserves the exact command used twice, with the authenticated positive smoke receipt SHA256 `4157c1aa0a470d8607dd090ad78b9a009f99fa8b6f966d0896019e73531d38ff`.
