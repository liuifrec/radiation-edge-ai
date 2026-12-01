# Matched research acquisitions on CPU and KL720

On December 1, 2026, the Windows research workspace processed the same eight paired FITC/DAPI training acquisitions through the original FP32 CPU models and the deployed R1 v2 and female-fold ResNet18 models. Both research-input routes passed their physical reference checks. On this workstation, the CPU completed all six paired batch trials faster. The integrated Spotiflow worker stopped before inference. Its original 63-crop physical qualification remains source-bound. [Earlier four-pipeline qualification](FOUR_MODEL_KL720_MILESTONE_20261130.md)

## Protocol and membership

The one-crop smoke used the original archived source release `76b3b80` and its prospectively hashed offline preflight. The launcher verified nucleus `BPSR1V2D_01501`, the registered NEF and packed tensor, uploaded once, and received signed word **7520**. Both PLUS decoding and the exported measurement gave **0.6950960159301758**. The complete raw response matched the original SHA256, `782a52f81b04dd94c8430fcbf7d18109c8039d0720735705e0c1f3da8bb80d64`. [Original one-crop procedure](RESEARCH_ACQUISITIONS.md)

The panels were sealed before their new physical results were read. The NASA panel reused training indices 0, 4, 48, 52, 96, 100, 144 and 148 from the original 192-row calibration manifest. The same eight nuclei from four sources were used in both models, in the same order. The Spotiflow candidate panel comprised all 47 previously authenticated training crops with original masks and target labels. [NASA tensor authentication](../scripts/check_burden_acquisition.py) · [Spotiflow membership](SPOTIFLOW_RESEARCH_BATCH.md)

| Route | Frozen engineering comparison | Fresh result at measured commit `25c0ab4` |
| --- | --- | --- |
| R1 v2, INT8 | Each resident scalar versus its corresponding R1 BIE scalar at maximum absolute error ≤ 0.0001. The registered BIE ran in the pinned v0.33.1 container before USB execution. | All eight matched exactly |
| ResNet18, full-neural INT16 | Prepared and packed input plus decoded scalar against its authenticated earlier physical witness, using the registered signed output scale | All eight matched exactly |
| Spotiflow general, full INT16 transport | Two ordered output descriptors, packed input, raw heads and full-crop/target counts versus the original physical panel | One registered NEF uploaded. The descriptor comparison stopped the worker before its first send. No fresh heads, counts or paired timing were obtained. |

The failed Spotiflow worker compared a live Python dictionary with the JSON representation of the archived descriptor. PLUS uses integer keys in indexed descriptor lists. JSON stores these keys as strings. This difference is sufficient to reject an equivalent descriptor. The failed receipt retains the NEF, device, runtime, model ID and version. It does not record the loaded descriptor values, so other differences in this attempt cannot be excluded.

The release candidate serializes ordinal keys for the comparison, preserves ordered heads and typed values, and records the loaded descriptors before the check. An offline reconstruction in the installed PLUS 3.2.0 runtime reproduced the original mismatch on all three archived descriptors. The corrected comparison matched all three in full. The December 2 follow-up subsequently confirmed the corrected adapter with a one-crop smoke and an ordinary 47-crop Windows batch. [Fresh result and receipts](RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs)

## Wall-clock measurements

Each trial launched a fresh application process from the same frozen manifest and ended after that process had written its final measurements and receipt and exited. One ORT session or one resident upload served all eight cases. Trial order was CPU then KL720, KL720 then CPU, CPU then KL720. The protocol specified zero warmups. Every observation is included. Windows 11 ran on a 10-core i9-10900K under the balanced power plan. ORT used its CPU provider with two intra-op and one inter-op threads. The RTX 2070 Super was unused for inference. No other Python experiment or Docker container was running at the pre-trial check. The system CPU-load snapshot was 37%. OS caches and background services were uncontrolled.

| Batch of eight | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: |
| R1 FP32 CPU | 1.077 | 0.685 | 0.693 | 0.693 |
| R1 KL720 | 2.855 | 2.904 | 2.733 | 2.855 |
| ResNet18 FP32 CPU | 1.152 | 1.168 | 1.148 | 1.152 |
| ResNet18 KL720 | 4.538 | 4.291 | 4.303 | 4.303 |

The table below gives median stage times in milliseconds per batch. CPU initialization includes registered model checks and session construction. PLUS import and DLL verification, USB discovery/connection and firmware verification, and NEF upload were timed separately. CPU forward covers the FP32 call. Device exchange spans send through receive, including host transport. KL720 input preparation includes staging tensors on disk. Case export includes the host reconstruction and required per-case file writes and hashes. The cold process wall boundary also includes imports, orchestration, aggregate CSVs, the final receipt and process exit. The medians of the component times do not sum to the median wall time. [Unrounded trial and receipt table](RESEARCH_ACQUISITION_TIMINGS_20261201.csv)

| Stage, ms per eight inputs | R1 CPU | R1 KL720 | ResNet18 CPU | ResNet18 KL720 |
| --- | ---: | ---: | ---: | ---: |
| CPU runtime/model initialization or NEF upload | 71.1 | 1206.9 | 336.4 | 1814.6 |
| PLUS import and DLL verification | — | 64.2 | — | 63.9 |
| Device connection and identity | — | 310.6 | — | 304.9 |
| Input preparation | 94.7 | 194.0 | 98.9 | 179.1 |
| Device packing and staging | — | 35.1 | — | 59.4 |
| CPU forward or USB exchange | 7.3 | 28.4 | 156.7 | 712.3 |
| Case postprocessing and export | 95.0 | 190.7 | 113.2 | 223.1 |

For the eight unique nuclei, FP32-to-device mean and maximum absolute latent burden differences were **0.376656 and 0.916093** for R1 and **0.004090 and 0.018429** for ResNet18. The paired differences repeated across all three trials. These models use sample-level mean supervision. The per-nucleus differences describe implementation agreement on this small training panel. Energy and independent biological accuracy were unmeasured.

## Receipts and reproduction

The campaign completed **10 successful uploads and 65 inferences**. The one-input smoke used 1/1, the R1 and ResNet18 qualifications used 2/16, the stopped Spotiflow attempt used 1/0, and six NASA timing batches used 6/48. The device was KL720 `0xAA06244C`, enumerated on port 81, with firmware `2.2.0-build.615` and PLUS `3.2.0`.

The following paths are relative to `scratch/lssr_methods_20261201_rc01` under the external data root. Restoring the local campaign and registered artifacts is required to verify its particular packets and reproduce its tables. The public software and these digests identify the dependencies.

| Record | SHA256 |
| --- | --- |
| `smoke/smoke.json` | `27298c924a9703b14f090fd105e56935e59224a7c9fe5486cf8cff6c4e8de91f` |
| `freeze.json` | `2c1edb98542a6d3153ef4bb8e271b08e13b6e57bd2206752d539a048b1e04dd1` |
| `protocol.json` | `d1871452d67586fac28a32f3d74d10cdbfb840f618b98cc4a55ad1af3fea9882` |
| `r1_reference/r1_bie.json` | `1bb56ddc2133ab7e79a3fdfde9b4b91d587621760d12fb5e2da3940e5cbda397` |
| `r1_qual_usb/receipt.json` | `fbe61041c36109cdef5dd873c63346638cd9ab13af376340ad6cab225c2e6bd1` |
| `resnet_qual_usb/receipt.json` | `a10b5be9a1484d42f39e2979191c5a04e19f345954f85fc1fe09d691ebb77c73` |
| `spot_qual_usb/transport/receipt.json` | `22406c9e337d481168528461ba9bc61aa00b7ad654cc24ed1426b864f26e49d9` |
| `analysis/endpoint_table.csv` | `73447f04d0a90faa7c550d9b10917b9c4301c81315a6f819b896a57274391266` |
| `analysis/summary.json` | `5b21877d5d29af862ce119be0df6abdd6a6e9bcd4ac98669c27f1f74f27b9485` |

For example, verify and compare the first pair without access to a device. The output directory must be fresh. The result contains per-nucleus differences, sample means, and original measurement overlays.

```powershell
$data = 'D:\radiation-edge-ai-data'
$campaign = Join-Path $data 'scratch\lssr_methods_20261201_rc01'
$env:PYTHONPATH = (Resolve-Path src).Path
& "$data\envs\nasa39\Scripts\python.exe" -m radiation_edge_ai.research_compare --data-root $data --left "$campaign\r1_trial1_cpu" --right "$campaign\r1_trial1_usb" --left-sha256 e416bd20b706a7d03483808260100fd6589587519415361b03de34977578b44d --right-sha256 0de498cfe496c87f776f3444a95470abc36791a0b20d1acdc8335c89db7b71a5 --out "$campaign\review_r1_first_pair"
```
