# Installed Windows application acceptance, 2 December 2026

The desktop shortcut launched the committed application outside the checkout on the Windows workstation. All four research routes passed their deployed-reference checks. The source revision used for acquisition was `8f4da80baae67841e86b30b4717fa1680c588c0d`. The KL720 reported KN 0xAA06244C on USB port 81, firmware 2.2.0-build.615, with PLUS 3.2.0. Each assay loaded one qualified NEF. No prospective biological validation was performed.

| Model | Registered input | Sent / received | Deployed-reference result | Launcher to process exit |
|---|---|---:|---|---:|
| NASA R1 v2 | BPSR1V2D_01501 | 1 / 1 | Signed code 113 and latent burden 4.411438941955566. Absolute difference from deployed BIE was zero | 6.061 s |
| ResNet18 INT16 | BPSR1V2D_01501 | 1 / 1 | Signed word 7520 and latent burden 0.6950960159301758. Offline PLUS replay verified the current packet | 3.672 s |
| Spotiflow general | BPSR1V2D_02983, label 5 | 1 / 1 | All 65,536 signed words matched. Coordinate difference 0 px. The crop contained 25 spots, including 15 in the target nucleus | 26.550 s |
| DNAi v3 | 1__tile_4 at 0.26 µm/pixel | 9 / 9 | All nine window logits, stitched classes and 12 fiber records matched. Independent restitch maximum probability difference was 1.19 × 10⁻⁷ | 120.132 s |

For both scalar models the active output descriptor and signed payload matched. Unused bytes in the 2,608-byte driver allocations differed across acquisitions. Each current allocation and each original reference is preserved under its own digest. The spot and fiber comparisons used the original mask and field geometry. The existing full panels retain their original membership. [Physical profiles, run paths and check digests](../src/radiation_edge_ai/hardware/physical_reference_profiles.json)

## Operator checks

Setup verified the committed source archive, permanent CMD and PowerShell launchers, desktop shortcut, data root and four runtime registrations. A second setup reused the healthy environment. The operator saved the runtime paths in Settings and reopened the application. A process-local override was identified by its variable name. Research input and backend selections survived a switch to Frozen reference and back. The viewer reopened the earlier 47-row result, selected its second overlay and opened its exports. All four new results subsequently reopened from Recent results, including authenticated overlays. Missing input, absent Python and unsupported crop geometry produced explicit errors. [Operator steps](RESEARCH_WORKSPACE.md#run-an-assay)

## Two-image installed profile

The first two registered R1 training acquisitions were BPSR1V2D_01501 and BPSR1V2D_01206. Each backend ran once in its own fresh scientific process. The second image used the resident model. The device produced the two deployed scalars exactly. The CPU reproduced both of its frozen FP32 values. Each backend loaded its model once.

| Timing boundary | KL720 | FP32 CPU |
|---|---:|---:|
| Run button to verified table and overlay | 6.687 s | 4.533 s |
| Launcher to scientific process exit | 6.492 s | 4.264 s |
| NEF upload or CPU model initialization | 1.344 s | 3.337 s |
| Input preparation, first / second | 1,024.6 / 50.3 ms, including staging | 71.6 / 4.7 ms |
| Input packing, first / second | 5.4 / 4.6 ms | — |
| USB send through receive or CPU forward, first / second | 4.05 / 3.67 ms | 28.02 / 0.92 ms |
| Host output preparation and export, first / second | 132.7 / 69.0 ms combined | Scalar reconstruction 0.007 / 0.004 ms |
| CPU case through files, first / second | — | 149.7 / 49.2 ms |

Tk startup through device discovery took 1.087 s in the profile process. KL720 launcher to scientific host entry was 1.570 s. PLUS import took 70 ms and connection and identity checks took 305 ms. The CPU case residual after preprocessing, forward and scalar reconstruction was 50.0 / 43.6 ms for export, file checks and other case overhead. The USB receipt records reconstruction and export under one combined timer. Times overlap across the boundaries shown. This single pair was acquired during other campaign work and describes this workstation. Earlier repeated small NASA batch trials also favored the CPU. Energy was unmeasured. [Earlier repeated trials](RESEARCH_ACQUISITION_RESULTS_20261201.md)

An offline alternating trial compared rebuilding the two post-receive inputs against reusing staged tensors while checking both original channel hashes and tensor identities. The 12 warm pair medians were 11.09 ms and 9.97 ms. The roughly 1 ms difference on a 6.7 s workflow did not justify another disk-read path. For DNAi, the single-field run spent 96.55 s preparing and staging and 12.67 s reconstructing. Previously the first field in its three-field batch took 16.81 s to prepare and the two resident fields took 0.79 and 0.60 s. This variability warrants a cold import profile before changing the released host transform.

## Locate and reproduce

Under the configured data root, the campaign folder is `scratch/installed_kl720_campaign_20261202_r01`. It holds setup, GUI, endpoint and profile evidence. Each physical catalogue entry's `installed_research_smoke` gives the actual result receipt and its deployed-reference check, relative to the data root. Each result folder also holds its plan, transport receipt, allocations, outputs, measurements and overlay. Launcher requests and console logs are under `desktop_jobs`. The campaign control folder records the active installation and artifact inventory. Independent restoration from backup has not been verified.

From the installed source folder, these PowerShell commands recheck two physical outputs offline. Use a fresh report destination for each invocation.

```powershell
$d = 'D:\radiation-edge-ai-data'
$c = "$d\scratch\installed_kl720_campaign_20261202_r01"
$env:PYTHONPATH = (Resolve-Path .\src).Path
& "$d\envs\nasa39\Scripts\python.exe" -B scripts\analysis\check_spotiflow_research_kl720.py --stage smoke --data-root $d --run "$d\research_runs\6047042f6d514c80810b8fc60c158754" --out "$c\spot_recheck.json"
& "$d\envs\dnai311\Scripts\python.exe" -B scripts\analysis\check_dnai_research_kl720.py --stage smoke --data-root $d --input "$d\research_manifests\registered\1__tile_4.csv" --run "$d\research_runs\8deca314a7a84995af2a824dadd963d3" --out "$c\dnai_recheck.json"
```

The retained `verify_installed_burden.py --help` gives the R1 and ResNet offline replay arguments. To repeat a physical smoke, choose the same named example and KL720 USB in the installed app. Each confirmation creates a new result folder. [Installer and source selection](WINDOWS_LOCAL_SETUP.md)
