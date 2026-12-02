# Reproduce the Windows efficiency campaign

## Scientific and operator boundaries

The benchmark invokes the application’s ordinary research-input entry points in fresh processes. The resident runner reuses the released scientific preparation, qualified model, reconstruction and export code for the same complete image inputs. Each acquired field or crop is authenticated against its own backend. The stable installation does not need to be restaged to run this campaign. PRs #62–65 were merged in main revision `3da0647a9a9d13bbc3ea1edc846560aa93e39e0a`. All six jobs passed on that merged revision. [Merged CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46794437656) · [Frozen scope and outcome definitions](KL720_EFFICIENCY_PROTOCOL_20261202.md).

The historical physical qualification used commit `8f4da80baae67841e86b30b4717fa1680c588c0d`. The installed commit was `98b66fa75165c97bb325bbefd2a3ab90d2f857ed`. The isolated source for all 213 scheduled trials was `e07bd04d5fbff9c83e61f8a64b4bbba00350fa78`. The separate mission harness at `ffafbeb3bd8c3b45fb3ecf53a3fd84a5028b2ae4` binds each assay group to the same registered scientific environment it used in the primary experiment. Its preceding single-interpreter plan was superseded before any mission replay. The frame identities, arrival times, group and restart policy were identical in both plans. The replacement plan has SHA256 `db958f96d46a9d0a5ace093e9f5858d9663ca13183e20c5ebdface1f8b93d4a1`.

The two NASA burden estimators share eight training crops. Spotiflow uses eight different training crops and their masks, DNAi uses one nine-window training field, and the TIFF ingestion task uses another eight masked crops. The [ordered case inventory](evidence/efficiency_20261202_membership.csv) lists all 25 distinct cases, source identifiers, recorded metadata and 49 file paths and digests. Repeated acquisitions count as technical work.

## Measured answer

The 213 scheduled arms completed 1,776 verified inference events (1,698 crops and 78 complete nine-window fields) and 456 verified companion ingestions. Each backend executed 1,200 neural calls. Every inference event passed its own deployed or FP32 reference. The three companion-only arms contribute TIFF processing only. The largest primary median KL720 memory footprint was 3,296 MiB of peak job commitment, on resident DNAi. No compatible calibrated whole-system meter was present, so energy per acquisition remains **unmeasured**.

| Model | Workflow | Latency, s | Valid acquisitions/s | Core-s/valid acquisition | Peak committed MiB |
|---|---|---:|---:|---:|---:|
| NASA R1 v2 | fresh | 0.581 / 2.537 | 1.723 / 0.394 | 0.516 / 0.977 | 654 / 1272 |
| NASA R1 v2 | resident | 0.185 / 0.341 | 24.670 / 12.631 | 0.057 / 0.051 | 655 / 1271 |
| ResNet18 INT16 | fresh | 0.852 / 3.449 | 1.173 / 0.290 | 0.773 / 1.508 | 756 / 1365 |
| ResNet18 INT16 | resident | 0.268 / 0.819 | 17.248 / 5.736 | 0.094 / 0.063 | 754 / 1360 |
| Spotiflow general | fresh | 8.748 / 7.880 | 0.114 / 0.127 | 8.875 / 7.570 | 1687 / 2293 |
| Spotiflow general | resident | 2.858 / 4.895 | 2.470 / 1.446 | 1.373 / 2.643 | 1704 / 2295 |
| DNAi v3 | fresh | 20.557 / 23.570 | 0.049 / 0.042 | 34.648 / 22.336 | 2858 / 3108 |
| DNAi v3 | resident | 16.341 / 21.040 | 0.115 / 0.089 | 22.348 / 12.906 | 2943 / 3296 |

Cells give CPU / KL720. Primary values are medians of eight counterbalanced blocks. Fresh latency is one complete acquisition through process exit and external verification. Resident latency is the median of the within-block median arrival-to-verified delay with eight simultaneously scheduled crops, or two nine-window DNAi fields. Throughput divides valid events by the full fresh or resident service interval. Peak committed memory covers the full Windows job lifetime, including startup. All cells have zero contract failures. The [per-arm measurements](evidence/efficiency_20261202_blocks.csv) and [full paired results](evidence/efficiency_20261202_results.md) include absolute and relative effects, workload-size comparisons, prepared-stage timings, per-session memory and deadline counts.

- **H1, useful throughput.** Fresh Spotiflow was faster on KL720 in all eight pairs. Its median paired KL720/CPU throughput ratio was 1.118 (1.078–1.223). Both NASA models and DNAi were slower in every fresh pair. CPU had higher median resident throughput on all four routes. The resident R1 interval included 1 (0.380–1.180). The other three resident intervals were entirely below 1. No tested size changed the direction of the median ratio within the same model and workflow.
- **H2, host CPU cost.** The median paired KL720/CPU core-seconds per acquisition fell to 0.641 for fresh DNAi and 0.567 for resident DNAi. Their respective paired intervals were 0.582–0.670 and 0.522–0.588. Fresh Spotiflow used less host CPU and resident Spotiflow used more (ratios 0.854 and 1.941). Fresh NASA consumed more host CPU on KL720. Resident ResNet saved host CPU (0.706, 0.481–0.740); the resident R1 median was 0.888, with an upper interval endpoint of 1.000. The eight-block intervals reported here are 99.22% nonparametric sign intervals. Additional size comparisons have three blocks and report observed ranges.
- **H3, concurrent TIFF ingestion.** At the illustrative half-second cadence/deadline, concurrent CPU inference missed 19/72 deadlines versus 41/72 with KL720. Companion previews missed 1/72 and 2/72, respectively. Across the three blocks, median scheduled-to-verified inference p95 was 2.082 s for CPU and 4.024 s for KL720. Median companion p95 was 0.051 s for CPU and 0.185 s for KL720. The companion-alone baseline missed 3/72 deadlines; inference alone missed 17/72 on CPU and 37/72 on KL720. This replay showed no companion responsiveness benefit at that cadence.
- **H4, sustained acquisition.** Each of four real 20-minute runs completed 60 crops and 60 TIFF ingestions at a 20 s interval. KL720 met 120/120 five-second inference deadlines and CPU met 119/120. All 240 companion events met their deadlines. The first crop in one CPU session took 10.306 s including 10.138 s of preprocessing. Session CPU costs were 80.41 and 80.30 core-s for CPU, and 163.58 and 163.23 for KL720. Sampled working sets ranged up to 419.4 MiB for CPU and 343.1 MiB for KL720; full-job peak committed memory was larger with KL720. These two pairs describe this short replay and its startup behavior.
- **H5, energy.** No calibrated common-boundary energy observation was available. CPU core-seconds, wall time and advertised accelerator performance do not determine joules or battery endurance. Camera, illumination and motion hardware were outside this workstation study.

## Rebuild tables without the accelerator

From a checkout of the published analysis revision, the standard-library reader regenerates the tables directly from the 213 public rows. It checks the measured numerator and denominator for every qualified arm. Its output destination must be new.

```powershell
$py = 'D:/radiation-edge-ai-data/envs/nasa39/Scripts/python.exe'
$output = Join-Path $env:TEMP ('efficiency-' + [guid]::NewGuid().ToString('N') + '.md')
& $py -B scripts/analysis/efficiency_public_digest.py report --blocks docs/evidence/efficiency_20261202_blocks.csv --out $output
if ($LASTEXITCODE) { throw 'Reader regeneration failed.' }
Get-FileHash -Algorithm SHA256 -LiteralPath $output,docs/evidence/efficiency_20261202_results.md
```

The portable CSV SHA256 is `e5dfc9dfc299a4ccf98daff699d9a3a8b2ef9b4d7933c541cd6b7fa232114e68`. The normalized event, pair, preview and memory tables were also regenerated from the local receipts. The file `scratch/efficiency_lssr_20261202/analysis01/manifest.json` records their digests. To reconstruct those tables in a new directory on this workstation, use the following commands in the **integration** checkout. The measured source listed in the next section is used for physical reexecution.

```powershell
$campaign = 'D:/radiation-edge-ai-data/scratch/efficiency_lssr_20261202'
$py = 'D:/radiation-edge-ai-data/envs/nasa39/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$schedule = "$campaign/frozen01/schedule.json"
$seal = 'd43a70678f1a4b2b51da17062133d9c78011619b0aa5f02cd43403e82b0e5f20'
$new = Join-Path $campaign ('offline-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/analysis/efficiency_campaign.py analyze --schedule $schedule --sha256 $seal --campaign-root $campaign --out $new
if ($LASTEXITCODE) { throw 'Receipt analysis failed.' }
& $py -B scripts/analysis/efficiency_public_digest.py pack --analysis $new --schedule $schedule --out "$new/public_blocks.csv"
if ($LASTEXITCODE) { throw 'Public table verification failed.' }
```

## Physical reexecution on this workstation

Use the configured data root, a connected, identified KL720 and the previously qualified local assets. Recover the exact public acquisition files, registered ONNX graphs and raw reference journals from their named locations. The named PLUS version, proprietary DLLs, scientific environments, licensed NEFs, vendor comparison receipts and source archives are dependencies. An inventory can identify a missing dependency; restoration from independent storage has not been verified.

The commands below use the retained Windows checkout to verify the original frozen schedule and reopen its ledger. `check` authenticates inputs and references. `run` skips authenticated completed reservations under that ledger. It starts physical work only for eligible pending assignments. To collect a new campaign, create a separate external root, build its journals and frozen schedule there, and retain the resulting new SHA256 before beginning its comparison. Keep the stable application and earlier outputs out of the new directory.

```powershell
$source = 'C:/Users/yul03/Projects/radiation-edge-ai/.cache/worktrees/measured-efficiency-20261202'
$data = 'D:/radiation-edge-ai-data'
$campaign = "$data/scratch/efficiency_lssr_20261202"
$py = "$data/envs/nasa39/Scripts/python.exe"
Set-Location -LiteralPath $source
$env:PYTHONPATH = (Resolve-Path src).Path
$schedule = "$campaign/frozen01/schedule.json"
$seal = 'd43a70678f1a4b2b51da17062133d9c78011619b0aa5f02cd43403e82b0e5f20'
& $py -B scripts/analysis/efficiency_campaign.py check --schedule $schedule --sha256 $seal --campaign-root $campaign
& $py -B -u scripts/analysis/efficiency_campaign.py run --schedule $schedule --sha256 $seal --campaign-root $campaign
```

The original preparatory commands used `freeze_efficiency_inputs.py --data-root $data --out "$campaign/refs01"` and `freeze_efficiency_schedule.py --data-root $data --campaign-root $campaign --out "$campaign/frozen01"`, under `scripts/analysis`. Each builder requires a new destination. Its `--help` describes the arguments. The schedule includes local paths. Relocation changes its digest and creates a new trial series. The measured reference index and event schedule are identified in the protocol.

The [input identity builder](../scripts/analysis/freeze_efficiency_inputs.py), [released CPU/USB dispatcher](../src/radiation_edge_ai/research_workflow.py), [resident acquisition runner](../src/radiation_edge_ai/efficiency_events.py) and [Windows process observer](../src/radiation_edge_ai/efficiency_accounting.py) separate input identity, model execution, recorded activity and external verification. The fresh scientific and PLUS processes stay inside the measured job. Windows driver and whole-workstation activity outside that tree remain outside process CPU cost. No whole-computer network tracing or system-energy measurement was performed.

## Physical mission and restart

Each trace scheduled six acquisitions. Five complete inputs arrived and passed their own backend's frozen scientific checks. One Spotiflow frame was explicitly unavailable. Each trace met the illustrative 15 s deadline on all five delivered inputs.

| Trace | Elapsed through local packet (s) | Model loads / switches / uploads | Longest ready-to-dispatch wait (s) | Largest sampled host working set at group boundaries (MiB) | ZIP bytes |
|---|---:|---:|---:|---:|---:|
| CPU, uninterrupted | 15.290 | 3 / 2 / 0 | 8.981 | 415.84 | 2,240 |
| CPU, interrupted | 14.665 | 3 / 2 / 0 | 8.459 | 416.69 | 2,240 |
| KL720, uninterrupted | 15.607 | 3 / 2 / 3 | 7.205 | 339.99 | 2,220 |
| KL720, interrupted | 16.432 | 3 / 2 / 3 | 8.099 | 340.62 | 2,220 |

The uninterrupted physical run spent 1.226, 1.763 and 1.367 s uploading the R1, Spotiflow and R1 models. The interrupted path spent 1.243, 1.733 and 1.213 s on the corresponding uploads. The memory column uses six snapshots of the scientific process and its live worker per trace. The primary benchmark also measures full-job peak committed memory. The [independent restart verifier](../scripts/analysis/verify_efficiency_resume.py) authenticated all four group/packet chains and the saved stop checkpoints. Stop to next group launch was 3.384 s for CPU and 2.317 s for KL720, including the planned two-second pause.

Across modes within each backend, all five scientific outputs and packet bytes matched on restart. The CPU packet SHA256 was `2d598437941e927074184a345fb2ea1628f6ef7e5c8a9ba8b2f1341f3c9df401` and the KL720 packet SHA256 was `8ac4502d5d4ac89c4d921b44d2948d0a91e961a9100af3017a55c04d308fa9dc`. Each trace received 327,889 scientific input bytes. Both backends reduced the local payload by retaining measurement/provenance records and two point tables. No radio was used. The first Spotiflow frame had 25 spots on each backend and 14 CPU versus 15 KL720 spots within its target nucleus. R1 also retained its known FP32/device differences. The historical CPU-only mission used its own virtual clock and remains a separate dataset.

The hardware configuration and local packet policy used for the R1 → Spotiflow → R1 mission are also sealed. From the integration checkout, these PowerShell commands use the registered run environments, restart after the first group for the interrupted arm, and compare both modes. Set `$destination` to a **new** directory when reexecuting. The archived collection used the name `mission01`.

```powershell
$data = 'D:/radiation-edge-ai-data'
$campaign = "$data/scratch/efficiency_lssr_20261202"
$py = "$data/envs/nasa39/Scripts/python.exe"
$plus = 'C:/Users/yul03/venvs/kneron720/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$mission = 'scripts/analysis/efficiency_mission.py'
$plan = "$campaign/frozen01/mission_registered_runtimes.json"
$seal = 'db958f96d46a9d0a5ace093e9f5858d9663ca13183e20c5ebdface1f8b93d4a1'
$destination = "$campaign/mission_reexecution_01"
if (Test-Path -LiteralPath $destination) { throw 'Choose a fresh destination.' }
foreach ($assignment in @('cpu_complete','kl720_complete','kl720_interrupted','cpu_interrupted')) {
    $backend, $mode = $assignment.Split('_')
    $options = @('run','--data-root',$data,'--plan',$plan,'--plan-sha256',$seal,'--backend',$backend,'--mode',$mode,'--out',"$destination/$assignment")
    if ($backend -eq 'kl720') { $options += @('--execute','--plus-python',$plus,'--port','81') }
    & $py -B $mission @options
    if ($LASTEXITCODE) { throw "Mission failed at $assignment (exit $LASTEXITCODE)." }
}
& $py -B $mission compare --data-root $data --plan $plan --plan-sha256 $seal --cpu-complete "$destination/cpu_complete" --cpu-interrupted "$destination/cpu_interrupted" --kl720-complete "$destination/kl720_complete" --kl720-interrupted "$destination/kl720_interrupted" --out "$destination/comparison.json"
if ($LASTEXITCODE) { throw 'Mission comparison failed.' }
```

## Offline mission audit

To verify the retained restart checkpoints without connecting hardware, run this command from the integration checkout. It checks the successful four-trace comparison, interrupted state, elapsed delay, registered runtime and packet membership against the recorded bytes. Use a fresh output name.

```powershell
$destination = "$campaign/mission01"
$comparison = "$destination/comparison.json"
$comparisonSeal = '9d4546156b0fd2e64337524f7906e18d8d8ceea9e81b53d66c3b8950be277331'
& $py -B scripts/analysis/verify_efficiency_resume.py --plan $plan --plan-sha256 $seal --comparison $comparison --comparison-sha256 $comparisonSeal --cpu-complete "$destination/cpu_complete" --cpu-interrupted "$destination/cpu_interrupted" --kl720-complete "$destination/kl720_complete" --kl720-interrupted "$destination/kl720_interrupted" --out "$destination/recheck-$([guid]::NewGuid().ToString('N')).json"
if ($LASTEXITCODE) { throw 'Independent restart audit failed.' }
```

## Camera and microscope requirements

| Evidence category | Current evidence | Remaining requirement |
|---|---|---|
| Measured on the named Windows host and USB KL720 | Released local CPU, physical accelerator, data contracts, measured staging, reconstruction, exports, event receipts and host resources | Preserve identity of the acquired channels, mask/target, scale and assay-specific processing on another instrument. |
| Evaluated by paced replay | Stored original microscopy inputs are made available on a real elapsed schedule; complete image/channel/mask membership precedes the ready marker. Local QC, output, concurrent ingestion and optional later packet generation can be exercised. | Capture-to-result was unavailable. The first possible measurement is from complete simulated arrival. Reference images retain earlier sample preparation and crop selection. |
| Requires a compact host and compatible instrument | Windows PnP enumerated an integrated webcam and a Tobii sensor. Neither supported these assays in the established workflow. | Capture a complete native microscopy acquisition with known exposure, focus, channel alignment, bit depth and scale. Test OS/CPU and exact PLUS runtime, USB link, RAM/storage, thermal duty cycle and power delivery on the specified small host. Test upstream segmentation/cropping and masks if they are to become part of the system. |

The immediate proposed system connects a compatible microscope or camera to a host and an external KL720. An integrated camera NPU requires board interfaces, sensor control, firmware, memory, power design and thermal verification of its own. An actual compact-host/instrument study should start with one channel-complete sample against a matched reference, progress to a declared duty cycle and measure the entire declared power boundary if energy is an endpoint. The official C and Python support tables describe different software/platform combinations. [Kneron PLUS C dependencies](https://doc.kneron.com/docs/plus_c/introduction/install_dependency/) · [Kneron PLUS Python dependencies](https://doc.kneron.com/docs/plus_python/introduction/install_dependency/).
