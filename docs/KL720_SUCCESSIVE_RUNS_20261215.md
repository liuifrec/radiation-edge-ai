# Consecutive KL720 runs on Windows

15 December 2026 · Local branch `codex/host-profile-20261215` · baseline `81ed4d21333000b36b693bbbc621569b5c100e8b` · measured app `00328dd990657c6dea4e77dd11841bbfada74fb7`

**All 12 distinct-image pairs finished faster with identical scientific outputs.** Cold DNAi was slower and resident DNAi used more memory. Both arms ran on the KL720. These timings compare the two revisions above. The [staged physical checks and final Tk fix](KL720_DEVELOPMENT_CANDIDATE.md#what-was-verified-on-december-15) came later. The permanent installation remained unchanged.

## Everyday use

From the root of the current checkout on a configured workstation, run the following.

```powershell
.\Start-KL720-Workspace.cmd
```

Choose **Research inputs**, model and **KL720**. Leave **Keep KL720 loaded** checked. Select a named example or compatible images, check inputs and run. Inspect measurements and overlays, then submit a different batch. Look for the same session, zero additional uploads and fresh replies. **Release KL720** frees the device. See the [operator guide](RESEARCH_WORKSPACE.md).

The timed baseline already included the DNAi startup changes, packet preparation and reconstruction cache. Each baseline batch started the runtimes and uploaded the model. The revision retains the scientific host and an exclusive PLUS process across submissions. Each job binds its plan, NEF and decoder to numbered replies and hashed files. Only one job runs at once, with at most one input prepared ahead. A route change, cancellation or failed request retires the session. No automatic retry or CPU fallback occurs.

## Matched results

Baseline → revision medians. Paired effects are revision minus baseline, with observed range. One DNAi field takes nine physical calls and one Spotiflow crop takes one. Distinct DNAi throughput rose from 0.788 to 2.625 windows/s. Rates are medians of reciprocal latencies.

| Work and condition | Pairs | Seconds to verified export | Paired change in s [range] | Valid units/s | Tree CPU core-s | Peak committed MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DNAi cold | 2 | 14.607 → 14.841 | +0.234 [+0.228, +0.240] | 0.0685 → 0.0674 | 12.58 → 11.95 | 3353 → 3510 |
| DNAi distinct | 6 | 11.420 → 3.429 | −7.687 [−9.396, −7.587] | 0.0876 → 0.2917 | 9.34 → 2.09 | 3355 → 3568 |
| DNAi repeat | 2 | 11.534 → 3.305 | −8.229 [−8.622, −7.836] | 0.0867 → 0.3032 | 9.45 → 2.15 | 3355 → 3569 |
| Spotiflow cold | 2 | 18.204 → 7.588 | −10.616 [−20.776, −0.456] | 0.0798 → 0.1318 | 8.90 → 7.00 | 2921 → 2923 |
| Spotiflow distinct | 6 | 8.123 → 0.493 | −7.630 [−7.889, −7.310] | 0.123 → 2.029 | 7.72 → 2.85 | 2922 → 2924 |
| Spotiflow repeat | 2 | 8.072 → 0.503 | −7.569 [−7.618, −7.520] | 0.124 → 1.991 | 7.66 → 2.70 | 2922 → 2926 |

Each route had two counterbalanced session blocks. Each version processed five consecutive submissions per block. Baseline went first in block one and revision went first in block two. The six distinct-image pairs per route were clustered within these two blocks, with three pairs per block. Each arm processed a first image with an empty application cache, followed by three different images and one repeat. Baseline retained its disk cache. Windows file caches were uncontrolled. Baseline Spotiflow cold runs took 28.371 and 8.038 s, including a first preparation of 20.051 s. Both are retained. Two pairs cannot establish typical cold savings.

The ratios of median elapsed times for distinct inputs were **3.33× for DNAi** and **16.48× for Spotiflow** (baseline median divided by resident median, using unrounded seconds). Taking the median of the individual paired ratios instead gives 3.22× and 16.40×. The older CPU comparisons and the later delivery checks are separate experiments.

Timing starts at job creation in a ready workspace and ends after the independent checks of exported results, including source and NEF identity, raw replies, decoded arrays, measurements, overlays and available deployed references. Baseline process exit is included. Launcher startup, discovery, input selection, human review and explicit session teardown are outside the boundary. Windows job accounting includes descendant CPU and verification. Sampling private committed memory at a requested 10 ms interval can miss short peaks. The paired DNAi distinct peak increased by 212 MiB. These are technical comparisons on one PC. No silicon occupancy, CPU inference advantage, whole-system power or energy was measured.

### Median stage times for distinct inputs in milliseconds

| Pipeline | Host entry | PLUS import | Host prep | Tensor read | Pack | Connect | Upload | USB send/receive | Decode | Reconstruct | Other export | Final audit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNAi | 467 → 0.7 | 56 → 0 | 3088 → 378 | 143 → 149 | 39 → 46 | 308 → 0 | 1431 → 0 | 1009 → 1022 | 81 → 81 | 1223 → 275 | 1509 → 507 | 418 → 421 |
| Spotiflow | 376 → 1 | 62 → 0 | 4336 → 132 | 1.2 → 0.8 | 0.8 → 0.7 | 302 → 0 | 1747 → 0 | 59 → 58 | 3.6 → 2.3 | 6.4 → 3.0 | 72 → 45 | 49 → 58 |

Preparation includes lazy imports. Setup and some packet work overlap other stages. USB includes transfers. DNAi packing and USB time rose slightly. The major savings came from setup and avoiding uploads. Every condition's stage measurements and paired ranges appear in `matched01/metrics.csv`.

Each cold DNAi arm had ten compiler misses. Revised median setup took 1,021 ms, compilation events 3,855 ms and publication 96 ms. Baseline had 33 disk hits on six distinct fields and ten on two repeats with no warm misses. The revised host already had ten signatures, with no new compilation or disk lookup on any subsequent field. Transform and stitching-weight setup each missed once per session and hit once per subsequent field. No input-dependent image data, predictions or exports were cached. The [cache audit](DNAI_CACHE_AUDIT_20261215.md) covers invalidation and corrupt entries. Offline replay reproduced the archived 21 fields, 189 windows and 183 fibers cold and warm.

## Physical checks

| Qualified route | Completed calls | Connections and uploads | Check |
| --- | ---: | ---: | --- |
| NASA R1 v2 | 4 | 3 | Deployed reference, same-session repeat, cancellation before send and subsequent reload. Includes the verified first run before a console encoding failure. |
| ResNet18 INT16 | 1 | 1 | Fresh session on model switch, deployed reference matched. |
| Spotiflow general | 24 | 13 | 20 matched-comparison calls and four in the workspace demonstration, all with deployed witnesses. |
| DNAi v3 | 180 | 12 | 20 fields, nine windows each. The registered field matched its deployed reference. Six other fields had exact paired agreement. |
| Total | 209 | 29 | Every completed call had a correlated reply. Cancellation added zero calls. |

For each model, baseline uploaded twice cold, six times for distinct inputs and twice on repeats. Revision uploaded twice cold only. Both arms produced 100 verified replies. Checks covered packed inputs, headers, raw file integrity, decoded tensors and scientific exports including overlays. Run metadata was excluded from scientific comparisons. Agreement does not establish biological accuracy.

The development launcher found the KL720 on USB port 81. A hidden Tk test drove the actual controls with automated confirmation and preference writes disabled. Session `e781d07ae2b04af093d5d564e73e247c` processed Spotiflow crops 02983 and 02992 (replies 0–1) then 02608 and 05214 (2–3) on one upload. All four overlays opened. The first result reopened and the session released.

## StarDist qualification

The original v5 training failure stands. Measured layer 42 plus ideal layer 87 rounding passed all four training witnesses. Twenty-three complete FP32 cuts kept every live skip and reproduced untouched outputs bitwise. Each of 92 signed captures matched native float decoding within tolerance. These hybrid graphs are diagnostic only.

Differences above one step were present at the first tap, 42. At 44 the first field’s maximum probability error rose from 0.02 to 0.45 and radial p95 error from 0.08 to 0.12 px. Instances went from 12/12 to 11/12 with one extra and two missing matches. Field 4 already had one extra and one missing match at 42 despite equal counts. No cut crossed a radial-error limit.

Layer 83 was the only eligible 8-bit precision target. The merge at 81 added zero errors above one step. The next interval added 22,479–24,831 per field. Field 7 mean-area error rose from 4.926% to 5.182%, crossing 5%. V6 widened this activation from 8 to 15 bits. Its target weights remained 8-bit.

At the earlier 42–44 interval most deviations were in range. A four-field convolution proxy found mean perturbations of 2.07–2.73 steps with 8-bit weights versus 0.007–0.0091 with 16-bit. The 8-bit proxy was farther from actual signed activations than FP32, so it cannot establish vendor causation. V7 changed the weight request alone. The target convolution widened from 8 to 15 bits. The layer table recorded 30 entries at 15 bits, 29 at 8 and one without weights.

Both trials used the identical parity-checked graph, fresh full-neural placements, unchanged INT8 interfaces, all eight descriptor checks, the same twelve training tensors and the original decoder and limits.


| Training screen | Fields passing all limits | Predicted / reference | Matched | Count error ≤ 2% | Instance F1 ≥ 0.98 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V5 historical | 6/12 | 211 / 219 | 208 | 3.65% | 0.96744 |
| V6 datapath | 2/12 | 223 / 219 | 211 | 1.83% | 0.95475 |
| V7 weights | 5/12 | 212 / 219 | 211 | 3.20% | 0.97912 |

**Both trials failed.** V7 had one extra and eight missing instances versus the frozen FP32 ancestor. It improved pooled F1 but passed fewer fields than v5. The evidence points to accumulated activation errors affecting instance reconstruction. It does not establish a single faulty operator. No new holdout readout, NEF acceptance, hardware upload or registration followed. Any compiler-emitted NEF is unqualified.

**Next experiment**. Capture v7 layers 42, 44, 81, 83 and 87 on the same four training witnesses. Compare signed activations and FP32 suffix outputs against the existing v5 captures to test whether the early 42–44 error persists and whether it predicts the lost instance on field 4. Keep all decoder thresholds and memberships fixed.

## Evidence and reproduction

The campaign workstation keeps the original evidence under `D:\radiation-edge-ai-data\scratch\kl720_successive_20261215`. The comparison driver requires the original measurement checkout and exact source bytes. The local checkpoint identifies that checkout. On an idle workstation with exclusive KL720 access, the following starts a fresh 40-job comparison and regenerates the tables. Omit `-Execute` to check the archive offline.

```powershell
$evidence = 'D:\radiation-edge-ai-data\scratch\kl720_successive_20261215'
$measured = (Get-Content -LiteralPath "$evidence\checkpoint-final.json" -Raw | ConvertFrom-Json).worktree
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$measured\scripts\windows\compare_successive_kl720.ps1" -Execute
```

* `protocol.md`, `matched01/protocol.json` and `panel/manifest.json` bind the schedule, code and file and decoded-pixel identities. DNAi used V0 training fields 1135 and 0000–0005. Spotiflow used development crops BPSR1V2D 02983, 02992, 02608, 05214, 05215, 05221 and 05222.
* `matched01/{paired,acquisitions,arms,requests,metrics}.csv` contains the measurements. `physical-audit.csv` includes controls. See `demo01/verified.json`, `guard01.log`, `guard02.log` and `final-panel/panel-{cold,warm}.json`.
* `coupled-v5.json`, `stardist-cuts.json`, `boundaries.csv`, `candidate-choice.txt`, `weight-control.json`, `decoder-v{6,7}/descriptor.json`, `v{6,7}-training/training.json` and `star-{fields,summary}.csv` preserve the fixed four-field diagnosis and both decisions.

**Validation.** The integrated offline suite recorded 1,061 passes, 44 skips and no failures (`offline.xml`). Separate focused runs in the scientific and PLUS environments passed 29 DNAi, 13 Spotiflow, 3 PLUS and 37 StarDist tests, including the new controls. These overlap the general suite. Other optional dependencies and external fixtures remain skipped. Changed Python files passed the repository CI lint selection. The comparison ran through the frozen Python driver. The PowerShell wrapper was checked offline without repeating physical work.
