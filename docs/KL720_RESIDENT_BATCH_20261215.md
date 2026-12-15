# KL720 resident batch measurements on 15 December 2026

These are workstation measurements from local research inputs at `729d1e819111f774c3285111b4b711d34e5fc123`. The run used one physical KL720 and the existing registered NEF for each pipeline. The experiment compared two ways of **preparing inputs within one resident batch**. Both load the selected model once. Neither keeps the device open between jobs.

## What changed

The default worker can check the next staged tensor while the current request runs. NASA R1 and DNAi also prepare the registered three-channel packet in that thread. Their first packet must equal the existing packer's bytes. ResNet18 uses its existing neural16 packing. Spotiflow prefetches only the tensor. All PLUS calls, inference numbers and evidence writes stay sequential. An earlier failure stops the next submission. A single tensor uses the direct path.

For a serial control, append `--serial-inputs` to the research USB batch CLI. Keep the model, manifest, runtime and device fixed and supply a fresh output folder. The switch disables both lookahead and the specialized three-channel packet path. The comparisons below measure their combined effect. See the [workspace guide](RESEARCH_WORKSPACE.md) for normal operation.

## Physical checks

Every input passed offline preflight. The live runs authenticated the NEF, ordered tensors and packed bytes, product and reply sequence, saved raw allocations, decoded arrays, measurements and overlays against the corresponding locked KL720 reference. This checks deployment agreement. It adds no independent evidence about biological accuracy.

| Pipeline and batch membership | Pairs | Uploads | Replies matched | Resident loop, ms | Foreground staging, ms | USB exchange share | Launch to exit, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NASA R1 v2, 8 nuclei | 6 | 12 | 96/96 | 105.16 → 86.35 | 34.83 → 8.87 | 26.5% → 32.2% | 2.824 → 2.877 |
| ResNet18 neural16, 8 nuclei | 1 | 2 | 16/16 | 885.34 → 850.91 | 54.34 → 20.34 | 80.6% → 83.4% | 4.305 → 4.439 |
| Spotiflow general INT16, 8 crops | 1 | 2 | 16/16 | 687.48 → 615.89 | 12.88 → 10.49 | 67.4% → 74.9% | 8.481 → 10.325 |
| DNAi v3, 1 field in 9 windows | 1 | 2 | 18/18 | 1469.76 → 2132.31 | 118.54 → 29.69 | 68.8% → 47.4% | 14.330 → 28.177 |

Each arrow shows serial → lookahead, using the median of each mode when repeated. NASA R1 used the same eight inputs in six technical pairs, ordered AB, BA, BA, AB, AB, BA with A serial. After a 244.54 ms raw capture on the fourth reply of B1, four additional balanced pairs were specified. No result was dropped. Serial loops spanned 99.78–182.96 ms and lookahead loops 83.13–331.31 ms. Serial minus lookahead per pair was −148.35, 18.10, −8.41, 24.65, 17.91 and 16.54 ms. The median paired saving was 17.23 ms with four wins. The reduction between the two medians was 17.9%.

Each other pipeline ran lookahead first and serial later. Those single comparisons cannot establish an effect. In DNAi one output save took 724.65 ms with lookahead. Postprocessing and export after USB completion took 19.29 s versus 6.11 s serial. Launch-to-exit times were longer with lookahead for all four routes in this sample. The measurements do not establish a whole-job speedup.

## Reading the timings

- `resident_loop_ms` starts after loading the NEF and includes input work, all replies, saving evidence and closing the preparation thread. It excludes discovery, model upload and the final assay export.
- The displayed USB fraction is the sum of verified `send_receive_ms` divided by that loop for each batch. This includes host calls and transport. It cannot measure internal NPU occupancy, utilization of individual cores, power or energy.
- `pack_and_stage_ms` measures foreground work and waiting. `input_stage_service_ms` times the staging task itself when lookahead is active. The two intervals overlap. Keep them separate. The worker also separates raw capture, decoding and decoded-output saves.
- Launch to exit comes from the desktop workflow launcher. Each run starts a new process. These timings exclude operator interaction.

## Host-only packer replay

The Windows PLUS Python environment replayed the archived serial inputs without opening a device. The baseline used the general registered host packer with a descriptor stand-in reconstructed from the physical receipt. The specialized path received its precomputed factor. Both had to match the original packet hashes. Ten alternating pairs per pipeline excluded disk access, verification hashes, model work and thread scheduling from the timed region. A pass is all eight R1 tensors or all nine DNAi windows. Each arm repeated 32 passes for R1 and 10 for DNAi to reduce CPU clock granularity effects.

| Batch | Median process CPU, ms/pass | Median wall, ms/pass | Lower CPU time |
| --- | ---: | ---: | ---: |
| R1 | 6.84 → 5.37 | 6.84 → 5.67 | 10/10 pairs |
| DNAi | 39.06 → 34.38 | 38.48 → 33.78 | 10/10 pairs |

The reduction between process CPU medians was 21.4% for R1 and 12.0% for DNAi. This isolates packing. It excludes the first-packet cross-check and says nothing about total process CPU or power.

## Local evidence

The campaign folder is `scratch/kl720_resident_20261215` below the data root. It holds `measure.py`, `comparison_extension.txt`, the four offline checks, all 18 batch directories, `pack_cpu.py`, `pack_cpu.json`, `summarize.py` and `summary.json`. The frozen references are under `scratch/efficiency_lssr_20261202/refs01`. The summary includes launch paths, hashes, timing displays, order and individual differences. Run the following offline on this workstation from the measured checkout to recheck the physical evidence and summary. The script requires the original absolute paths and unchanged worker sources.

```powershell
$root = 'D:\radiation-edge-ai-data'
$env:PYTHONPATH = (Resolve-Path src).Path
& "$root\envs\research-workspace\Scripts\python.exe" -B "$root\scratch\kl720_resident_20261215\summarize.py"
```

## DNAi host follow-up

The earlier nine-window observation included an unusually slow output save and long postprocessing. The follow-up changed host reconstruction only. It left the model, registered USB packets, window order, precision and decoder rules intact. The local implementation is `7f48de92c091cdfea1b766fe27983a0632ce9f10`.

### What changed

- The registered DNAi path compares three finite FP32 probability planes directly. Strict comparisons preserve the first-index result of a tie. The stitching weights, accumulation order, morphology, fiber refinement and exports are unchanged.
- On the supported Windows runtime, the KL720 host process can reuse Numba's compiled DNAi postprocessing functions. The cache stores compiled code under the user's local profile. The compiled-code cache contains no sample results. The key covers the processing sources, library versions, Python runtime and compiler settings. The adapter checks the kernel sources and falls back to ordinary execution if the runtime is unsupported, caching was already configured, or setup fails.
- The receipt records `dnai_export_ms` and `dnai_compilation_cache`. The first field includes the one-time setup cost. Cache hits and misses count compiler lookups during this job. They do not count fibers or KL720 requests.

### Controlled replay

The original profile showed imports and Numba compilation in the first process. A second export in that process took 0.84 s, compared with 26.11 s under the profiler on first use. Profiling changes the timings. The controlled comparison used separate unprofiled processes, each preparing the same field before timing export. Host elapsed time begins at the call to export and includes reopening the authenticated replies, validating the original files, decoder work, writing new evidence and output hashes. Disk staging, USB, graph execution, the external comparison and interpreter startup lie outside this interval.

| Training field `train_V0_1135`, 9 windows | Elapsed s | Process CPU s |
| --- | ---: | ---: |
| Initial population of a fresh isolated cache, one run | 15.76 | 7.61 |
| Original at `4b03b76`, median of 4 runs | 5.72 | 9.16 |
| Updated with populated cache, median of 4 runs | 2.61 | 3.98 |

The initial run populated the cache and remains separate from the four prespecified pairs. Each pair used a fresh process per arm. The order was AB, BA, BA, AB with A the original. Paired elapsed savings were 3.12, 3.11, 3.40 and 3.11 seconds. The between-median reductions were 54.4% in elapsed time and 56.5% in CPU time. All four updated runs had five compiler hits and zero misses. The comparison includes both code reuse and the three-class operation. It cannot assign the savings to only one change. It measures technical repetition on the same workstation.

Both empty-cache and populated-cache panel checks matched the archived index for 21 fields, 189 windows and 183 valid fibers. Each checked 22,020,096 pre-morphology labels directly against PyTorch, plus class masks, full stitched probabilities, overlays, fiber CSVs and window records. The checks use the 20 archived physical cases plus one training field, and add no independent biological evidence.

### Separate physical acceptance after the host change

Two jobs ran the same registered training field through the checkout's desktop workflow with DNAi v3. Both used the previously qualified NEF and the same nine windows. Each job loaded the model once and matched 9/9 replies. The input and output hashes, full probability map, class mask, overlay, fiber table and 11 valid fibers agreed with the reference. The window receipts include job-specific timings.

| Observation | First use | Reuse in a new process |
| --- | ---: | ---: |
| Compiled-function cache hits / misses | 0 / 10 | 5 / 0 |
| Reconstruction and export, s | 5.722 | 2.541 |
| Model load, s | 1.406 | 1.432 |
| USB exchange, s | 1.009 | 1.009 |
| Resident loop, s | 1.398 | 1.363 |
| Launch through process exit, s | 13.410 | 10.253 |

The physical pair verifies the two cache states. It is a single ordered observation on a repeated input. The lower whole-job time cannot establish a typical speedup. Host compilation reuse is independent of model residency. The second job still performed its own model upload.

The new local evidence is under `scratch/kl720_host_followup_20261215` in the data root. See `current-first/timing.txt`, `current-repeat/timing.txt`, `timing_plan.json`, `timing_result.json`, `final-panel/panel-cold.json`, `final-panel/panel-warm.json`, `live-plan.json`, `dnai-first-audit.json` and `dnai-reuse-audit.json`. The replay control extracted only the Python sources from `4b03b766a367447a00ca825ab860f825652f11be`. The follow-up totals are two uploads and 18 replies, separate from the original 18 jobs above.
