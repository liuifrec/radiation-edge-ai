# Replay scheduled microscope acquisitions

This development command replays the twelve visits in the [NASA OSD-366
schedule](public_demos/ground_mission_v1.json). Each delivered field supplies
one R1 v2 input and one Spotiflow general input. Visit four at simulated
minute 90 is deliberately missed. The queue records it without loading a file.
It advances the schedule immediately and records real UTC and monotonic times
separately. It neither watches a live microscope nor changes the CPU demo.

## Run a local input check

From the source checkout, use PowerShell with a Python environment containing
NumPy and tifffile. The data root must already contain the qualified model
artifacts, PLUS runtime and registered workstation environments for both routes.
Set `$inbox` to the directory containing the original `fitc`, `dapi` and `mask`
subdirectories. Use a fresh result directory under the external data root.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$data = 'D:\radiation-edge-ai-data'
$inbox = Join-Path $data 'scratch\mission_platform_v2\mission\public_inputs'
$out = Join-Path $data ("scratch\queue-" + [guid]::NewGuid().ToString("N"))
$q = @('-B','-m','radiation_edge_ai.cli','acquisition-queue',
       '--schedule','.\docs\public_demos\ground_mission_v1.json',
       '--inputs',$inbox,'--data-root',$data,'--out',$out,'--capacity','2')
python @q
python @q --verify-only
```

The default uses the registered offline workflow. A complete run has 12
arrivals, 1 miss, 11 pairs, 22 committed jobs, 0 pending, 0 uploads and 0
device replies. It checks prepared inputs and receipts. It produces no
predictions or biological accuracy measurements.

## Pause and recover

For a second run, choose a new output and rebuild `$q`. Replace the last
two commands above with the following sequence.

```powershell
python @q --intake-only
python @q --resume --stop-after-job 1
python @q --resume --stop-after-arrival 4
python @q --resume
python @q --verify-only
```

The first step admits two pending fields and stops at capacity. The second
pauses after R1 on the first field. The third has three complete pairs and
the missed visit. Both stop positions are one-based totals for the run.
`--verify-only` checks existing records without dispatch. Check the totals
as well as the verdict, since a partial queue can be internally consistent.

- Keep the same paths, schedule, mode and capacity. The queue checks each
  input hash, channel geometry and target mask before publishing the full
  set with its metadata and two CSV files. A rejected delivery blocks later
  visits. Restore the original files in the inbox and use `--resume`.
- One writer records intent in `queue.json` before each dispatch. A pending
  intent blocks automatic retries. If a job was interrupted, inspect the
  saved files, worker state and device ownership before continuing. Use
  `python @q --reconcile` to check and commit one existing complete result
  without resending it. Missing evidence keeps the job blocked. Preserve
  the directory for investigation. Exit code 3 indicates a halt or
  unresolved intent.
- The journal digest and saved file hashes detect accidental changes. They
  cannot establish current device ownership or detect a coordinated rewrite.

## Experimental physical path

`--execute` explicitly selects a separate physical run and must be repeated
for that run's later operations. Verification and reconciliation never
dispatch. The serial executor requires one authenticated request, reply,
upload and verified release per assay before proceeding. This version
alternates models and releases each session, so a full physical replay would
require 22 uploads. The queue's device path has simulated test coverage only.
Keep it separate from the independently exercised resident Spotiflow sequence.
