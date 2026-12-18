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

## Require both assays for one delivery

For a read-only check on arrival 1, use `python @q --verify-pair 1`.
The number is the **one-based schedule position**, including missed visits.
This check reopens the journal, authenticates staged FITC, DAPI and mask
files against the schedule, and requires both model receipts for the same
field, source, well and FITC. The mask and target label belong to Spotiflow.
Each physical job needs its own request, session, upload, reply and verified
release on the same instrument and firmware. The queue rechecks both exports
when committing the second job. A missing partner, missed arrival, altered
receipt or unresolved dispatch returns 3. `verify-session` can independently
verify a single session. `--verify-only` can verify an unfinished checkpoint.
Neither verdict alone establishes a complete pair.

## Physical runs from the development checkout

Only use a free, registered KL720 and an already preflighted panel. Choose a
fresh output and rebuild `$q` for physical work. To limit the first run to
one field, run `python @q --execute --stop-after-arrival 1`. Check with
`python @q --execute --verify-pair 1`. The pair verdict must be
`physical_verified`. Offline pairs are labelled `inputs_verified`.
The request, session and receipt digests are listed under `pair.assays`.

Repeat `--execute` to identify physical mode when reopening a physical
queue. Verification, reconciliation and timing reports never dispatch.
Totals include committed jobs only. When `pending_dispatch` is present,
the outstanding request may already have reached the instrument. After
checking ownership, `python @q --execute --reconcile` accepts only an
already complete result, including the launcher, authenticated transport,
export and shutdown. If successful, continue to the intended boundary
with `python @q --execute --resume --stop-after-arrival 1` for field 1.
A missing proof requires investigation. Never delete an intent to retry.

## Measure a continuous replay

From another fresh output, a full `python @q --execute` alternates the two
qualified models on 11 fields. It releases the previous session before
starting the next. Expect 22 uploads, 22 replies and 21 model transitions.
Use `python @q --execute --timings` to recheck the saved evidence. Only a
complete physical run in one invocation with no retries, reconciliation or
missed deliveries beyond the scheduled omission is eligible.
Every arrival and job must carry the same invocation ID. Pausing after
intake and resuming before the first dispatch disqualifies the timing
report. Older journals without intake IDs still support `--verify-only`
and `--verify-pair`. Keep their original records and use a fresh replay
if a new uninterrupted timing report is needed.

- The measurement window starts at the first arrival and ends after the last
  pair recheck, before the final journal write. Each field spans intake through
  both verified jobs. The simulated clock creates no wall-clock delays.
- Job service starts before the dispatch intent is saved. It includes startup,
  upload, processing, export, release and verification. Spotiflow also includes
  the final pair check. The SDK model load and USB send/receive are reported
  separately and overlap the service interval.
- Completion intervals group consecutive verified jobs by switch direction.
  Spotiflow to R1 includes intake of the next field. The first load has no
  predecessor. Intervals measure end-to-end delivery cadence. They include work beyond
  model switching. They give no silicon occupancy or energy measurement.
