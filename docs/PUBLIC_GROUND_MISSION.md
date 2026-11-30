# Reproduce the offline ground mission

The fixed schedule contains 11 NASA public microscopy acquisitions and one intentionally missed delivery. It requests original R1 v2 and Spotiflow general CPU ONNX inference on each delivered pair of native-scale FITC and DAPI channels plus its supplied integer target mask. The operator receives a size-limited ZIP with QC records, measurements, condition-specific means and up to two thumbnails. The complete acquisition and model output evidence stays in the run directory.

Use a Windows scientific environment with the registered Spotiflow 0.6.5 CPU dependencies, ONNX Runtime, NumPy, Pillow, tifffile and psutil. The package extras are `[spotiflow,mission]`. Stage the registered graph and threshold files under the external data root using the existing deployment catalogue. See [the research workspace guide](RESEARCH_WORKSPACE.md). The mission reads local graphs and images. No USB inference or Docker is required.

## Acquire and execute

From the repository root, activate the scientific environment and use fresh result directories. The first command that stages images needs HTTPS access. The other commands use local files and install a Python audit hook against outbound socket operations during the mission. Native operating-system networking is outside the scope of that hook.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$data = 'D:\radiation-edge-ai-data'
$schedule = 'docs/public_demos/ground_mission_v1.json'
$work = "$data\research_runs\mission-demo"
$images = "$work\images"
python scripts/stage_ground_mission.py $schedule $images
python -m radiation_edge_ai.ground_mission $schedule --data-root $data --images $images --out "$work\interrupted" --stop-after 4
# Exit 75 records the intentional interruption after the fourth scheduled arrival.
python -m radiation_edge_ai.ground_mission $schedule --data-root $data --images $images --out "$work\interrupted" --resume
python -m radiation_edge_ai.ground_mission $schedule --data-root $data --images $images --out "$work\control"
python scripts/audit_ground_mission.py $schedule "$work\interrupted" "$work\control" "$work\audit.json"
```

The scheduler advances the simulated clock without sleeping between acquisitions. It verifies input hashes, channels, geometry and finite nonflat fluorescence. Missing and rejected acquisitions produce QC records and consume no model invocation. A resume checks software versions, schedule identity, committed event receipts and raw-output hashes. A failed model call leaves the per-attempt directory for diagnosis. Replaying a completed run authenticates its exports. To repeat the experiment, use a new directory.

## Interpret the outputs

- `measurements.csv` carries one latent continuous R1 prediction and one integer target-spot count per delivered crop. `trajectory.csv` summarizes by source, well, exposure, and true post-exposure time. The 24-hour and 48-hour strata differ in source or exposure branch, and some groups contain one nucleus.
- `qc.csv` distinguishes absent deliveries from rejected images. `transmission.zip` includes that table and the model and schedule identities. A predeclared 65,536-byte limit governs the entire compressed ZIP. Preview selection uses the first successful field at each biological time.
- `event-*/` contains original acquisition bytes, normalized burden input, both model outputs, point coordinates, an overlay and phase-level timings. `receipt.json` distinguishes the two fluorescence channels from the separately supplied label mask. Windows process peak working set includes the runtime and imported libraries.
- The benchmark activates one CPU graph at a time on purpose to measure model changes. Load times include artifact checks and cold framework initialization when applicable. Package transmission, flight dosimetry, energy, accelerator execution and actual orbital uptime were not measured in this run.

## Public membership and reuse

The interrupted run and its uninterrupted control each measured 11 acquisitions and recorded the scheduled missed frame. Independent audit recovered 22 identical neural arrays, 11 identical point tables, 11 identical overlays and six identical uncompressed packet members. Both transmitted ZIPs were 36,551 bytes. The original fluorescence planes occupied 539,989 bytes and masks another 329,268 bytes. On the shared Windows host the uninterrupted control took 421.401 seconds from process launch through exit, or 1.566 delivered acquisitions per minute. The measured process peak working set was 467,857,408 bytes. The first Spotiflow initialization including verification took 260.860 seconds. Subsequent median load-and-verify times were 0.163 seconds for Spotiflow and 0.005 seconds for R1. Median neural times were 39.287 and 1.062 milliseconds respectively. These CPU timings include substantial cold-start and shared-host effects. Qualification of the four physical reference paths has its own timing records.

The acquisition manifest is versioned under `docs/public_demos`. `freeze_ground_mission.py` rebuilds it from the public Spotiflow locator table and the original local NASA development download inventory. It chooses up to two ID-sorted training-source nuclei per well and exposure stratum. Every channel records its public URL and SHA256. The NASA images are ground-irradiated mouse fibroblast crops. Exposure and hours post-irradiation come from the published experiment. Arrival minutes and the communication budget are synthetic. [NASA benchmark and use terms](https://registry.opendata.aws/bps_microscopy/) · [OSD-366 study](https://osdr.nasa.gov/bio/repo/data/studies/OSD-366)
