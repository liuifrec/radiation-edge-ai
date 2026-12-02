# Radiation Edge AI 0.1.0rc1

**Draft software release notes, December 1, 2026.** Proposed Git tag `v0.1.0rc1`. The tag target is the reviewed integration commit. Release date, tag publication and package publication await author review. The Python version follows the preceding `0.1.0.dev0` package. Prior hardware milestone tags identify their respective evidence freezes.

The candidate supports paired NASA fluorescence acquisitions, calibrated DNA-fiber fields and native-scale Spotiflow crops. The workspace exports model and input identities, per-acquisition measurements, overlays and receipts. CPU acquisition recovery checks numerical provenance before adding cases. The ground-mission example preserves completed measurements across interruption. [Acquisition routes](RESEARCH_WORKSPACE.md#capability-matrix) · [Ground mission](PUBLIC_GROUND_MISSION.md)

The four historical KL720 reference pipelines cover three measurement tasks. Each published development or engineering conclusion retains its specified dataset, backend and endpoint. [Four-model evidence](FOUR_MODEL_KL720_MILESTONE_20261130.md) · [Precision decision](NASA_RESNET18_NEURAL16_DEVELOPMENT_RESULTS.md)

The December 1 acquisition checks cover live R1 and ResNet18 endpoints and three paired batch trials per model. Spotiflow’s integrated route initially stopped after upload, before inference. Its descriptor representation correction subsequently passed the December 2 physical panel. The same campaign qualified ordinary-input DNAi v3 execution. [December 1 results and stopped gate](RESEARCH_ACQUISITION_RESULTS_20261201.md) · [December 2 results](RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs)

For everyday Windows use, the [local setup command](WINDOWS_LOCAL_SETUP.md) stages an identified committed revision, prepares or reuses the GUI environment, and creates a permanent launcher. The application remembers pipeline selections and recent result locations and offers saved runtime paths in Settings. These convenience changes do not add another physical model or change the existing numerical qualifications.

## Build and inspect the installed package

From the reviewed source checkout, use a fresh working directory. The example uses a Windows Python 3.9 interpreter and an existing wheelhouse containing compatible NumPy, Pillow, Hatchling and its build dependencies.

```powershell
$root = (Resolve-Path .).Path
$work = Join-Path ([IO.Path]::GetTempPath()) ('radedge-rc-' + [guid]::NewGuid())
$null = New-Item -ItemType Directory -Path $work
$wheels = 'D:\radiation-edge-ai-data\scratch\mission_platform_v2\application\wheelhouse_py39'
$py = 'D:\radiation-edge-ai-data\envs\nasa39\Scripts\python.exe'
Push-Location $work
try {
    & $py -m pip wheel --no-index --find-links $wheels --no-deps --wheel-dir . $root
    if ($LASTEXITCODE) { throw 'Wheel build failed' }
    & $py -m venv env
    if ($LASTEXITCODE) { throw 'Environment creation failed' }
    & .\env\Scripts\python.exe -m pip install --no-index --find-links $wheels --find-links . 'radiation-edge-ai[analysis]==0.1.0rc1'
    if ($LASTEXITCODE) { throw 'Wheel installation failed' }
    & .\env\Scripts\python.exe -m pip check
    if ($LASTEXITCODE) { throw 'Dependency check failed' }
    & .\env\Scripts\radedge-models.exe --list
    if ($LASTEXITCODE) { throw 'Installed model catalogue failed' }
    & .\env\Scripts\radedge-deployments.exe --model nasa-53bp1-r1-v2 --data-root D:\radiation-edge-ai-data --verify
    if ($LASTEXITCODE) { throw 'R1 registered assets missing or changed' }
} finally { Pop-Location }
```

The wheel provides Python modules, registered catalogue data and entry points. Desktop jobs that launch repository scripts require the versioned source tree. Stage the reviewed Git revision with the [stable Windows installation procedure](RESEARCH_ACQUISITIONS.md#install-and-operate-from-a-stable-local-release). A clean environment on the same workstation tests installation portability. Its existing scientific data, binaries, hardware and drivers are shared dependencies.

## Acquire or restore the inputs

| Asset | Acquisition or recovery path |
| --- | --- |
| NASA images and masks | The public 47-crop locator CSV records the image and mask names and SHA256 values. The ground mission also records the URL and SHA256 of each channel. [Public spot panel](SPOTIFLOW_RESEARCH_BATCH.md) · [Mission membership](public_demos/ground_mission_v1.json) |
| DNAi test images and four reader masks | The public Zenodo v2 archive and `scripts/public_dnai_demo.py` reproduce the three-field reader comparison. Each selected input is rehashed. [DNA-fiber procedure](RESEARCH_WORKSPACE.md#reproduce-the-public-dna-fiber-comparison) |
| Spotiflow released native weights | `scripts/research_batch_nasa_demo.py stage-native` verifies the pinned release archive, license, weights, configuration and threshold. Reuse follows upstream terms. [Staging commands](SPOTIFLOW_RESEARCH_BATCH.md) |
| Locally generated training, graphs and evidence | Restore registered checkpoints, original and converted ONNX, BIEs, NEFs, inputs, raw responses and receipts under their original relative paths. Verify using `radedge-deployments --model ID --data-root ROOT --verify` and the external 397-entry manifest. [Milestone verification](FOUR_MODEL_KL720_MILESTONE_20261130.md#reproduce-on-the-windows-host) |
| Vendor runtime and guarded physical replay | Install the separately licensed compatible PLUS environment. Original Spotiflow USB replay requires the November 20 checkout with matching source bytes, addressable with `RADEDGE_SPOTIFLOW_REFERENCE_REPO`. The guarded ResNet runner binds the identified KL720, firmware, model and original qualifying smoke. [Spotiflow recovery](SPOTIFLOW_RUNTIME_RECOVERY.md) · [ResNet replay](NASA_RESNET18_NEURAL16_WINDOWS.md) |

Use the [software citation](../CITATION.cff) and record the exact commit, external artifact identities and dataset credits for the workflow executed.
