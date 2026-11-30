# Windows acquisition workflows

Open **Research inputs**, select a model and choose a backend. **Select channels** builds a CSV under the configured data root from ordinary microscope folders. Identify the sample and biological source for each collection. The optional columns record replicate, acquisition, physical pixel size, radiation particle, dose in Gy and elapsed hours. Review the normalized FITC/DAPI preview or the DNAi RGB field before running. The workspace retains aggregate and individual measurements, inputs, figures, software and model identities, timings and any failure receipt in a separate output directory.

| Pipeline | Research acquisition | CPU model | Research USB adapter |
|---|---|---|---|
| NASA R1 v2 | Corresponding FITC/DAPI 2D projected nucleus crops up to 256 × 256 | Registered R1 FP32 ONNX | Resident R1 NEF batch with signed 8-bit input |
| Female-fold ResNet18 | Same crops and normalized channel order | Original FP32 ONNX counterpart | Resident full-neural INT16 NEF with 16-bit public transport |
| Spotiflow general | One grayscale TIFF/NPY crop, 113–128 pixels per axis, or a collection CSV | Released PyTorch or registered ONNX | Resident two-head full-INT16 transport NEF |
| DNAi v3 | One or more 1024 × 1024 RGB fields declared at 0.26 µm/pixel | Registered FP512 graph, nine overlapping windows and upstream reconstruction | Historical frozen fields only |

The acquisition USB adapters have device-free tests. New physical batch execution requires separate operator approval. Frozen replay and archived result review remain independently selectable. ResNet CPU results report its FP32 counterpart. Per-nucleus values from either burden model measure latent burden. Aggregate by sample for biological interpretation. DNAi exports tract classes, valid fiber counts and calibrated morphology. Spotiflow exports detected points, crop counts and target counts when a labelled nucleus mask is supplied.

## Acquisition manifest

Files can be listed with absolute or manifest-relative paths. For NASA, use the following columns.

~~~csv
item_id,sample_id,source_id,replicate_id,acquisition_id,dose_gy,timepoint_hr,fitc,dapi
cell001,wellA,donor01,A,field01,0.2,4,fitc/cell001_proj.tif,dapi/cell001_DAPI.tif
~~~

For DNAi, replace the two fluorescence paths with an RGB image path and declare the calibrated pixel size.

~~~csv
item_id,sample_id,source_id,pixel_size_um,image
field01,wellA,slideA,0.26,images/field01.tif
~~~

For an unattended NASA folder import, put the images in sibling directories named `fitc` and `dapi`. A top-level `acquisition.json` supplies shared metadata, for example `{"sample_id":"wellA","source_id":"donor01","dose_gy":0.2}`. The importer pairs equal stems, with optional `_proj` and `_DAPI` suffixes. For DNAi, put the RGB fields directly beside `acquisition.json` and include `"pixel_size_um":0.26`. The app rejects ambiguous pairs, missing channels and inconsistent group metadata. Spotiflow uses the existing `item_id,image` CSV with optional target mask and label.

## Measured CPU batch

The following PowerShell invocation runs a real FP32 graph from the local model registry. Use the dedicated DNAi runtime for `dnai-fiber-v3`, which imports the upstream preprocessing and instance extraction.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
& D:\radiation-edge-ai-data\envs\nasa39\Scripts\python.exe -m radiation_edge_ai.research_assay_batch --model nasa-53bp1-r1-v2 --data-root D:\radiation-edge-ai-data --input D:\samples\acquisitions.csv --out D:\radiation-edge-ai-data\research_runs\wellA_r1
~~~

A completed CPU receipt authenticates each case, output CSV and overlay. Cancelled work can resume from its original directory with identical inputs and code. Review `sample_measurements.csv` for sample means, `measurements.csv` for individual acquisition times, and `case-*/fibers.csv` for fiber measurements. The elapsed host-to-files and network execution times have separate fields.

## Device-free USB preparation

Run the host adapter in the selected assay runtime. It authenticates the NEF, prepares the inputs and starts PLUS in a separate interpreter. The default action checks the plan, model identity, input hashes and DLL identity entirely offline and writes a receipt with zero uploads.

~~~powershell
& D:\radiation-edge-ai-data\envs\nasa39\Scripts\python.exe -m radiation_edge_ai.research_usb_batch --model "nasa-resnet18-female@neural16" --input D:\samples\acquisitions.csv --data-root D:\radiation-edge-ai-data --out D:\radiation-edge-ai-data\research_runs\wellA_usb_preflight --plus-python C:\Users\yul03\venvs\kneron720\Scripts\python.exe
~~~

After approval, use a **fresh output directory** and explicitly add `--execute` to submit a physical batch. The resident worker binds the registered device, firmware, DLL, NEF and shape contracts, loads one model, and checks the inference number and response descriptors per input. A failure stops the batch and preserves the raw received evidence. USB and host-to-files timing are recorded separately. Compare historical captured packets without opening USB with `scripts/audit_research_usb_inputs.py` and an authenticated engineering-panel acquisition plan.

## Install and operate from a stable local release

Run the following from the trusted source revision. The release root can be separate from the model data root.

~~~powershell
$commit = git rev-parse HEAD
.\scripts\windows\stage_research_release.ps1 -Commit $commit -ReleaseRoot D:\radiation-edge-ai-data\research-software
$software = "D:\radiation-edge-ai-data\research-software\$commit\source\scripts\windows"
& "$software\start_radedge_desktop.ps1" -DataRoot D:\radiation-edge-ai-data
~~~

Each version directory contains its source ZIP, archive SHA256, Git commit and stable launcher. The launcher uses the already configured local Python runtimes. To create the GUI environment offline, supply a populated, compatible wheelhouse to `install_research_workspace.ps1 -Wheelhouse D:\wheelhouse`. Scientific artifacts and the PLUS interpreter are discovered separately. Launching the frozen Spotiflow panel from the stable release also requires `RADEDGE_SPOTIFLOW_REFERENCE_REPO` pointing to the historical checkout whose launcher bytes match its archived smoke.

