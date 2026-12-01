# Windows acquisition workflows

Open **Research inputs**, select a model and choose a backend. **Select channels** builds a CSV under the configured data root from ordinary microscope folders. Identify the sample and biological source for each collection. The optional columns record replicate, acquisition, physical pixel size, radiation particle, dose in Gy and elapsed hours. Review the normalized FITC/DAPI preview or the DNAi RGB field before running. The workspace retains aggregate and individual measurements, inputs, figures, software and model identities, timings and any failure receipt in a separate output directory.

| Pipeline | Research acquisition | CPU model | Research USB adapter |
|---|---|---|---|
| NASA R1 v2 | Corresponding FITC/DAPI 2D projected nucleus crops up to 256 × 256 | Registered R1 FP32 ONNX | Resident R1 NEF batch with signed 8-bit input |
| Female-fold ResNet18 | Same crops and normalized channel order | Original FP32 ONNX counterpart | Resident full-neural INT16 NEF with 16-bit public transport |
| Spotiflow general | One grayscale TIFF/NPY crop, 113–128 pixels per axis, or a collection CSV | Released PyTorch or registered ONNX | Resident two-head full-INT16 transport NEF |
| DNAi v3 | One or more 1024 × 1024 RGB fields declared at 0.26 µm/pixel | Registered FP512 graph, nine overlapping windows and upstream reconstruction | Historical frozen fields only |

The acquisition USB adapters have device-free tests. New physical batch execution requires separate operator approval. Frozen replay and archived result review remain independently selectable. ResNet CPU results report its FP32 counterpart. Per-nucleus values from either burden model measure latent burden. Aggregate by sample for biological interpretation. DNAi exports tract classes, valid fiber counts and calibrated morphology. Spotiflow exports detected points, crop counts and target counts when a labelled nucleus mask is supplied.

The December 1 qualification and timing trials used the same eight paired NASA training crops for R1 and ResNet18. Both passed. The integrated Spotiflow route stopped before its first inference, and the corrected descriptor comparison awaits physical verification. [Results, measurement boundaries and receipt hashes](RESEARCH_ACQUISITION_RESULTS_20261201.md)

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

A completed CPU receipt authenticates each case, output CSV and overlay. For an interrupted NASA or DNAi CPU batch, select the same manifest, model, runtime and processing configuration, then supply the original output directory and `--resume`. A provenance mismatch requires a fresh output directory. Keep the original receipt with its completed cases. Review `sample_measurements.csv` for sample means, `measurements.csv` for individual acquisition times, and `case-*/fibers.csv` for fiber measurements. The elapsed host-to-files and network execution times have separate fields.

## Compare completed research runs

In **Measurements**, choose **Compare two runs** and select the first and second completed run directories. The app verifies the model identities, ordered records inside each run, source and channel metadata, input tensor hashes, arrays and overlays. It matches the two runs by acquisition ID and requires the same membership. Select a paired image in the results viewer. The export contains the source receipt hashes, paired figures and a CSV with both backend identities. Each delta is the second measurement minus the first.

For R1 and ResNet, the CSV gives individual burden differences in foci/nucleus, and `sample_means.csv` reports each sample's two means and their difference. For Spotiflow, it gives whole-crop and target-nucleus counts, symmetric nearest-point distances in image pixels, and neural head errors. Pixel distances are left blank when only one detection set is empty. Timing columns distinguish CPU forward execution from a physical USB round trip. A recorded KL720 comparison requires a completed physical research receipt with matching NEF, device identity, packet order and saved outputs.

~~~powershell
python -m radiation_edge_ai.research_compare --left D:\radiation-edge-ai-data\research_runs\wellA_cpu --right D:\radiation-edge-ai-data\research_runs\wellA_device --data-root D:\radiation-edge-ai-data --out D:\radiation-edge-ai-data\research_comparisons\wellA
~~~

For a frozen pair of research runs, supply `--left-sha256` and `--right-sha256` to require the source receipt identities recorded by the experiment.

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

## November 30 acquisition readout

Both burden models reproduced their original CPU predictions exactly for eight paired training TIFFs from four sources. An initial vectorized percentile implementation differed on two tensors. The accepted implementation calls each scalar percentile in the original order, which reproduced all eight tensors bitwise. The external evidence retains both results. Mean neural execution times were 2.54 ms for R1 and 22.87 ms for ResNet on this run.

DNAi reproduced all 27 reference input arrays, all 27 FP512 logit files and every class pixel across the three registered 1024 × 1024 fields. Valid fiber counts were 14, 11 and 11. One ONNX session served the batch. The first field took 1,531.44 seconds from input to files including cold scientific imports and first-use postprocessing. The next two took 2.39 and 2.76 seconds. Stitched masks, overlays and per-fiber tract measurements are saved beside each case.

The offline PLUS comparison matched all eight ResNet packed inputs and all eight archived packet decodes exactly. Original FP32 versus historical device burden differed by a mean absolute 0.00409 and maximum 0.01843 foci/nucleus. For Spotiflow all 47 packed crops and all 47 decoded head tensors matched the archive bitwise. Original FP32 and archived device target counts agreed for 44 of 47 nuclei. The R1 offline preflight verified eight prepared inputs. This campaign acquired no fresh device outputs.

The permanent Windows source release installed from a local Python 3.9 wheelhouse with package-index access disabled. Its GUI dependency import and pip dependency check passed. The staged app discovered all four model registrations and ran an eight-input R1 CPU batch away from the development checkout. The source archive, application wheel, failed preparation, CPU receipts, archived-packet comparisons and prospective one-crop preflight are indexed by SHA256. [Machine-readable evidence index](RESEARCH_ACQUISITION_RESULTS_V2.json)

Run the following command from the versioned distribution to prepare a single ResNet hardware witness. The original smoke used the training nucleus `BPSR1V2D_01501`. This command checks its input and decodes the previously received packet with PLUS offline.

~~~powershell
.\scripts\windows\run_research_resnet_acquisition_smoke.ps1 -InputManifest D:\radiation-edge-ai-data\scratch\mission_platform_v2\application\inputs\burden.csv -Out D:\radiation-edge-ai-data\research_runs\resnet_one_crop_preflight
~~~

After separate approval, the launcher's `-Execute` parameter set requires that preflight's exact receipt and SHA256 and a fresh output directory. The one-input acceptance check requires one model upload, the authenticated packed input, one raw device packet, signed word 7520, and a decoded and exported burden of exactly 0.6950960159301758.

