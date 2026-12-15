# Windows acquisition workflows

Open **Research inputs**, select a model and choose a backend. **Select channels** builds a CSV under the configured data root from ordinary microscope folders. Identify the sample and biological source for each collection. The optional columns record replicate, acquisition, physical pixel size, radiation particle, dose in Gy and elapsed hours. Review the normalized FITC/DAPI preview or the DNAi RGB field before running. The workspace retains aggregate and individual measurements, inputs, figures, software and model identities, timings and any failure receipt in a separate output directory.

| Pipeline | Research acquisition | CPU model | Research USB adapter |
|---|---|---|---|
| NASA R1 v2 | Corresponding FITC/DAPI 2D projected nucleus crops up to 256 × 256 | Registered R1 FP32 ONNX | Resident R1 NEF batch with signed 8-bit input |
| Female-fold ResNet18 | Same crops and normalized channel order | Original FP32 ONNX counterpart | Resident full-neural INT16 NEF with 16-bit public transport |
| Spotiflow general | One grayscale TIFF/NPY crop, 113–128 pixels per axis, or a collection CSV | Released PyTorch or registered ONNX | Resident two-head full-INT16 transport NEF |
| DNAi v3 | One or more 1024 × 1024 RGB fields declared at 0.26 µm/pixel | Registered FP512 graph and upstream reconstruction | Resident v3 INT8 NEF, nine overlapping 512 × 512 windows per field |

The application asks for confirmation before each physical batch. A new session uploads the selected NEF. Compatible later batches reuse the verified model. Frozen replay and archived result review remain independently selectable. ResNet CPU results report its FP32 counterpart. Per-nucleus values from either burden model measure latent burden. Aggregate by sample for biological interpretation. DNAi exports tract classes, valid fiber counts and calibrated morphology. Spotiflow exports detected points, crop counts and target counts when a labelled nucleus mask is supplied.

The December 1 qualification and timing trials used the same eight paired NASA training crops for R1 and ResNet18. Each matched its deployed reference. The December 2 work below followed up the first integrated Spotiflow attempt and added ordinary RGB fields for DNAi v3. [Matched NASA timing trials and endpoints](RESEARCH_ACQUISITION_RESULTS_20261201.md)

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

For a physical batch, select a **fresh output directory** and explicitly add `--execute`. The resident worker binds the registered device, firmware, DLL, NEF and shape contracts, loads one model, and checks the inference number and response descriptors per input. A failure stops the batch and preserves the raw received evidence. USB and host-to-files timing are recorded separately. Compare historical captured packets without opening USB with `scripts/audit_research_usb_inputs.py` and an authenticated engineering-panel acquisition plan.

### Run a registered example through the application

Open the **Radiation Edge AI** shortcut. Choose a pipeline, **Research inputs**, and **KL720 USB**. Choose **Use KL720 example** for the selected pipeline or pick the named example below under **Research input**. The workspace verifies the registered manifest and image hashes under the active data root and prepares a one-acquisition CSV in `research_manifests/registered`. Choose **Preview input** to inspect it. **Check KL720 inputs** performs an optional offline check. Choose **Run on KL720** to execute the batch. Choose **Custom input** to import your own compatible images, folder or manifest.

| Pipeline selection | Named example | Result to inspect in Measurements |
| --- | --- | --- |
| NASA R1 v2 | Registered training nucleus · `BPSR1V2D_01501` | Per-nucleus latent burden and sample mean |
| ResNet18 INT16 | Registered training nucleus · `BPSR1V2D_01501` | Female-fold per-nucleus latent burden and sample mean |
| Spotiflow general | Registered target nucleus · `BPSR1V2D_02983` | Whole-crop count, count for target label 5, point overlay and `points.csv` |
| DNAi v3 | Registered RGB fiber field · `1__tile_4` | Nine windows reconstructed into one field, valid fiber count, tract overlay, lengths and ratios in `fibers.csv` |

The output path appears in the confirmation before upload. After the run, **Show export files** opens that directory under `research_runs`. Reopen it with **Open result folder…**. The historical November 20 Spotiflow launcher is used only for its frozen reference panel.

## December 2 ordinary-input KL720 runs

Five fresh batches completed on the registered Windows KL720 with **five NEF uploads and 93 verified inferences**. The Spotiflow and DNAi preflights checked all 47 crops and 27 windows respectively with zero uploads. The device retained one model across each batch. The operator launched both registered panels from **Research inputs** and opened the measurement table and selected overlay in **Measurements**.

| Batch | Uploads | Submitted / verified | Measured endpoint |
| --- | ---: | ---: | --- |
| Spotiflow smoke, `BPSR1V2D_02983` | 1 | 1 / 1 | 25 whole-crop spots, 15 in the target nucleus |
| Spotiflow panel, 47 registered NASA training crops | 1 | 47 / 47 | 728 whole-crop spots, 232 in target nuclei. All 3,080,192 signed output words matched the original device outputs. Maximum coordinate difference was 0 pixels |
| DNAi smoke, `1__tile_4` | 1 | 9 / 9 | 12 valid fibers and all nine registered window outputs reproduced |
| DNAi panel, three registered public fields | 1 | 27 / 27 | 12, 13 and 10 valid fibers in manifest order. All 27 window outputs, three stitched probability arrays, three class maps and 35 valid fiber measurements matched the registered physical outputs |
| DNAi training field, `train_V0_1135` | 1 | 9 / 9 | 11 valid fibers on KL720 and 11 on FP512 CPU. All 11 paired at bounding-box IoU ≥ 0.5. The class maps differed at 845 of 1,048,576 pixels. Foreground Dice was 0.962875 and mean absolute paired total-length difference was 0.81036 µm |

The Spotiflow panel tested deployment fidelity using the original masks, target labels and reference point coordinates. Its native NASA bag MAE remains 11.724 foci per nucleus. The DNAi examples are original 1024 × 1024 RGB fields from the authors’ public deposit. The training field previously contributed a calibration crop. Its full-field measurements compare two implementations on shared image bytes. The declared 0.26 µm/pixel reproduces the project's length convention. Independent microscopy calibration and human-reference accuracy require separate evidence. [Spotiflow scientific scope](PROGRESS_EVIDENCE_20261124.md#e05-pretrained-native-screen) · [DNAi source dataset](https://zenodo.org/records/18868353)

| Windows panel, seconds per batch | PLUS import | Connect and verify | NEF upload | Sum of verified USB exchanges | Host batch through export, before final receipt | Launcher start through process exit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 Spotiflow crops | 0.068 | 0.343 | 1.753 | 2.703 | 14.116 | 15.271 |
| 3 DNAi fields, 27 windows | 0.062 | 0.298 | 1.421 | 3.050 | 38.816 | 91.872 |

Each row is one observed batch. The launcher interval includes interpreter startup and teardown. The host interval includes staging, device work, reconstruction and exports before the final receipt. The component times overlap those intervals.

New receipts record the UTC timestamp when the host enters the batch. Subtract the launcher receipt's `started_utc` from the batch receipt's `host_entry_utc` to measure cold launch separately from PLUS import. A later one-crop offline preflight measured **2.942 s** to batch entry and **0.063 s** for PLUS import, with zero uploads and zero inferences. Its receipts are `campaign/cold_launch_preflight/receipt.json` and `desktop_jobs/20261201T234500Z_feb637488814/launcher_receipt.json`. The two earlier physical panels predate this timestamp. Their historical startup proxy, launcher start to NTFS creation of the output directory, was 0.523 s for Spotiflow and 2.515 s for DNAi.

### Open or verify the saved outputs

On the measured workstation set `$data = 'D:\radiation-edge-ai-data'`. Paths beginning with `campaign/` below are relative to `$data/scratch/local_kl720_application_20261202_r01/`. Other paths are relative to `$data/`.

| Output directory or verification report | SHA256 of `receipt.json` in the directory, or of the named report |
| --- | --- |
| Spotiflow smoke, `campaign/spot_smoke` | `1403754bb8c85c5bc059751aa14fc8474749943b96274e7c476bbaf005055d58` |
| Spotiflow application panel, `research_runs/1932a5de73e54eed9435ea3606eade43` | `2ff85e133d793ed940087e7d6acdb3eca443a9bd4e65f45ff900eecdca8f8257` |
| Spotiflow scorer, `campaign/spot_panel_pass.json` | `107721fa5782ee3b772ff1c0e735b704438e3cbda7c6b42e4a0ae35b65156ee6` |
| DNAi smoke, `campaign/dnai_smoke` | `dc00ee915ce5c6ab7c0d5738421e2a5eec660063395e9cd673be0da6b2423a10` |
| DNAi application panel, `research_runs/cd7886b0bbc745bbb1f3924b95655278` | `e3be1fdb82503bc0b6570e51837258ae98b0d2bffca859de51d8e93918a6f254` |
| DNAi registered comparator, `campaign/dnai_inputs/dnai_panel_verified.json` | `5d119eb9105e2edd520a1636c7dfe5e08ed113298fdf25be09ed5f8abacc0d70` |
| DNAi training-field KL720 output, `campaign/dnai_training_live` | `731421e3926263c6e3bed928ed9e6976653438daff0cee9e1f63e55a77842ebd` |
| DNAi training-field FP512 output, `campaign/dnai_training_cpu` | `4a3547d8a8564a09eaa90ed8bc8c0f4718e42780ca54ba7b0cd76ace82507b46` |
| DNAi training-field comparator, `campaign/dnai_inputs/dnai_training_verified.json` | `80744a867ba830a45770f6bcc2fbc2e8860aabbac81a51418d5932f499574932` |

The `receipt.json` in each physical output directory binds `transport/receipt.json` by SHA256. Open `measurements.csv` or `case-00000/overlay.png` directly, or use **Measurements → Open result folder…**. Each Spotiflow case includes `points.csv` and `heads.npy`. Each DNAi case includes `classes.png`, `fibers.csv`, `windows.json`, `probabilities.npy` and a `logits/` directory. The launcher timings for the Spotiflow and DNAi panels are in `desktop_jobs/20261201T233742Z_0f12edaf4710/launcher_receipt.json` and `desktop_jobs/20261201T234057Z_291548e74b66/launcher_receipt.json`, respectively.

### Run the offline packet and endpoint checks

From the repository root on the configured workstation, use the registered PLUS interpreter to decode the Spotiflow packets and the DNAi environment to verify the fiber outputs. The five checks below read the original experiment directories and write fresh reports in the Windows temporary directory. The campaign inventory is `campaign/campaign_index.json` (SHA256 `c3de79de9264bd0bfc9d8963fff19b24344dfb2c21d1a84965ef919bfba8084f`).

```powershell
$data = 'D:\radiation-edge-ai-data'
$campaign = Join-Path $data 'scratch\local_kl720_application_20261202_r01'
$plus = Join-Path $env:USERPROFILE 'venvs\kneron720\Scripts\python.exe'
$dnai = Join-Path $data 'envs\dnai311\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path .\src).Path
$reports = Join-Path ([IO.Path]::GetTempPath()) ("radedge-verify-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $reports | Out-Null

& $plus -B .\scripts\analysis\check_spotiflow_research_kl720.py --stage smoke --data-root $data --run "$campaign\spot_smoke" --out "$reports\spot-smoke.json"
& $plus -B .\scripts\analysis\check_spotiflow_research_kl720.py --stage panel --data-root $data --run "$data\research_runs\1932a5de73e54eed9435ea3606eade43" --out "$reports\spot-panel.json"

& $dnai -B .\scripts\analysis\check_dnai_research_kl720.py --stage smoke --data-root $data --input "$campaign\dnai_inputs\registered_smoke.csv" --run "$campaign\dnai_smoke" --out "$reports\dnai-smoke.json"
& $dnai -B .\scripts\analysis\check_dnai_research_kl720.py --stage panel --data-root $data --input "$campaign\dnai_inputs\registered_panel.csv" --run "$data\research_runs\cd7886b0bbc745bbb1f3924b95655278" --out "$reports\dnai-panel.json"
& $dnai -B .\scripts\analysis\check_dnai_research_kl720.py --stage field --data-root $data --input "$campaign\dnai_inputs\training_field.csv" --run "$campaign\dnai_training_live" --cpu-run "$campaign\dnai_training_cpu" --out "$reports\dnai-training.json"
Get-ChildItem -LiteralPath $reports
```

## Install and operate from a stable local release

Run the following from the committed source revision you want to install. Setup stages that exact source, reuses or creates the managed GUI environment and creates an everyday launcher. The release root can be separate from the model data root. [Complete setup and update guide](WINDOWS_LOCAL_SETUP.md)

~~~powershell
.\scripts\windows\setup_local_npu.ps1 -DataRoot D:\radiation-edge-ai-data
~~~

Each version directory contains its source ZIP, archive SHA256, Git commit and source launcher. Repeating setup for an existing revision checks the archive and expected extracted source files before reusing them. To create the GUI environment offline, supply `-Wheelhouse D:\wheelhouse` with compatible GUI and build-dependency wheels. Scientific artifacts and the PLUS interpreter are discovered separately. Launching the historical frozen Spotiflow panel also requires `RADEDGE_SPOTIFLOW_REFERENCE_REPO` pointing to the checkout whose launcher bytes match its archived smoke. The integrated research-input route has its own recorded physical qualification.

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

