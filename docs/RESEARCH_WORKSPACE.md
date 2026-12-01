# Windows research workspace

Install the host application once with a Windows Python 3.9 or newer that includes Tk. The installer creates a dedicated external environment and installs NumPy and Pillow. A versioned local release supports operation independently of the development checkout, including installation from a local wheelhouse. [Acquisition and stable release instructions](RESEARCH_ACQUISITIONS.md)

```powershell
.\scripts\windows\install_research_workspace.ps1 -Python python -DataRoot D:\radiation-edge-ai-data
.\scripts\windows\start_radedge_desktop.ps1 -DataRoot D:\radiation-edge-ai-data
```

A workstation with the dependencies installed can start directly with `-Python <interpreter>`. Ordinary inference uses the installed scientific interpreters and the resident PLUS runtime. Docker is needed for development tasks such as compiling a different network. To inspect discovery without opening the application, run `radedge-workspace --discover --data-root D:\radiation-edge-ai-data` from the host environment. The device scan reads the USB descriptors.

## Run an assay

On a fresh host, add `-WithSpotiflow` to the install command to install its scientific CPU dependencies alongside the host GUI. Stage the public native weights with `scripts/research_batch_nasa_demo.py stage-native`. The registered converted graph and physical runs additionally require their qualified external artifacts. [Public acquisition and native instructions](SPOTIFLOW_RESEARCH_BATCH.md)

1. On the configured Windows host, connect the registered KL720 and run `.\scripts\windows\start_radedge_desktop.ps1 -DataRoot D:\radiation-edge-ai-data` from the current source checkout. The top bar reports the descriptor scan. After connecting a device or restoring an asset, choose **Refresh discovery**.
2. Choose the **Pipeline**, **Research inputs** and **KL720 USB**. For the two NASA burden models, select a paired fluorescence CSV, a properly structured acquisition folder, or use **Select channels…** for FITC and DAPI. For **DNAi v3**, select an RGB field CSV or use **Select channels…** and enter the measured pixel size. For **Spotiflow general**, choose a grayscale TIFF/NPY, a crop folder or a CSV. Include a labelled mask and target ID in the Spotiflow CSV to obtain the target-nucleus count. See the [input contracts and CSV examples](RESEARCH_ACQUISITIONS.md#acquisition-manifest).
3. Choose **Run assay**. The confirmation names the pipeline and fresh results directory. The USB worker opens and verifies the device, loads one NEF, and sends the neural inputs for the batch. The Windows host handles image preparation, measurement reconstruction and export. A failed hardware run returns its error and output location.
4. In **Measurements**, read the endpoint columns and select a case to inspect its overlay. **Show export files** opens the result directory. The root `measurements.csv` contains the acquisition results, `receipt.json` identifies the inputs and model, and `transport/receipt.json` records device, firmware, model upload, exchange timing and per-input packet identities. Spotiflow writes per-crop `points.csv`. DNAi writes per-field `fibers.csv`. R1 and ResNet18 write `sample_measurements.csv`. The viewer shows up to 500 table rows.

The viewer reports model uploads, submitted inputs and verified replies separately. Its timing line shows PLUS startup, connection and identity checks, model upload, total USB exchange for verified replies and host elapsed time before the final receipt. When the app launches the job, it also displays the interval from process start through exit. **Runtime and log** identifies the launcher receipt under `desktop_jobs`. A job that uploads and stops before its first send retains its recorded startup and upload timings.

Choose a CPU backend explicitly for a CPU batch. **Stop after current image** preserves completed cases. To resume, select the original input and backend and then the interrupted output directory. **Frozen reference** offers authenticated measurement export or a source-bound replay of the original panel.

## Capability matrix

| Pipeline | Frozen reference and physical scope | New research inputs | Measurements and scientific scope |
| --- | --- | --- | --- |
| NASA R1 v2 | Review archive or launch one resident batch of 2,058 nuclei | Paired FITC/DAPI crops on CPU ONNX or the new resident USB adapter. Prepared JSON retains its existing CPU workflow | Latent continuous 53BP1 burden averaged by sample. Three-source historical evaluation |
| DNAi v3 | Archived FP512/physical mask comparisons, [CPU FP512 reference replay](DNAI_FP512_CPU_REFERENCE.md), or the original 27-window KL720 batch | 1024 × 1024 RGB fields declared at 0.26 µm/pixel, on FP512 CPU or the resident v3 KL720 model | Per-field valid fiber counts and per-fiber tract lengths and ratios, with class masks and overlays |
| Spotiflow general, full INT16 transport | Review 63 cases or launch the guarded historical panel | A crop, folder or CSV on CPU PyTorch, CPU ONNX or resident KL720. A fresh 47-crop USB run from the workspace matched the deployed reference | Point coordinates, crop count and masked target count. NASA burden accuracy remains unqualified |
| ResNet18 female-fold neural16 | Review both trials or launch the guarded 48-training-witness batch with authenticated smoke | Paired FITC/DAPI crops using the original FP32 CPU graph or the full-neural INT16 resident USB adapter | Higher-precision sample burden. Development regression passed eight gates on the known female panel |

The R1 and ResNet18 research-input adapters each matched their deployed reference on eight paired training crops on December 1. The first integrated Spotiflow upload stopped before a send. On December 2 a fresh smoke and the 47-crop panel confirmed the corrected descriptor comparison on the device. [December 1 timing trials](RESEARCH_ACQUISITION_RESULTS_20261201.md) · [December 2 ordinary-input receipts](RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs)

For a prepared R1 run the workspace verifies the selected ONNX digest, normalized float32 tensor range, shape, third plane and the executed model identity. Stain assignment and native-scale crop preparation come from the input provenance. The core adapter validates the sample metadata, starts an ONNX worker per nucleus and verifies the transaction. The workspace then exports the sample means, package identity and receipt. A CPU smoke through this entrypoint processed three training nuclei from three sources. Each source contributed one nucleus, so those three values are an operator check and carry no accuracy estimate.

Prepared NASA and DNAi manifests retain their assay-specific geometry, channel, scale and acquisition requirements. **Frozen reference** uses the original model-specific launchers. **Research inputs** uses the integrated resident worker. The guarded ResNet18 reference workflow enforces its recorded device identity on multi-device systems. Other input geometries, whole slides and raw multiplexed stacks need separately validated preparation. [NASA prepared assay](NASA_ASSAY_RUN_V0_6.md) · [DNAi field replay](DNAI_V3_KL720_REPLAY.md) · [Four-model evidence](FOUR_MODEL_KL720_MILESTONE_20261130.md)

The historical Spotiflow smoke binds the byte hashes of three Python source files as well as model and runtime identities. For **Frozen reference** physical replay, set `RADEDGE_SPOTIFLOW_REFERENCE_REPO` to the preserved November 20 checkout. The workspace checks enclosing Git checkouts and verifies all three hashes before launching that panel. **Research inputs** runs the integrated source on the selected acquisitions. [Public NASA spot demonstration](SPOTIFLOW_RESEARCH_BATCH.md)

## Reproduce the public DNA-fiber comparison

Run from the repository with the host environment active and `PYTHONPATH` pointing to `src`. Use a new output directory each time.

```powershell
$data = 'D:\radiation-edge-ai-data'
python scripts/public_dnai_demo.py --data-root $data --archive "$data\data\downloads\DNAI_Data_V2.zip" --out "$data\research_runs\dnai_public_demo"
```

On a host with the registered DNAi model and frozen masks but no public archive, use `--download` in place of `--archive PATH`. The script acquires the authors’ 2.1 GB v2 release, rehashes the three selected images and twelve grader masks, decodes the annotations at their original geometry and recomputes the 24 foreground Dice values for FP512 and physical outputs. The CSV identifies the archived matched-instance F1 separately. Each figure pairs the original acquisition and registered physical segmentation with four reader annotations. Source attribution is Clément Playout and colleagues, version 2, CC BY 4.0. [Public dataset](https://zenodo.org/records/18868353)

## Configure a workstation

Set `RADEDGE_DATA_ROOT` or pass `-DataRoot`. Discovery checks the known directory layout for the NASA, DNAi and Spotiflow interpreters and the user-profile PLUS installation. To override a location, set `RADEDGE_NASA_PYTHON`, `RADEDGE_DNAI_PYTHON`, `RADEDGE_SPOTIFLOW_PYTHON` or `RADEDGE_KL720_PYTHON`. The discovery tab reports the executable paths, registered external assets and USB availability. A listed path means the file exists. Each runner authenticates its required assets and imports dependencies at execution. Install and license the corresponding third-party models and runtime under their original terms. The workspace installer supplies the host UI and leaves the PLUS runtime in its own environment.

Use `start_radedge_desktop.ps1 -Advanced` for saved settings, transaction verification, prepared frozen-plan execution, Track A reference and package export. Run `radedge assay-report --help` for generating a report from a supported prepared-assay transaction. Scientific images, models, raw device buffers, exports and job logs belong on the external data drive. The stored timestamps distinguish an archive export today from the physical acquisition it describes.
