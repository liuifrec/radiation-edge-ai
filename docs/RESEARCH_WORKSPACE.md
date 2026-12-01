# Windows research workspace

Install the host application once with a Windows Python 3.9 or newer that includes Tk. The installer creates a dedicated external environment and installs NumPy and Pillow. A versioned local release supports operation independently of the development checkout, including installation from a local wheelhouse. [Acquisition and stable release instructions](RESEARCH_ACQUISITIONS.md)

```powershell
.\scripts\windows\install_research_workspace.ps1 -Python python -DataRoot D:\radiation-edge-ai-data
.\scripts\windows\start_radedge_desktop.ps1 -DataRoot D:\radiation-edge-ai-data
```

A workstation with the dependencies installed can start directly with `-Python <interpreter>`. Ordinary inference uses the installed scientific interpreters and the resident PLUS runtime. Docker is needed for development tasks such as compiling a different network. To inspect discovery without opening the application, run `radedge-workspace --discover --data-root D:\radiation-edge-ai-data` from the host environment. The device scan reads the USB descriptors.

## Run an assay

On a fresh host, add `-WithSpotiflow` to the install command to install its scientific CPU dependencies alongside the host GUI. Stage the public native weights with `scripts/research_batch_nasa_demo.py stage-native`. The registered converted graph and physical runs additionally require their qualified external artifacts. [Public acquisition and native instructions](SPOTIFLOW_RESEARCH_BATCH.md)

1. Select the model and input mode. **Frozen reference** offers authenticated measurement export or resident-batch physical replay. Each physical runner has its own device and artifact checks. **Research inputs** shows the backends enabled for that model.
2. For Spotiflow CPU, choose a grayscale TIFF/NPY, a folder containing crops, or a CSV manifest. Each crop must be 113–128 pixels on both axes. A labelled mask and target ID enable a per-nucleus count. A whole-crop count includes every detected point in the crop. Select **Preview input** to inspect a single image. Preview contrast scaling applies only to the display.
3. Click **Run assay**. CPU batches load a single runtime per invocation and display progress per completed image. **Stop after current image** preserves the completed cases. To resume, select the original input and backend and then the interrupted output directory. A changed plan, completed case or runtime identity interrupts recovery. New runs receive unique external directories.
4. The **Measurements** tab displays the exported CSV and a selectable figure per case when available. **Show export files** opens the result directory. The log tab records the launched command, validation errors and the location of the launch receipt. The assay receipt records model identities, input digests, outputs and timing. The GUI shows the first 500 rows of each result CSV.

## Capability matrix

| Pipeline | Frozen reference and physical scope | New research inputs | Measurements and scientific scope |
| --- | --- | --- | --- |
| NASA R1 v2 | Review archive or launch one resident batch of 2,058 nuclei | Paired FITC/DAPI crops on CPU ONNX or the new resident USB adapter. Prepared JSON retains its existing CPU workflow | Latent continuous 53BP1 burden averaged by sample. Three-source historical evaluation |
| DNAi v3 | Archived FP512/physical mask comparisons, [CPU FP512 reference replay](DNAI_FP512_CPU_REFERENCE.md), or 27-window KL720 batch with one upload | CPU FP512 on 1024 × 1024 RGB fields with declared 0.26 µm/pixel | Matched fibers, foreground Dice, tract length and ratio. Three fields characterized against FP512 |
| Spotiflow general, full INT16 transport | Review 63 cases or launch the guarded 63-crop physical panel | Single, folder and CSV on CPU PyTorch, CPU ONNX or the new resident USB adapter | Spot coordinates, crop count and masked target count. NASA training-source accuracy is insufficient for a qualified burden assay |
| ResNet18 female-fold neural16 | Review both trials or launch the guarded 48-training-witness batch with authenticated smoke | Paired FITC/DAPI crops using the original FP32 CPU graph or the full-neural INT16 resident USB adapter | Higher-precision sample burden. Development regression passed eight gates on the known female panel |

The November 30 offline checks reproduced archived packing and decoding. On December 1 the research-input R1 and ResNet18 adapters passed on eight paired training crops apiece. The integrated Spotiflow adapter stopped at a loaded-descriptor check before inference. Its corrected comparison has offline coverage and still requires a prospective physical check. The ground mission used CPU inference. [Matched acquisition report](RESEARCH_ACQUISITION_RESULTS_20261201.md) · [Ground mission](PUBLIC_GROUND_MISSION.md)

For a prepared R1 run the workspace verifies the selected ONNX digest, normalized float32 tensor range, shape, third plane and the executed model identity. Stain assignment and native-scale crop preparation come from the input provenance. The core adapter validates the sample metadata, starts an ONNX worker per nucleus and verifies the transaction. The workspace then exports the sample means, package identity and receipt. A CPU smoke through this entrypoint processed three training nuclei from three sources. Each source contributed one nucleus, so those three values are an operator check and carry no accuracy estimate.

Prepared NASA and DNAi manifests retain their assay-specific geometry, channel, scale and acquisition requirements. Physical batches use the original launchers. On a multi-device system the guarded ResNet18 workflow enforces its recorded device identity. It does not accept a manual port override. An arbitrary whole slide, raw multiplexed stack or resized field requires separate preparation and validation. See the [NASA prepared assay](NASA_ASSAY_RUN_V0_6.md), [DNAi field replay](DNAI_V3_KL720_REPLAY.md) and [four-model evidence](FOUR_MODEL_KL720_MILESTONE_20261130.md).

The historical Spotiflow smoke binds the byte hashes of three Python source files as well as model and runtime identities. For frozen physical replay, set `RADEDGE_SPOTIFLOW_REFERENCE_REPO` to the preserved November 20 checkout. The workspace also checks enclosing Git checkouts when it is installed in a nested worktree. It verifies all three source hashes before handing the panel to that checkout. The integrated runner has a different source identity. Its own physical panel requires a matching smoke. The [public NASA spot demonstration](SPOTIFLOW_RESEARCH_BATCH.md) uses the current CPU research runner.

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
