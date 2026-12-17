# Windows research workspace

Use the permanent setup command from the committed source revision you want to run. It stages that exact revision outside the development checkout and reuses a healthy managed GUI environment or creates one with Windows Python 3.9 or newer and Tk. [Setup, shortcuts, updates and troubleshooting](WINDOWS_LOCAL_SETUP.md)

```powershell
.\scripts\windows\setup_local_npu.ps1 -DataRoot D:\radiation-edge-ai-data
```

Use the generated **Start Radiation Edge AI** launcher for everyday work. A development checkout can still launch with `scripts/windows/start_radedge_desktop.ps1`, optionally passing `-Python <interpreter>`. Ordinary inference uses the installed scientific interpreters and the resident PLUS runtime. Docker is needed for development tasks such as compiling a different network. To inspect discovery without opening the application, run `radedge-workspace --discover --data-root D:\radiation-edge-ai-data` from the host environment. The device scan reads the USB descriptors.

## Run an assay

On a fresh host, `install_research_workspace.ps1 -WithSpotiflow` can additionally install Spotiflow's scientific CPU dependencies alongside the host GUI. Stage the public native weights with `scripts/research_batch_nasa_demo.py stage-native`. The registered converted graph and physical runs additionally require their qualified external artifacts. [Public acquisition and native instructions](SPOTIFLOW_RESEARCH_BATCH.md)

1. Connect the KL720 and open the **Radiation Edge AI** desktop shortcut. The top bar reports device discovery. After connecting a device or restoring an asset, choose **Refresh discovery**.
2. Choose a **Pipeline**, **Research inputs** and **KL720 USB**. Choose **Use KL720 example** to select the research mode, USB backend and named example together. A new workspace starts with NASA R1 v2. Saved choices take precedence. The app checks the local manifest and image hashes and keeps the recorded source, sample, scale and target information. Choose **Preview input** to inspect the image and metadata, then return to **Run assay**. If an example is missing, the message identifies the file to restore under the configured data root.

   To use your own images, select **Custom input**. For NASA R1 v2 or ResNet18, choose paired FITC and DAPI channels, a compatible acquisition folder or a CSV. DNAi v3 accepts a 1024 × 1024 RGB field at 0.26 µm/pixel. Spotiflow accepts grayscale TIFF or NPY crops of 113–128 pixels on each axis and can read a crop folder or CSV. Include the mask and positive target label in the CSV for target-nucleus counts. [Manifest examples and supported geometries](RESEARCH_ACQUISITIONS.md#acquisition-manifest)
3. Optionally choose **Check KL720 inputs**. This prepares the batch and verifies the registered NEF, tensor geometry, input hashes and local PLUS runtime. It works with the device disconnected. The check writes its own input plan and receipts under `research_runs` without uploading a model or making measurements. Allow space for the staged tensors, especially for DNAi. The physical run checks the selected files again.
4. Choose **Run on KL720**. The confirmation names the pipeline and fresh results directory. The Run assay tab keeps the exact output folder visible while the job runs. The USB worker verifies the device and the selected NEF. It loads the model on the first run and checks the existing session before reuse. Every acquisition sends fresh inputs. The Windows host handles image preparation, measurement reconstruction and export. A failed hardware run returns its error and output location.
5. In **Measurements**, read the endpoint columns and select a case to inspect its overlay. **Show export files** opens the result directory. The root `measurements.csv` contains the acquisition results, `receipt.json` identifies the inputs and model, and `transport/receipt.json` records device, firmware, model upload, exchange timing and per-input packet identities. Spotiflow writes per-crop `points.csv`. DNAi writes per-field `fibers.csv`. R1 and ResNet18 write `sample_measurements.csv`. The viewer shows up to 500 table rows.

### Read the KL720 result

When a single named example completes, the viewer checks it against the corresponding installed physical reference in the model catalogue. A match requires the recorded model, ordered inputs, packed input hashes, neural outputs, exported measurements and overlay to agree. DNAi includes all nine windows. Opening the reference itself shows an archive label. A missing reference leaves the comparison unavailable. Custom data has no expected match. Agreement measures reproducibility of a deployment. Biological accuracy requires separate evaluation against appropriate annotations.

The following example outputs were reproduced on the physical workstation on 15 December 2026 with checkout `edb5aa613b03d7bad5b91bac438ae4d4fadf77c3`. Each row used a single upload. The identifiers and reference receipt hashes are in the [physical profiles](../src/radiation_edge_ai/hardware/physical_reference_profiles.json).

| Pipeline | Registered acquisition | USB replies | Example measurement |
| --- | --- | ---: | --- |
| NASA R1 v2 | BPSR1V2D_01501 | 1 | 4.411439 latent burden |
| ResNet18 INT16 | BPSR1V2D_01501 | 1 | 0.695096 latent burden |
| Spotiflow general | BPSR1V2D_02983 | 1 | 25 spots in crop, 15 in target nucleus |
| DNAi v3 | 1__tile_4 | 9 | 12 valid fibers |

### Successive KL720 submissions

Use a launcher that includes the [resident workspace](KL720_DEVELOPMENT_CANDIDATE.md), or open `Start-KL720-Workspace.cmd` from this checkout. Select **Research inputs** and the KL720 backend. With **Keep KL720 loaded** checked, submit a folder or CSV, inspect **Measurements**, then return to **Run assay** and submit a different compatible selection. Each run has its own folder, input plan and receipts. A repeated image also goes through physical inference. A valid second run shows the same session ID, zero model uploads and new numbered replies. DNAi requires nine replies per field. See the [matched comparison](KL720_SUCCESSIVE_RUNS_20261215.md).

The counter advances once per **successful batch submission**, regardless of how many images or windows the batch contains. At 32, the workspace releases the model and clears the session history. The next explicit run starts a new session and uploads the selected model, even if you choose the same model again.

**Release KL720**, clearing the checkbox, changing the route, refreshing discovery or closing the workspace releases the connection and the host. Leave the checkbox clear for a separate process and upload on every batch. **Stop KL720** in resident mode requests cancellation at the next safe boundary. An in-flight transfer or export may finish. A cancellation or failed request ends the session. Inspect the last result and log, reconnect if needed, refresh discovery and start a new run. The workspace never retries a failed transfer or switches to CPU automatically. Close the workspace before editing scripts or changing environments.

The viewer reports model uploads, submitted inputs and verified replies separately. Its timing line shows PLUS startup, connection and identity checks, model upload, total USB exchange for verified replies and host elapsed time before the final receipt. The displayed interval covers submission through export for a resident job and process launch through exit for a one-shot job. **Runtime and log** identifies the launcher receipt under `desktop_jobs`. A job that uploads and stops before its first send retains its recorded startup and upload timings.

Choose a CPU backend explicitly for a CPU batch. **Stop after current image** preserves completed cases. To resume, select the original input and backend and then the interrupted output directory. **Frozen reference** offers authenticated measurement export or a source-bound replay of the original panel.

Each pipeline remembers its input location, input mode and selected backend between sessions. Restoring these selections does not start inference. **Measurements → Recent results → Open selected** reopens one of the ten most recent result directories. **Settings** can save paths to existing NASA, DNAi, Spotiflow and Kneron PLUS Python interpreters. Select **Save and refresh** after changing them. A missing explicitly configured interpreter is reported rather than replaced with another runtime. The permanent application uses `config/research_workspace.json` under the data root. A staged development candidate starts from those preferences and saves to `config/research_workspace-<commit>.json`. To reopen results from another revision, choose **Open result folder…**. Scientific settings and receipts remain separate.

For scheduled NASA arrivals, the development [acquisition queue](KL720_ACQUISITION_QUEUE.md)
checks paired R1 and Spotiflow inputs offline by default. It runs from the source checkout.

### Audit saved KL720 sessions

In **Measurements → Verify session**, select saved KL720 batches from Recent results. Use Ctrl or Shift for multiple selections, or **Add folder…** for older or relocated batches. Include the original upload. Choose **Verify selected**. The check runs in the background and shows the upload, reuses, reply ranges and any problem folders. **Remove from list** only changes this dialog. You can close it during a check without changing the current result or running inference.

From a checkout with the development dependencies, pass the individual batch directories to the read-only auditor. Include the first batch that loaded the model and all subsequent batches you want to check. You can supply folders in any order and include several sessions.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B -m radiation_edge_ai.cli verify-session .\batch-1 .\batch-2 .\batch-3
```

With the CLI installed, use `radedge verify-session` with the same arguments. Add `--json` for machine-readable results, receipt digests and reply ranges. No KL720, PLUS installation or original image directory is needed. The audit reads the saved exports in place.

- **Verified** means the supplied history is consistent from the upload through its last supplied reply. A one-shot export stands alone. One DNAi field counts as one image and nine tensors. A batch can contain several images.
- **Incomplete** means a file or an earlier reply range is missing. Include the missing folders and run the audit again.
- **Contradictory** means records conflict, such as two jobs claiming the same request or a changed array. Preserve the original folders and inspect the reported job and field.

A copied one-shot result cannot establish a second upload. The auditor checks the original hashes first, then compares the transport records while ignoring JSON formatting, key order and whole-number spellings such as `1.0` and `1`. Identical records count once and make the selection contradictory. A new run of the same image with distinct transport evidence is allowed. Legacy records lack request IDs, so rewriting paths or other metadata can obscure a copy.

**History and cleanup are separate.** A resident session with completed exports writes `session-close.json` alongside its first successful batch on retirement. It records the reason, last request, ordered receipt hashes and observed shutdown checks. Keep that folder with the rest of the session. The close record can expose an omitted final export even when the supplied replies are contiguous. Stop or failure can leave a last request without an export only before the 32-successful-batch limit. A conflicting selection can still carry a shutdown warning pinned to the original upload. When shutdown fails, the workspace checks staged inputs, raw captures and decoded outputs as well as case files and measurement tables before reporting a saved export.

- **Verified cleanup** records an authenticated close, process tree exit, reader termination and a free device lock at shutdown. This cannot establish current device availability.
- **Unverified cleanup** means shutdown was not confirmed. Check the device and Runtime and log before reuse. Successful exports can still be inspected.
- **Unknown cleanup** means no usable close evidence. Older exports, one-shot jobs and still-open sessions normally have no record. No record is written without a successful export. A moved folder, an existing record or a filesystem without hard links can prevent publication. Check the log. Without the record, the audit cannot establish that later jobs were included.
- **Mixed** means the selections have different cleanup outcomes. Read each session and error.

The CLI returns 3 for incomplete or contradictory history or any unverified shutdown. Consistent legacy records can pass with unknown cleanup. Counts exclude damaged jobs. Checks cover recorded hashes, reply order, registration, session identity and table consistency. They do not rerun inference or biological analysis. Independently trusted receipt hashes are needed to detect a fully rewritten set of records.

### Keep one model loaded for a batch

Choose **Research inputs** and **KL720 USB**. Put inputs for one pipeline in the same supported manifest or folder and launch one job. The first job in a session uploads the NEF once. Compatible later jobs verify the loaded model and record zero additional uploads. With multiple tensors, the worker can prepare one ahead while the device handles the preceding request. A single DNAi field contains nine windows.

When the worker reports a complete batch, the viewer shows the resident loop time and the share spent in USB exchange. This fraction includes transfers. It does not measure chip occupancy. For a serial control use `--serial-inputs` on the research USB batch command. [Measurements, scope and offline verification](KL720_RESIDENT_BATCH_20261215.md)

#### DNAi on Windows

For a supported DNAi v3 job, read **DNAi reconstruction and export** in the result timing line. The first run may compile fiber-processing functions. A later job can reuse those functions on the same PC. The displayed reuse count concerns host code. Host code can be reused even after the KL720 session ends. Check the session ID and upload count separately.

The code cache lives in `%LOCALAPPDATA%\RadiationEdgeAI\Numba` under the local Windows profile. A change to the processing sources, registered versions or relevant compiler settings selects a different cache or disables reuse. For a fresh uncached job set `$env:RADEDGE_DNAI_JIT_CACHE = '0'` in the PowerShell session before launching the checkout. Use a new results folder. Closing that session leaves other sessions unchanged. [Validation and timing scope](KL720_RESIDENT_BATCH_20261215.md#dnai-host-follow-up)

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

Set `RADEDGE_DATA_ROOT` or pass `-DataRoot` at setup. Discovery checks the known directory layout for the NASA, DNAi and Spotiflow interpreters and the user-profile PLUS installation. Use **Settings** to save different interpreter paths. Explicit `RADEDGE_NASA_PYTHON`, `RADEDGE_DNAI_PYTHON`, `RADEDGE_SPOTIFLOW_PYTHON` and `RADEDGE_KL720_PYTHON` environment variables take precedence over saved settings and are displayed as overrides. Discovery reports executable paths, registered external assets and USB availability. A listed path means the file exists. Each runner authenticates its required assets and imports dependencies at execution. Install and license the corresponding third-party models and runtime under their original terms. The workspace installer supplies the host UI and leaves the PLUS runtime in its own environment.

Use `start_radedge_desktop.ps1 -Advanced` for saved settings, transaction verification, prepared frozen-plan execution, Track A reference and package export. Run `radedge assay-report --help` for generating a report from a supported prepared-assay transaction. Scientific images, models, raw device buffers, exports and job logs belong on the external data drive. The stored timestamps distinguish an archive export today from the physical acquisition it describes.
