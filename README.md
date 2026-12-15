# Radiation Edge AI

**Local NPU inference for radiation-biology microscopy, with public NASA data
as the primary quantitative benchmark.**

We develop and compare models that execute on the physical Kneron KL720.
The initial task uses NASA's [ground-based OSD-366 radiation study](https://osdr.nasa.gov/bio/repo/data/studies/OSD-366)
and [public BPS microscopy benchmark](https://registry.opendata.aws/bps_microscopy/).
The collection also retains useful released models for other microscopy tasks,
with separate records for deployment fidelity and assay-specific accuracy.
Training may use a GPU; the deployed inference workflow is intended to run
locally without CUDA or cloud inference.

## Try the KL720 on Windows

The four qualified KL720 models are **NASA R1 v2**, **ResNet18 INT16**, **Spotiflow general** and **DNAi v3**. StarDist V5, V6 and V7 remain [rejected candidates](docs/KL720_SUCCESSIVE_RUNS_20261215.md#stardist-qualification).

On a configured workstation, double-click [Start-KL720-Workspace.cmd](Start-KL720-Workspace.cmd) to launch this checkout.
Select **NASA R1 v2** and **Use KL720 example** to load a registered FITC/DAPI nucleus.
**Check KL720 inputs** verifies preparation offline. **Run on KL720** asks for confirmation. Leave **Keep KL720 loaded** checked to submit more compatible batches on one upload. The session ends after **32 successful batch submissions** or when you choose **Release KL720**. Every image receives fresh inference.
In **Measurements**, inspect the overlay, upload count and verified replies. For the named example, the viewer also compares the result with a saved physical run when that reference is available.
[How to read the device evidence](docs/RESEARCH_WORKSPACE.md#read-the-kl720-result)

## Start here

| Document | Purpose |
| --- | --- |
| [Resident workspace and staged checks](docs/KL720_DEVELOPMENT_CANDIDATE.md) | Try a separate candidate and check model reuse, automatic release and saved results |
| [Successive KL720 measurements](docs/KL720_SUCCESSIVE_RUNS_20261215.md) | Compare one-shot and resident KL720 workflows, including cold runs and memory costs |
| [Windows setup, shortcuts and updates](docs/WINDOWS_LOCAL_SETUP.md) | Set up a permanent local application, reuse existing runtimes and reopen results |
| [Four-route measurement evidence](docs/reviewer_revision/README.md) | Compare deployment agreement with assay reference measurements and inspect the separate DNAi CPU sensitivity study |
| [Rebuild the six main figures](reader/figures/README.md) | Plot the included measurement tables offline and verify the outputs without model weights or hardware |
| [KL720 efficiency study](docs/KL720_EFFICIENCY_REPRODUCTION.md) | Reproduce paired fresh and resident workflows, paced acquisition replay and host-resource measurements |
| [Windows research workspace and capability matrix](docs/RESEARCH_WORKSPACE.md) | Install, select a pipeline, import supported images or manifests and inspect results |
| [Manuscript evidence index](manuscript/EVIDENCE_INDEX.md) | Find the current figure inputs, source revisions, assay-specific references and earlier evidence maps |
| [Current project status](docs/PROJECT_STATUS.md) | Authoritative model/workstream status and immediate priorities |
| [Progress evidence through 2026-11-24](docs/PROGRESS_EVIDENCE_20261124.md) | Reported measurements, source identities, failed candidates and evidence limits |
| [Release candidate notes](docs/RELEASE_CANDIDATE.md) | Package identity, supported workflows, installation checks and external assets |
| [Project charter](docs/PROJECT_CHARTER.md) | NASA priority, reusable model collection and prospective research scope |
| [NASA local NPU quickstart](docs/NASA_LOCAL_NPU_QUICKSTART.md) | Commands implemented here for baseline replay, screening and training/export |
| [DNA-fiber v3 KL720 replay](docs/DNAI_V3_KL720_REPLAY.md) | Verify the archived three-field baseline offline or explicitly run its 27-window physical batch |
| [Model and backend selection](docs/PLATFORM_DEPLOYMENT_SELECTION.md) | Browse the cross-assay catalogue and select an existing reference runner from the desktop |

## Run compatible microscopy inputs on the local KL720

From the desired committed checkout, set up a permanent local application and launcher:

```powershell
.\scripts\windows\setup_local_npu.ps1 -DataRoot D:\radiation-edge-ai-data
```

Setup stages that exact source revision outside the development worktree, reuses a healthy managed GUI environment, and creates a stable launcher. It uses the scientific interpreters and qualified model artifacts already installed on the workstation. A fresh computer also needs those external prerequisites. See [installation, offline setup and updates](docs/WINDOWS_LOCAL_SETUP.md).

The application remembers each pipeline's input and backend. **Settings** lets you choose existing scientific and PLUS interpreters; **Measurements → Recent results** reopens previous outputs. To work directly from a development checkout, the original `scripts/windows/start_radedge_desktop.ps1 -DataRoot D:\radiation-edge-ai-data` command remains available.

Choose **Research inputs**, your **Pipeline**, and **KL720 USB**. Select the compatible input and click **Run on KL720**. Read counts or burdens in **Measurements**, select a row to view its overlay, or choose **Show export files** for CSVs, case files and device receipts. R1 v2 and ResNet18 take paired FITC/DAPI crops. Spotiflow takes grayscale crops with optional labelled target masks. DNAi v3 takes 1024 × 1024 RGB fields at a declared 0.26 µm/pixel. [Example files and steps for all four models](docs/RESEARCH_ACQUISITIONS.md#run-a-registered-example-through-the-application)

The December 2 Windows panels reproduced Spotiflow's physical outputs on 47 training crops and DNAi v3's physical outputs on all 27 windows of three registered fields. The previous R1 and ResNet18 panels matched their deployed references on eight paired NASA training acquisitions. In six matched process-time trials the FP32 CPU finished those small burden batches faster on this workstation. [December 2 endpoints and receipts](docs/RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs) · [December 1 paired timings](docs/RESEARCH_ACQUISITION_RESULTS_20261201.md)

## Physical milestone, November 30, 2026

Four distinct pipelines covering three measurement tasks have run on the physical KL720. The November 30
milestone adds the frozen female-fold ResNet18 full-neural INT16 deployment
to the November 20 collection. The new hardware study reused 48 training
witnesses. Biological accuracy is assessed separately for each assay.
[Engineering measurements and reproducibility](docs/FOUR_MODEL_KL720_MILESTONE_20261130.md)

| Model | Physical evidence | Biological scope |
| --- | --- | --- |
| NASA R1 v2 | 2,058-nucleus frozen replay | Original seven fidelity criteria passed on three held-out sources |
| DNAi v3 | 27 windows across three fiber fields | FP512 correspondence characterized on those fields |
| Spotiflow general | 63 engineering inputs | Native NASA focus-count accuracy remains unqualified |
| ResNet18 female full-neural INT16 | Both 48-input runs matched every simulator word. All 48 complete responses repeated byte-for-byte. | Eight development fidelity gates passed. Independent-source confirmation is pending. |

Standard INT8 ResNet18 and MobileNetV2 retain their failed development decisions.
DNAi v4/v5 and Spotiflow synth_complex retain their experimental status.

The detailed [status table](docs/PROJECT_STATUS.md) and
[evidence ledger](docs/PROGRESS_EVIDENCE_20261124.md) retain numerical results and
the reasons each candidate advances or remains blocked. Fold checkpoints and
precision variants do not increase the architecture-family count.

## Development priorities

1. Keep the four supported KL720 routes usable on compatible microscopy inputs. Record source identities, overlays, endpoint measurements and device receipts for each new batch. [Windows operator guide](docs/RESEARCH_WORKSPACE.md)
2. Assess a replacement graph for MNFinder Attention. The KL720 placement report listed 25 CPU operations, including eight decoder upsampling tiles and a reciprocal in Softmax. The released graph failed the all-neural gate. A successor must preserve the native outputs and demonstrate full-neural placement before quantization. [Placement evidence](docs/CANDIDATE_INVESTIGATIONS_20261202.md#mnfinder-attention) · [Native micronucleus and primary-nucleus endpoints](docs/MNFINDER_PUBLIC_MICRONUCLEI.md)
3. Preserve the independent-source NASA study design and the methods evidence for subsequent research. [Prospective study protocol](docs/NASA_INDEPENDENT_SOURCE_CAMPAIGN_20261130.md) · [Manuscript evidence](manuscript/EVIDENCE_INDEX.md)

The [integration plan](docs/POC_INTEGRATION_PLAN.md) defines completion criteria.
The [NASA multi-model plan](docs/NASA_MULTI_MODEL_PLAN.md) retains the benchmark
design; the [three-model campaign](docs/NASA_THREE_MODEL_CAMPAIGN_V1.md) retains
its declared folds, training recipe and advancement criteria. Existing failures
and frozen acceptance limits are preserved.

## Run the available NASA baseline

On the Windows host with the KL720 attached and the existing frozen assets
available, run from the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\run_nasa_kl720.ps1
```

The launcher uses the existing PLUS environment, verifies the frozen assets,
loads the NEF once and performs 2,058 fresh inferences. Each run produces a new
receipt with input hashes, hardware timing and a comparison with the historical
physical predictions when that reference is available. See the
[quickstart](docs/NASA_LOCAL_NPU_QUICKSTART.md) for setup, preflight and result
interpretation. The data and model binaries are external assets; a fresh clone
alone is insufficient to run this replay.

Candidate architecture screening is also implemented:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\screen_nasa_kl720_models.ps1
```

The shared training/export entry point is `radedge-nasa`. The lightweight
application entry point is `radedge`; use `--help` to inspect available commands.
Prepared NASA transactions support CPU ONNX. For paired FITC/DAPI research
acquisitions, R1 and ResNet18 each have an FP32 CPU runner and a resident
KL720 adapter tested on the same eight training crops. The
dedicated replay commands retain their original inputs and device contracts.
[Acquisition instructions](docs/RESEARCH_ACQUISITIONS.md) · [ResNet18 frozen replay](docs/NASA_RESNET18_NEURAL16_WINDOWS.md)

## Accuracy and interpretation

Every model needs two distinct assessments:

- **Reference accuracy:** performance against the relevant biological labels
  or measurements, with the dataset and evaluation stage named.
- **Deployment fidelity:** changes from that model's native or FP32 outputs
  to its converted and physical-device outputs.

Spotiflow's reported physical point F1 of `0.988889` is agreement with native
Spotiflow detections. It is not F1 against independent NASA annotations. Its
reported native NASA bag MAE of `11.724` foci per nucleus remains part of the
record. Keeping the implementation does not promote it to the NASA
accuracy-qualified subset. See the [paired reports](docs/PROGRESS_EVIDENCE_20261124.md).

NASA `avg_nfoci` is an aggregate sample/plate-well label. R1 per-nucleus outputs
are latent burden scores, not individually supervised focus counts. Grouped
development evaluation is used for model selection; the historical final
holdout has already been examined and remains a locked comparison panel for
new work. Reused engineering panels provide regression evidence. Independent
biological confirmation requires unused sources or acquisitions and an
appropriate reference. See the [biological-fidelity framework](docs/BIOLOGICAL_FIDELITY.md).

### Historical NASA R1 v2 result

The recorded final physical evaluation used **2,058 nuclei, 22 sample bags
and 11 matched radiation contrasts**. Physical predictions were generated and
frozen outcome-blind before biological reference outputs were read.

| Measurement | Recorded physical result |
| --- | --- |
| Bag MAE / RMSE | `0.7922 / 0.8893` |
| Bag Pearson / Spearman | `0.9501 / 0.5729` |
| Matched-delta MAE / Pearson / Spearman | `0.9405 / 0.9635 / 0.8182` |
| Direction agreement with NASA reference | `10/11`; `4/4` at four hours |
| Peak-time recovery | `3/3` |
| Original biological-fidelity criteria | Seven of seven passed |

The [post-release audit](docs/NASA_R1_V2_POSTRELEASE_AUDIT.md) governs current
interpretation of the [historical validation record](docs/NASA_BPS_R1_V2_KL720_VALIDATION_RECORD.md).
The per-contrast agreement/failure pattern against the NASA reference was
preserved; **literal FP32 predicted-sign identity was not**. One raw sign
changed on a zero-reference contrast, without changing the seven-gate result.
This is not formal statistical equivalence, a sex-effect analysis, or broad
15-strain generalization.

The historical mean send/receive time was `3.676 ms` per nucleus. The separately
reported 2026-11-17 replay mean was `3.930 ms`. These are different runs, with
device-exchange timing rather than complete microscopy-workflow latency.

## Runtime and reproducibility

The application separates CPU image preparation and measurement reconstruction
from neural inference on the KL720. Precision is deployment-specific: the
historical NASA model uses INT8, while the reported Spotiflow deployment uses
higher-precision fixed-point settings and retains some eight-bit operations.
Neither CPU preprocessing nor a higher-precision setting implies neural CPU
fallback or floating-point execution on the NPU.

The ordinary Python wheel installs the application modules and command-line
entry points. The source distribution staged from Git also provides the
Windows launchers and pinned demonstration manifests. Research inference
uses the registered models, and physical replay additionally uses the
qualified PLUS environment and historical receipts. [Installation and artifact access](docs/RELEASE_CANDIDATE.md)

The December 3 reviewer-evidence merge was `6fdb0413` (PR #67). All six CI jobs passed on that main revision. The December 2 physical acquisitions used `8f4da80`. The permanent Windows installation remained at `98b66fa` through the December 15 review. The November 30 integration of PRs #53–58 at `418c656` also passed all six jobs. [Reviewer-evidence merge](https://github.com/liuifrec/radiation-edge-ai/pull/67) · [December 3 main CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46996170443) · [November 30 main CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46350863823) · [Installed application and acquisition records](docs/INSTALLED_KL720_ACCEPTANCE_20261202.md)

## Research direction

The project is a ground-based research demonstrator. Public NASA microscopy
supports the space-radiation-biology benchmark; the wider model collection
supports prospective RERF research applications. Current evidence does not
establish RERF assay validation, mission integration or flight qualification.
The [research narrative](docs/SPACE_RADIATION_BIOLOGY_NARRATIVE.md) and
[manuscript outline](manuscript/OUTLINE.md) separate completed evidence from
planned comparisons.

## License

Source code is licensed under BSD-3-Clause (see [LICENSE](LICENSE)). Third-party
datasets, model weights and upstream code retain their original licenses and
terms. A successful local conversion does not by itself authorize redistribution
of those assets.
