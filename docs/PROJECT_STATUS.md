# Project status

**Updated December 1, 2026 (Japan time).** Two physical ResNet18 panels produced
96 exact signed outputs, with all 48 response packets identical across runs.
The four-pipeline catalogue records engineering qualification, assay accuracy,
independent-source validation and measured physical performance.
[Milestone and replay evidence](FOUR_MODEL_KL720_MILESTONE_20261130.md)

The December 1 research-input campaign passed the R1 and ResNet18 qualification panels. Spotiflow uploaded once and stopped before inference. Across the two passing routes, six paired trials favored the FP32 CPU for complete batch time on this host. [Matched acquisition report](RESEARCH_ACQUISITION_RESULTS_20261201.md)

## Direction and evidence boundary

The first methods manuscript brings the four-model hardware evidence together with routine Windows operation and public-data demonstrations. Prospective RERF protocols address independent sources and acquisition standards. [Workspace and capability matrix](RESEARCH_WORKSPACE.md) · [Development roadmap](PLATFORM_DEVELOPMENT_ROADMAP.md) · [Manuscript figures and reproducibility](../manuscript/EVIDENCE_INDEX.md)

The platform supports ground-based, multi-assay radiation microscopy. Public NASA images anchor the radiation-response demonstration. A released model can enter the engineering collection on the strength of measured deployment fidelity. Suitability for an individual assay depends on its accuracy against the corresponding reference endpoint. Prospective RERF sample evaluation is a future research objective.

PRs #53–58 merged into main at or before `418c656`. Its tracked tree
matches the locally verified integrated source `e51981e`. The release
candidate brings together the research workspace, supported image inputs,
paired comparisons and recoverable CPU ground-mission workflow.
[Candidate scope](RELEASE_CANDIDATE.md) · [Acquisition evidence](RESEARCH_ACQUISITION_RESULTS_V2.json)

At the historical November 30 inspection, GitHub main `11c86f4` contained #47. The #48 implementation
`2d043a7` had merged into the dependency branch at `d360e86`. The local
integration merged those histories with an identical tree to the qualified
#48 implementation before adding this milestone. The November 20 source and
evidence remain separately identifiable. [Source recovery record](WINDOWS_POC_SOURCE_RECOVERY_20261126.md)

The catalogue integration recovers the Spotiflow checkpoint and variant records
and their original qualification chain. `radedge-models --list` and the desktop
model-list action expose the collection using the host interpreter alone.

## Model and assay status

Deployment fidelity and biological accuracy are independent qualifications.
Agreement with a native model identifies retained behavior; accuracy against
manual annotations or NASA references identifies task performance.

| Model / track | Deployment evidence | Task-specific accuracy and disposition | Evidence |
| --- | --- | --- | --- |
| NASA R1 v2 / R1CountNetV1 | Historical physical validation is recorded in the repository; a fresh 2,058-nucleus replay was reported | Original seven biological-fidelity criteria passed within the documented cohort; retain as the NASA reference | [E01](PROGRESS_EVIDENCE_20261124.md#e01-nasa-r1-v2) |
| DNAi v3 | Repeated 27-window physical replays and downstream reproduction reported | Retain as the physical DNA-fiber reference; three-field characterization is not broad human-ground-truth validation | [E04](PROGRESS_EVIDENCE_20261124.md#e04-dnai-reference-and-candidates) |
| Spotiflow `general` | Archived physical receipt for all 63 engineering inputs verified offline against the qualified higher-precision NEF and input identities | Hardware-qualified for this configuration. Native NASA bag MAE was 11.724 foci/nucleus. NASA biological accuracy remains unqualified. | [E05](PROGRESS_EVIDENCE_20261124.md#e05-pretrained-native-screen), [E06](PROGRESS_EVIDENCE_20261124.md#e06-spotiflow-conversion-and-physical-qualification) |
| NASA MobileNetV2 | Female-fold training FP32 parity and standard INT8 PTQ passed. A real KL720 fixed simulator evaluated 2,400 paired development nuclei. | Seven of eight engineering gates passed. Mean absolute bag shift was 0.084169 foci/nucleus (limit 0.05). NEF compilation is blocked. Male-1 remains excluded. | [Qualification, source metrics and reproducibility](NASA_MOBILENET_V2_FEMALE_QUALIFICATION.md) |
| NASA ResNet18 standard INT8 | Frozen female development BIE | Six of eight limits passed. Mean and maximum absolute bag shifts failed. | [Recovery and replay](NASA_POC_PTQ_RECOVERY.md) |
| NASA MobileNetV2 higher precision | Training-only datapath16 and neural16 simulator comparisons | Both variants failed source non-regression. | [Paired attribution](NASA_CROSS_ARCHITECTURE_PRECISION_RESULTS.md) |
| NASA ResNet18 full-neural INT16 | Two physical 48-witness runs, one model upload per run, zero maximum and mean decoded error | Known development panel passed 8/8. Prospective biological accuracy awaits new sources. | [Development](NASA_RESNET18_NEURAL16_DEVELOPMENT_RESULTS.md) · [Physical milestone](FOUR_MODEL_KL720_MILESTONE_20261130.md) |
| DNAi v4 / v5 | V4 physical characterization reported; v5 conversion and diagnostic results retained | Grader-supported losses remain; both experimental, with v3 retained | [E04](PROGRESS_EVIDENCE_20261124.md#e04-dnai-reference-and-candidates) |
| Spotiflow `synth_complex` | Six of 63 original ONNX cases exceeded the frozen raw-output tolerance | Conversion blocked; preserved spot counts do not override the failed raw-output gate | [E06](PROGRESS_EVIDENCE_20261124.md#e06-spotiflow-conversion-and-physical-qualification) |
| Perilipin2 | Full-model compiler DMA failure persists after isolated probes and a split projection | Experimental; no complete KL720 deployment | [E07](PROGRESS_EVIDENCE_20261124.md#e07-other-microscopy-workstreams) |
| γH2AX / micronuclei | Annotated-data readers and diagnostic measurements reported | Current detector results do not establish useful assay accuracy | [E07](PROGRESS_EVIDENCE_20261124.md#e07-other-microscopy-workstreams) |

The four reference pipelines cover three endpoints. R1 v2 and ResNet18 both
measure burden with distinct trained architectures and source histories.
The R1 v2 historical study supplies held-out biological-source evidence.
The ResNet18 physical panel establishes engineering fidelity on training witnesses.

## What is runnable from this repository

The published base provides the NASA R1 v2 replay, a shared NASA three-model
training/export workflow, early graph screening, and existing DNAi execution
and audit tools. It now also includes the experimental Windows desktop,
Perilipin2 Track A analysis/QC and compiler-isolation tooling. Start with the [NASA quickstart](NASA_LOCAL_NPU_QUICKSTART.md)
and the [historical unified release guide](UNIFIED_KL720_V0_11_RELEASE.md).
Both require the documented external artifacts and runtime environments.

The pretrained catalogue covers both released Spotiflow checkpoints. NASA R1
v2 and DNAi v3 retain their assay-specific commands. The desktop catalogue
action can inspect historical status and local artifact availability before
either scientific libraries or PLUS are installed. The Spotiflow CLI runs a
single two-dimensional crop using an explicit backend. The Windows launcher
provides offline preflight, archived simulator decoding and opt-in physical
smoke and panel modes. The frozen contract accepts 113–128 pixels per axis.
Larger fields need separate tiling and duplicate-handling evidence.
[Runtime and replay guide](SPOTIFLOW_RUNTIME_RECOVERY.md)

The list below tracks integration gaps recorded at the PR #35 base. The recovered NASA PTQ reader now verifies both legacy Windows and portable calibration paths against their original hashes. [NASA recovery and commands](NASA_POC_PTQ_RECOVERY.md)

- The unified NASA batch adapter supports `cpu-onnx`; historical physical NASA
  inference uses a dedicated runner that loads its model once.
- The KL720 worker retains the single-output INT8 route and adds the registered
  Spotiflow higher-precision input and two output heads. Only the
  `general/full_int16_transport` variant is eligible for the Spotiflow USB launcher.
- New trained exports now serialize calibration filenames with portable forward
  slashes. Reading existing frozen Windows manifests remains a separate import.
- Existing assay registrations and architecture candidates retain their own
  contracts. A selectable architecture or desktop assay does not qualify a
  checkpoint for the pretrained collection.

The historical [integration plan](POC_INTEGRATION_PLAN.md) records the source recovery sequence. For current backend support, use the [workspace capability matrix](RESEARCH_WORKSPACE.md#capability-matrix).

## Software and freeze status

All six main CI jobs passed on `418c656`. Device evidence comes from the identified physical runs above. [Main CI results](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46350863823)

At the November 24 base, [GitHub CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/45304236354)
passed all six jobs, including native Windows NASA and desktop checks. During
PR #26/#27 integration, the identical combined tree passed **484 tests**, with
**34 skips** requiring Windows or the external frozen Track A archive.
These are software checks, not vendor or physical biological validation.
The investigator separately reported 579 passes and 19 skips in the NASA
environment, 77 offline Spotiflow passes and a passed opt-in USB test for the local integration;
overlapping suites must not be added together.

The investigator froze commit `fa5047fd20c104de98f62ad39641a17fee1489dc` under
local tag `poc-kl720-multimodel-2026-11-20`. Git reported its bundle valid with
complete history. The snapshot copied 12 evidence files and hashed 12 Spotiflow
binary files; a hash inventory does not itself back up the binaries. Independent
artifact backup and a restoration check remain unconfirmed here. See
[E08](PROGRESS_EVIDENCE_20261124.md#e08-local-freeze-and-source-integration).

## Ordered next milestones

1. Run the [Windows workspace](RESEARCH_WORKSPACE.md) with supported inputs and retain assay-level outputs, model identities and timing.
2. Extend endpoint coverage with released micronucleus and comet models on annotated public data. [Candidate shortlist](PRETRAINED_MEASUREMENT_CANDIDATES_20261130.md)
3. Assemble the [methods manuscript](../manuscript/EVIDENCE_INDEX.md) from the public demonstrations and physically measured deployments.
4. Develop the prospective RP using the [independent-source protocol](NASA_INDEPENDENT_SOURCE_CAMPAIGN_20261130.md). Preserve the [clipping analysis](NASA_RESNET18_SATURATION_20261130.md), precision failures and [measured simulator costs](NASA_RESNET18_CSIM_COST_20261130.md).

## Interpretation rules

- NASA `avg_nfoci` is a sample/well mean; per-nucleus regression outputs remain
  latent burden scores, not individually supervised focus counts.
- The historical holdout is already examined. New model selection uses grouped
  development data; broader confirmation needs genuinely unused sources or
  acquisitions. Nuclei are not independent biological replicates.
- Reused engineering panels remain useful regression panels. Repeatedly
  comparing candidates on them does not create independent assay validation.
- Spotiflow's physical point F1 of 0.988889 is agreement with native Spotiflow.
  DNAi correspondence to FP512 is not a substitute for human-reference accuracy.
- The [NASA post-release audit](NASA_R1_V2_POSTRELEASE_AUDIT.md) governs the
  historical claim: the biological-reference agreement/failure pattern was
  preserved, but literal FP32 predicted-sign identity was not.
- CPU preprocessing and postprocessing are explicit. Report neural CPU
  partitions separately, and distinguish device exchange from complete local
  workflow timing. Higher-precision fixed-point inference is not FP32 inference.
