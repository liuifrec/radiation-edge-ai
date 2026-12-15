# Project status

**Updated December 15, 2026 (Japan time).** Four routes have qualified on the Windows workstation and physical KL720. NASA R1 v2 and ResNet18 INT16 estimate 53BP1 burden, Spotiflow general localizes foci and DNAi v3 reconstructs DNA fibers. For each route, the evidence identifies the output used for engineering comparison and the scope of the biological reference. [Reviewer evidence and assay results](reviewer_revision/README.md) · [Rebuild the six figures offline](../reader/figures/README.md) · [Windows operator instructions](RESEARCH_WORKSPACE.md)

The [resident workspace candidate](KL720_DEVELOPMENT_CANDIDATE.md) reuses the verified model for up to 32 successful batch submissions. The staged run completed 32 Spotiflow batches on one upload, released automatically, then processed a nine-window DNAi field as submission 33 in the same workspace. The permanent installation remained at `98b66fa`.

For distinct images, median time from job creation in a ready workspace through verification of exports fell from 11.420 to 3.429 s per DNAi field and from 8.123 to 0.493 s per Spotiflow crop. These [KL720 workflow comparisons](KL720_SUCCESSIVE_RUNS_20261215.md#matched-results) used `81ed4d2` and `00328dd`. Cold DNAi slowed by 0.234 s and the paired median peak commit increased by 212 MiB on distinct fields. The earlier CPU comparisons below retain their original scope.

## Earlier workstation evidence

On December 2, PRs #62–65 merged at `3da0647a` and all six main CI jobs passed. The four physical acquisitions used `8f4da80`. The original efficiency study (PR #66) completed 1,776 verified acquisitions in 213 sessions. Fresh Spotiflow was faster on KL720 in all eight pairs. Each resident route had higher median throughput on CPU. DNAi used fewer host core-seconds on KL720. Whole-system energy remains unmeasured. [December 2 integration CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46794437656) · [Original efficiency results](KL720_EFFICIENCY_REPRODUCTION.md)

PR #67 added a separate restricted-CPU DNAi comparison. Across six paired technical blocks on one training field, the median within-pair KL720/CPU ratios were 0.916 for verified fields/s and 0.846 for host core-seconds/field. Admission required fiber count and spatial identity. Tract-length equivalence and accuracy on independent fields remain open. Different runs and admission rules limit comparisons with the original campaign. [Frozen protocol](reviewer_revision/DNAI_SENSITIVITY_PROTOCOL.md) · [Paired results and intervals](reviewer_revision/DNAI_SENSITIVITY_RESULTS.md)

The installed Windows application passed all four registered examples on KL720 0xAA06244C. Four uploads produced 12 verified replies. Named examples preserve acquisition metadata and can be previewed or replaced with compatible research images. A separate two-nucleus R1 batch used one resident model per backend. [Installed results and timings](INSTALLED_KL720_ACCEPTANCE_20261202.md) · [Setup and updates](WINDOWS_LOCAL_SETUP.md)

Two physical ResNet18 reference panels produced
96 exact signed outputs, with all 48 response packets identical across runs.
The four-pipeline catalogue records engineering qualification, assay accuracy,
independent-source validation and measured physical performance.
[Milestone and replay evidence](FOUR_MODEL_KL720_MILESTONE_20261130.md)

On December 2 the Windows application ran the corrected Spotiflow adapter on 47 NASA crops and the DNAi v3 adapter on three registered RGB fields. Each panel used one model upload and produced per-image overlays, measurement tables and packet receipts. On December 1 R1 and ResNet18 each matched their deployed reference on eight paired NASA training crops. All six paired batch times favored the FP32 CPU on this workstation. [December 2 measurements and receipts](RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs) · [December 1 comparison](RESEARCH_ACQUISITION_RESULTS_20261201.md)

## Direction and evidence boundary

NASA public microscopy anchors routine local NPU operation. The platform adds complementary assays where a released model and measured engineering evidence support a useful next step. The methods manuscript and software release record the results. Prospective RERF protocols address independent sources and acquisition standards. [Workspace and capability matrix](RESEARCH_WORKSPACE.md) · [Development roadmap](PLATFORM_DEVELOPMENT_ROADMAP.md) · [Manuscript figures and reproducibility](../manuscript/EVIDENCE_INDEX.md)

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
| DNAi v3 | The ordinary-input Windows adapter matched all 27 registered window outputs, three physical masks and all 35 valid fiber measurements | The registered fields yielded 12, 13 and 10 physical fibers. This deployment comparison reuses the public intergrader images. | [Measured fields](RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs) |
| Spotiflow `general` | The 47-crop Windows acquisition matched the signed outputs, point coordinates and target assignments from the original 63-case panel | Native NASA bag MAE was 11.724 foci/nucleus. The hardware result establishes deployment fidelity on these inputs. NASA burden accuracy remains unqualified. | [Windows panel](RESEARCH_ACQUISITIONS.md#december-2-ordinary-input-kl720-runs) · [Original conversion](PROGRESS_EVIDENCE_20261124.md#e06-spotiflow-conversion-and-physical-qualification) |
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

The v4 evidence package records scientific source `75d0339a`. The final reviewed head `7da111ef` corrected a plotting-variable name and retained identical figure outputs. PR #67 merged at `6fdb0413` on December 3 (Japan time). All six CI jobs passed on the reviewed head and the merged main revision. [Reviewed head CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46841316386) · [Merged main CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46996170443) · [Figure sources at the merge](https://github.com/liuifrec/radiation-edge-ai/tree/6fdb04134dacc47666c58be2a58ac68286408b0d/reader/figures)

All six main CI jobs also passed on the November 30 integration at `418c656`. [November 30 CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46350863823)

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
2. Evaluate a separately identified MNFinder graph that replaces decoder spatial replication and the Softmax operation. The placement report for the released graph listed 12 reshapes, four transposes, eight feature-map tiles and one reciprocal (25 CPU-listed operators). The all-neural gate stopped quantization. A replacement requires native-output parity and a fresh all-neural placement result. [Measured placement](CANDIDATE_INVESTIGATIONS_20261202.md#mnfinder-attention) · [Original acceptance criteria](MNFINDER_ENGINEERING_V1.json)
3. Use the [claim and evidence matrix](reviewer_revision/CLAIM_EVIDENCE_MATRIX.csv) and [figure package](../reader/figures/README.md) for methods review. Each assay has its own reference, units and cohort.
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

## Candidate deployment results on 2 December 2026

The four established KL720 routes remain the operational set. StarDist reached full-neural placement after an exact fixed-shape replacement for three nearest-neighbor expansions. Its clean default INT8 simulation missed the prespecified numerical and instance limits on the 16-field panel. The resulting reproduction guide records both heads, per-field measurements and investigation of training-only precision. The campaign also tested the other released-model candidates in separate experiments. [StarDist qualification and measurements](STARDIST_KL720_CANDIDATE.md) · [deepBlink experiment](https://github.com/liuifrec/radiation-edge-ai/pull/64) · [MNFinder and other candidate experiments](https://github.com/liuifrec/radiation-edge-ai/pull/63)

## December 15 development results

StarDist V5, V6 and V7 all failed the unchanged training screen. They passed all field limits on 6, 2 and 5 of 12 fields, respectively. V7 predicted 212 nuclei against 219 references with 211 matches, missing both the 2% count-error limit (3.20%) and 0.98 F1 minimum (0.97912). None advanced to a new held-out evaluation or physical qualification. [Results and decoder investigation](KL720_SUCCESSIVE_RUNS_20261215.md#stardist-qualification)

StarDist's two synthetic range requests each produced one shared grid. V4 still exceeded the first-ReLU range on 22 channels. The aligned V5 graph passed placement, FP32 parity and the complete descriptor check before failing the numerical screen. [Measurements and replay](STARDIST_KL720_CANDIDATE.md#training-only-channel-alignment-on-15-december-2026)

A local resident-batch comparison on 15 December 2026 reproduced 146 of 146 registered KL720 replies across 18 jobs with one load per job. Overlapping input preparation reduced median NASA R1 loop time from 105.16 to 86.35 ms. Launch-to-exit times were longer in all four comparisons, and DNAi also had a slower resident loop. [Timing definitions, CPU packing and physical evidence](KL720_RESIDENT_BATCH_20261215.md)

The DNAi follow-up reproduced the 21-field archive and reduced median reconstruction and export time from 5.72 s to 2.61 s across four paired host replays after code-cache population. Two further physical jobs matched all 18 replies. The separate StarDist training diagnostic reproduced the same two per-field failures with the last shared activation and the FP32 output layers, leaving the rejection in place. [DNAi controls](KL720_RESIDENT_BATCH_20261215.md#dnai-host-follow-up) · [StarDist localization](STARDIST_KL720_CANDIDATE.md#v5-feature-localization-on-four-training-fields)
