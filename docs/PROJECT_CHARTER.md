# Project Charter

**Research platform direction, December 2, 2026.** The primary deliverable is a Windows microscopy application that runs compatible inputs on the local Kneron KL720 and returns inspectable measurements and overlays. NASA public microscopy is the starting point. Add released models that measure complementary radiation-biology endpoints. Manuscript and release work document the operating application and its evidence. [Workspace capability matrix](RESEARCH_WORKSPACE.md) · [Evidence index](../manuscript/EVIDENCE_INDEX.md)

The [project status](PROJECT_STATUS.md) is the current progress entry point.
The [evidence ledger](PROGRESS_EVIDENCE_20261124.md) distinguishes inspected
repository content from investigator-reported Windows results at the November 24 cut-off. The
[four-model milestone](FOUR_MODEL_KL720_MILESTONE_20261130.md) supplies the subsequent physical evidence and the [platform roadmap](PLATFORM_DEVELOPMENT_ROADMAP.md) defines the next deliverables.
Historical protocols and their acceptance criteria retain their original scope.

## Primary objective

Build an expanding collection of accurate biological-image models that execute
locally on the physical Kneron KL720 NPU. Public NASA microscopy remains the
primary quantitative benchmark. Preserve useful implementations of released
pretrained models, including models whose NASA results do not meet the
task-specific requirements.

The collection supports prospective radiation-biology research, including
potential RERF applications. Current evidence comes from the recorded public
datasets and engineering panels. It does not establish performance on RERF
research material.

The project is a ground-based research demonstrator. Analysis near data
acquisition provides the longer-term space-biology motivation; the
[space narrative](SPACE_RADIATION_BIOLOGY_NARRATIVE.md) records that context.
Mission integration and environmental qualification remain future work.

## Two independent qualification decisions

Every model has both a deployment status and a task-specific accuracy status.

| Decision | Required interpretation |
| --- | --- |
| Deployment fidelity | Identify the exact weights and converted artifacts; distinguish ONNX parity, vendor placement, BIE comparison, NEF integrity and physical execution |
| Reference accuracy | Name the assay, endpoint, dataset, reference type, evaluation stage, metrics and criteria; agreement with a native model is not independent biological truth |

A physically qualified model can remain in the engineering collection while
its NASA accuracy is unsuitable or unresolved. Entry into the NASA
accuracy-qualified subset requires the applicable NASA reference-performance
and deployment criteria. A model's suitability for another assay requires
that assay's own assessment.

This distinction retains the reported Spotiflow implementation without
overriding its unfavorable NASA training-screen result. It also preserves
DNAi v3 as the physical reference while v4 and v5 remain experimental. Detailed
dispositions and evidence provenance belong in the current status and ledger.

Count architecture families, architecture variants, trained checkpoints and
deployment precision variants separately. Additional folds or precision
settings do not create new architecture families. There is no arbitrary ceiling
on useful models in the collection.

## NASA benchmark and scientific controls

The initial task remains NASA BPS / OSD-366 sample-level 53BP1 burden regression.
The existing contract uses native-scale FITC/DAPI crops, a zero third channel,
center padding to 256 x 256 and arithmetic-mean bag aggregation. NASA
`avg_nfoci` is a sample/plate-well reference. Individual regression outputs
remain latent continuous burden scores, not individually supervised counts.

The historical R1 v2 checkpoint is the deployment anchor. It passed its
original seven biological-fidelity criteria within the documented cohort.
The [post-release audit](NASA_R1_V2_POSTRELEASE_AUDIT.md) governs interpretation:
reference-agreement patterns were preserved, but literal FP32 predicted-sign
identity and formal statistical equivalence are not established.

The [three-model campaign](NASA_THREE_MODEL_CAMPAIGN_V1.md) defines the shared
R1CountNetV1/MobileNetV2/ResNet18 development comparison. The
[NASA plan](NASA_MULTI_MODEL_PLAN.md) retains the benchmark and deployment
contracts. Its dated implementation checkpoints are read alongside current
status, rather than used to erase subsequently reported results.

Maintain source-grouped evaluation, training-only calibration and declared
training/search budgets. Keep the previously examined final holdout as a
historical comparison panel for new work. Independent confirmation requires
unused sources or acquisitions; additional nuclei from an already used source
do not establish biological independence.

Use continuous-error metrics, source-specific results and group-aware
uncertainty for continuous endpoints. Define advancement and deployment
requirements before the relevant readout. Preserve failed candidates and
their original criteria. Reused engineering panels remain useful regression
tests without becoming new independent biological validation.

## Shared platform design

Separate four identities: scientific task, trained model, deployment profile
and evaluation record. Share model discovery, artifact verification, device
execution and reporting infrastructure. Keep preprocessing, aggregation,
object reconstruction and biological QC specific to each assay.

Training, adaptation and distillation may use GPUs. Deployed inference should
run locally without CUDA or cloud inference. Record CPU preprocessing and
postprocessing explicitly; CPU neural computation is a separate hybrid
deployment status. Record the actual precision profile, including mixed
fixed-point configurations, rather than describing every deployment as INT8.

Keep the application, scientific environment, Kneron PLUS runtime and compiler
container isolated. Use resident device sessions to amortize model loading
across a batch. Preserve the frozen historical implementations and introduce
versioned profiles for new models and benchmarks.

## Ordered priorities

| Priority | Deliverable | Completion condition |
| --- | --- | --- |
| 1 | Routine Windows operation | Discover installed runtimes and assets, select one of the four models, run supported inputs and export measurements with receipts |
| 2 | Expand to a complementary endpoint | Resolve KL720 placement for the released MNFinder Attention micronucleus classifier with one bounded diagnostic, retaining its published evaluation partition and endpoint |
| 3 | Reproducible public demonstrations | Link input acquisition, exact membership, reference annotations, operator-visible figures and measured timings |
| 4 | First methods paper and prospective RP | Publish the ground-based software and public demonstrations. Propose independent biological qualification, acquisition standards and RERF sample studies as future funded work |

The selected ResNet18 neural16 model passed development regression and physical training-witness replay. Standard INT8 and MobileNetV2 failures retain their frozen decisions. The [development roadmap](PLATFORM_DEVELOPMENT_ROADMAP.md) prioritizes distinct measurement tasks and usable software.

DNAi improvements, Perilipin2 compiler work, gamma-H2AX and micronucleus
development remain useful tracks. Their completion is not a prerequisite for
submitting the first methods manuscript or applying for the prospective RP.

## Research and release outcome

The intended contribution connects model portability, retained biological
measurements and measured local workflow cost. Report cold start, device
exchange and end-to-end timing with their workload definitions. Add memory
and energy claims only when they have been measured.

Publish source and redistributable metadata with the evidence stage named.
External images, model binaries and upstream materials retain their storage
and licensing requirements. A source release must explain how the corresponding
artifacts are obtained or located. Preserve failures and distinguish reported
results from independently inspected evidence. Manuscript claims follow the
completed evidence package; no venue or multi-assay success requirement is
predetermined.
