# Evidence for the four-route microscopy methods study

## Merged reviewer evidence, December 3, 2026

The workstation study asks which measurements survive fixed-point conversion, whether interrupted acquisition can reproduce local outputs, and how much time and host CPU each workflow uses. R1 and ResNet18 measure burden, Spotiflow localizes foci and DNAi measures DNA fibers. The claim matrix identifies each comparator, scientific unit, source count and cohort. [Four-route evidence summary](../docs/reviewer_revision/README.md) · [Claim and evidence matrix](../docs/reviewer_revision/CLAIM_EVIDENCE_MATRIX.csv)

| Figure | Plotted evidence |
| --- | --- |
| 1. Spot localization | CPU and KL720 predicted coordinates for one NASA crop, plus paired differences in target-mask counts on 47 crops. [Point coordinates](../reader/figures/data/spot_points.csv) · [Count pairs](../reader/figures/data/spot_counts.csv) |
| 2. ResNet18 precision | Simulator displacement from native FP32 in foci/nucleus on 24 development sample means and 12 exposed-minus-sham contrasts from two sources. [Sample means](../reader/figures/data/bag_pairs.csv) · [Matched contrasts](../reader/figures/data/matched_contrasts.csv) |
| 3. Physical submissions | USB send-through-receive times for 2,244 historical transactions. R1 contributed 2,058 nuclei, DNAi 27 windows and Spotiflow 63 crops. ResNet18 ran the same 48 training nuclei twice, with 48 submissions per run. [Individual timings](../reader/figures/data/usb_calls.csv) |
| 4. Recovery and packet formation | A 12-slot CPU virtual schedule and four later paced six-slot CPU/KL720 traces on stored inputs. The local packet repeated after restart within each backend. [CPU schedule](../reader/figures/data/historical_schedule.csv) · [Paced traces](../reader/figures/data/physical_missions.csv) |
| 5. Deployment boundaries | Recorded replay, Windows host and physical USB stages, with prospective microscope and transmission stages. [Component and evidence states](../reader/figures/data/deployment.csv) |
| 6. Workflow resources | Verified throughput and host core-seconds per acquisition across 64 paired fresh/resident blocks in the original campaign, plus paced Spotiflow and TIFF-preview latency. [Session rows](../reader/figures/data/performance_arms.csv) · [Input membership](../reader/figures/data/performance_membership.csv) |

The [standalone reader guide](../reader/figures/README.md) gives one offline command per figure, the pinned dependencies and checks for all 18 PNG, PDF and numerical outputs. It rebuilds from derived tables. Repeating the original physical inference requires the source microscopy, registered models and licensed KL720 runtime. The later six-pair DNAi restricted-CPU analysis used a separate count-and-spatial-identity criterion on one training field. Its source is the [sensitivity arm table](../docs/reviewer_revision/dnai_sensitivity_arms.csv) and its [paired results](../docs/reviewer_revision/DNAI_SENSITIVITY_RESULTS.md).

The v4 package records scientific source `75d0339a`. The final plotting-name correction at the reviewed PR head `7da111ef` reproduced the same figure bytes. PR #67 merged on December 3 (Japan time) at `6fdb0413`. All six jobs passed on the reviewed head and on the merge. The installed Windows application is `98b66fa`; its physical example acquisitions used `8f4da80`. [Reader package at the immutable merge](https://github.com/liuifrec/radiation-edge-ai/tree/6fdb04134dacc47666c58be2a58ac68286408b0d/reader/figures) · [Reviewed head CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46841316386) · [Merged main CI](https://github.com/liuifrec/radiation-edge-ai/actions/runs/46996170443) · [Installed application evidence](../docs/INSTALLED_KL720_ACCEPTANCE_20261202.md)

## Installed application evidence, December 2

The efficiency study used original training/development images across four routes. The paired replicate is a run block. The public tables account for 213 sessions, 1,776 verified acquisitions and 456 companion ingestions. Four additional R1/Spotiflow mission traces reproduced scientific outputs and packet bytes on restart within each backend. Endpoint verification and annotated biological accuracy have separate sources. [Frozen schedule and acceptance rules](../docs/KL720_EFFICIENCY_PROTOCOL_20261202.md) · [Paired effects and all scheduled arms](../docs/evidence/efficiency_20261202_results.md) · [Mission and proposed instrument deployment](../docs/KL720_EFFICIENCY_REPRODUCTION.md)

The shortcut launched the committed Windows application for four authenticated examples. Four uploads, 12 verified replies, endpoint agreement, and the paired CPU/KL720 timing are recorded with their input membership and device identity. These observations establish deployed workflow agreement on the named witnesses. [Measurements, limits and reproduction](../docs/INSTALLED_KL720_ACCEPTANCE_20261202.md)

## December 1 methods evidence map

The December 1 working title was “A ground-based multi-model edge AI platform for quantitative radiation microscopy.” The four entries below document that historical figure map.

| Figure | Evidence and membership | Scope |
| --- | --- | --- |
| 1. Research workspace | Recorded application and measurements views from the public NASA Spotiflow demonstration. The original panel includes 47 labelled target-nucleus crops. [Input manifest and commands](../docs/SPOTIFLOW_RESEARCH_BATCH.md) | Illustrates the operator workflow, image overlay and measurement export |
| 2. ResNet18 precision | Original FP32, standard INT8 BIE and full-neural INT16 BIE on 2,400 known development nuclei, 24 sample means and 12 paired contrasts. Rebuild the paired tables with the command below. [Regression results](../docs/NASA_RESNET18_NEURAL16_DEVELOPMENT_RESULTS.md) | Mean and maximum absolute sample-mean shifts failed at standard INT8. Full-neural INT16 passed all eight frozen engineering limits |
| 3. Physical qualification | R1 scores for 2,058 nuclei, 27 DNAi window logits, 63 Spotiflow crops and two runs on the same 48 ResNet training witnesses. [Timing, membership and signed-output evidence](../docs/FOUR_MODEL_KL720_MILESTONE_20261130.md) | The archived timing boundary is USB send through receive. Each endpoint has its own fidelity test |
| 4. Recoverable ground mission | Eleven delivered acquisitions and one scheduled miss, with interrupted and uninterrupted CPU trials. [Schedule, packet measurements and reproduction commands](../docs/PUBLIC_GROUND_MISSION.md) | Ground-irradiated public inputs, actual offline inference and packet bytes. Arrival times and link budget were simulated |

The November 30 private author edition contained six figures covering the workflow schematic, workspace, assay examples, precision, hardware and ground mission. The December 1 map identifies the evidence used in the revision. Candidate model diagnostics are retained in the [candidate records](../docs/PRETRAINED_MEASUREMENT_CANDIDATES_20261130.md).

The December 1 paired application measurements cover R1 and ResNet18 on the same eight training acquisitions. Six paired trials retain process-to-result times, initialization, preparation, CPU forward or USB exchange, and case export. The integrated Spotiflow attempt supplies a stopped descriptor gate and no paired measurements. [Measured workflow and receipt index](../docs/RESEARCH_ACQUISITION_RESULTS_20261201.md)

## November 30 planning outline

The following four-figure plan predates the six-figure November 30 edition.

| Figure | Research question and panels | Executable source and evidence | Interpretation |
| --- | --- | --- | --- |
| 1. Running a research assay | Import a microscopy crop or a manifest, select a model and backend, inspect coordinates or masks, follow a result to the receipt | Windows workspace and external Spotiflow research batch. Capture screenshots using only the demonstrator inputs. Export an actual overlay and its matching table row | Reproducible local operation. Report supported input shape and any supplied target mask |
| 2. Retention of the NASA response | Paired sample means and exposed-minus-sham changes by source, radiation and time. Include standard INT8 failure and full-neural INT16 | `scripts/analysis/report_resnet_precision_regression.py`; paired tables and two-source development audit. The 24 bags yield 12 contrasts. Supplement the figure with R1's separate historical panel | Refers to OSD-366 ground irradiation. R1 and ResNet use different panels. Sample means carry the biological reference. Physical ResNet measurements cover 48 training witnesses |
| 3. What the image models measure | Show matched FP512/physical DNAi class maps for all three fields, counts and instance F1. Show released native vs converted point detections on fixed crops, including a masked target nucleus | Authenticated exports via `radiation_edge_ai.reference_results` and Spotiflow training-source demo. DNAi archive includes field-level fiber counts, foreground Dice, length and ratio disagreements | A high point-match F1 against native measures deployment fidelity. DNAi instance preservation and biological reference accuracy need separate comparisons |
| 4. Cost on physical hardware | Plot load per model and USB median/p95 per unit. Show host timing only where recorded and distinguish the two ResNet batches. Report NEF bytes and compiler allocations | November 30 manifest and the physical timing and memory tables. 2,058 R1 nuclei, 27 DNAi windows, 63 Spotiflow crops and two × 48 ResNet submissions | Host costs depend on the measured boundary. A compiled address span excludes firmware and host RAM. Energy was unmeasured |

Report the NASA development reference MAE of 0.695999 foci/nucleus for original FP32 and 0.697980 for full-neural INT16. The all-zero mean error on physical witnesses refers to exact simulator agreement there. DNAi v3 physical counts against FP512 were 12/14, 13/11 and 10/11. The Spotiflow engineering panel matched native points at F1 0.988889, while its original NASA training-source bag MAE was 11.724. Include both comparisons. [NASA development results](../docs/NASA_RESNET18_NEURAL16_DEVELOPMENT_RESULTS.md) · [Four-model evidence](../docs/FOUR_MODEL_KL720_MILESTONE_20261130.md)

## Supplement and reproducibility checklist

The public DNAi demonstration reopened three fields and twelve reader masks from Zenodo v2. All 24 recomputed foreground Dice values (two sets of predictions per annotation) reproduced the archived comparisons to within 1e-12. Mean physical-to-reader foreground Dice across the four graders was 0.538 for `1__tile_4`, 0.302 for `2__tile_9` and 0.343 for `16__tile_5`. For `2__tile_9`, grader H4 contributed zero valid fibers while H1, H2 and H3 contributed 10, 10 and 16. Retain that row and its denominator in the supplement. [Acquisition and comparison command](../docs/RESEARCH_WORKSPACE.md#reproduce-the-public-dna-fiber-comparison)

The paired NASA regression figure can be rebuilt from the authenticated external tables. This rerun reproduced the historical PNG and all four CSV hashes. The regenerated PDF has a new file identity. Run the following command from the checkout with its `src` on `PYTHONPATH`, using an environment with NumPy and Matplotlib.

```powershell
$data = 'D:\radiation-edge-ai-data\scratch'
python scripts/analysis/report_resnet_precision_regression.py --run "$data\nasa_resnet_neural16_dev_20261127_v1" --historical "$data\nasa_resnet18_female_bie_readout_20261118T060725Z_438c78b7\comparison" --out "$data\resnet_paper_figure_new"
```

- **S1, datasets and membership.** Record accession, acquisition date, license, version, public file identities, prespecified exclusions, source/experiment IDs, and annotations available for the endpoint. The NASA BPS benchmark permits unrestricted use and contains projections of nine-plane stacks. DNAi v2 includes 20 test images with four graders each and specifies CC BY 4.0. Provide dataset attribution with every reused panel. [NASA BPS registry](https://registry.opendata.aws/bps_microscopy/) · [DNAi data record](https://zenodo.org/records/18868353)
- **S2, deployment chain.** Record original training source, graph boundary, weights, ONNX, BIE and NEF hashes where available, channel order, input and output layouts, radix, scales, toolchain and device identity. Include both Spotiflow output heads and both ResNet native and transport scalar descriptors. Authenticate the November 30 evidence index at `eeca18f1958072c3967b192988bbad079d1ad33864584965f50f7b04e72b2a66`.
- **S3, measurements.** Archive unrounded predictions, units, grouping code, criteria frozen before each readout, failures and exact memberships. Record matching distances or IoUs, unmatched detections, denominators and differences by field/source. Previously examined panels are regression or descriptive demonstrations.
- **S4, physical benchmarks.** Separate cold load, resident USB exchange, host processing, number of uploads and actual observations. Preserve raw-response links, receipt digests and the two repeatability batches. Missing latency components should remain blank.
- **S5, candidates.** Record checkpoint license separately from code and data. Native results precede graph parity, IP placement, PTQ, compiled simulator and device acquisition. Report the last completed stage for each candidate, including failed graph exports or accuracy checks.
- **Before submission.** Regenerate each plot from its designated frozen tables into a new external directory. Compare all numerical data and paired membership, inspect figure labels/scale and contributor attribution, build and install the source release, and run the regression suite. Keep scientific files under their original access and distribution terms.

## Prospective RERF RP objectives

1. **Acquisition and reference standardization.** With participating laboratories, record optics, physical pixel size, objective, exposure, channels and z sampling. Compare reader annotations on prespecified fields and stages. Establish an auditable blinded reference workflow, including discordance resolution.
2. **Independent biological qualification.** Enroll previously unused sources under approved governance. Select the primary endpoint before access. Estimate donor/experiment-level variance from a dedicated pilot, choose margins with biological investigators, power a source-level paired design, and lock the analysis before unblinding. Independent units are donors or experiments, not the number of nuclei in a field. Include missingness and acquisition-site sensitivity analyses.
3. **Research deployment.** Assess operator workload, failure recovery, acquisition-to-result latency and reproducibility across sites. Use de-identified research identifiers, access controls and an agreed data-retention plan. An RP application can cite current engineering receipts as feasibility evidence while requesting support for these prospective aims.

## Candidate evidence recorded on 2 December 2026

StarDist's fixed-repeat graph retained both FP32 heads and acquired full KL720 neural placement. Its clean default INT8 BIE predicted 260 nuclei against 250 in the native software, with 243 matched at IoU ≥ 0.5 across the 16 existing engineering fields. Pooled F1 fell below 0.98 (observed 0.953) and count drift exceeded 2% (observed 4%). The linked records contain all field comparisons, the calibration split correction and the training-only precision measurements. [StarDist results and reproduction](../docs/STARDIST_KL720_CANDIDATE.md) · [StarDist evidence identities](../src/radiation_edge_ai/hardware/stardist_screen.json)

The same campaign preserved separate experiments on the released deepBlink model and on MNFinder, COMPASS, Perilipin2 and DeepFoci. Their stage-specific receipts support the corresponding engineering dispositions. [deepBlink experiment](https://github.com/liuifrec/radiation-edge-ai/pull/64) · [MNFinder and other candidate experiments](https://github.com/liuifrec/radiation-edge-ai/pull/63)

For StarDist, four training-only traces and a matched FP32 suffix experiment found first-ReLU range clipping sufficient to violate the probability limit in three acquisitions. The subsequent named-range pilot failed its descriptor gate, with zero of 32 requested channel grids reproduced. This successor has no inference or physical fidelity measurement. [Training intervention and emitted descriptor comparison](../docs/STARDIST_KL720_CANDIDATE.md#one-first-relu-range-pilot)
