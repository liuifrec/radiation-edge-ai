# Evidence for the four-route microscopy revision

The four deployments address three tasks. R1 and ResNet18 predict nuclear 53BP1 burden, Spotiflow localizes spots and DNAi reconstructs two-color DNA fibers. The evidence supports qualifying a specified science product through conversion, physical execution and interruption on a Windows workstation. A fresh or resident delivery counts only after its route-specific reference and retained products pass verification.

## What each comparison measures

| Assay and membership | Reference and unit | Result and scope |
| --- | --- | --- |
| R1 v2, historical final panel of 2,058 nuclei forming 22 sample means from three female sources in one NASA study | NASA aggregate foci per nucleus at sample level, with equal sample weights | Native FP32 MAE 0.58428. Physical conversion increased every sample mean, by 0.47472 on average. Physical MAE against NASA was 0.79217, an increase of 0.20789. Repeated deployed output can reproduce that displacement exactly. |
| ResNet18, 2,400 nuclei forming 24 development wells from two female sources | NASA well means and native-model means in foci per nucleus | FP32 well MAE 0.69600. Mean absolute conversion displacement fell from 0.08560 (standard INT8) to 0.01339 (full-neural INT16) in the simulator. Label MAEs were 0.71041 and 0.69798. Both candidates preserved 4/4 four-hour contrast directions. Physical word-for-word repeatability used a separate panel of 48 training crops. |
| Spotiflow general, 63 engineering crops including 47 NASA targets | Matched native spot coordinates and per-target assignments | Physical and native coordinate F1 was 0.98889. Fifteen native points were missed and eleven extra points were called. The mean absolute target-count change was 0.06383 over 47 targets; positive and negative assignments can cancel in aggregate. |
| Spotiflow native, annotated NHDF field and separate NASA transfer study | NHDF human centers within five pixels, or NASA well means | On one NHDF training field, 55/78 annotated centers matched among 90 predictions (F1 0.65476). On 12 wells from four NASA training sources, well MAE was 11.724 and 2/6 matched contrasts had the expected direction. The 63-crop engineering replay cannot establish biological accuracy on these sources. |
| DNAi v3, three public annotated fields with four grader masks per field | FP512 computed masks and valid fibers, then human masks assessed separately | Physical versus FP512 valid-fiber F1 ranged from 0.750 to 0.952. Conditional matched total tract-length MAE ranged from 0.212 to 1.075 µm. The three mean foreground Dice values for device versus the four graders were 0.538, 0.302 and 0.343. Donor independence is unestablished. |
| DNAi CPU audit and separate sensitivity, one previously used training/calibration field | One-to-one valid FP512 fiber identities, red/green lengths in µm, green/red ratio unitless | Restricted CPU reconstruction recovered all 11 same valid fibers with identical lengths. KL720 recovered those 11 identities with tract differences. Count-and-identity admission supports timing for that specific product and field. |

The [claim matrix](CLAIM_EVIDENCE_MATRIX.csv) identifies original receipts, units, source counts and remaining evidence needs. The [issue matrix](REVIEWER_ISSUE_MATRIX.csv) records the disposition of reviewer questions. The [literature ledger](LITERATURE_LEDGER.csv) identifies prior work and the measurement boundary for each power source.

### Signed sample-level errors

For each sample, `converted − label = (native − label) + (converted − native)`. The mean absolute error at each stage averages the absolute sample residuals. An absolute value can increase or decrease when a conversion shift changes the sign of an individual residual. Adding MAEs would lose this information. [Paired sample data](scalar_sample_errors.csv) and [source-level summaries](scalar_error_summary.csv) include all registered samples for these two comparisons.

```sh
python scripts/analysis/reviewer_scalar_evidence.py --verify docs/reviewer_revision
```

A custodian with the historical data tree can rebuild both CSVs from five SHA256-verified tables using `--data-root DATA_ROOT --out NEW_DIR`. The portable check uses the public paired values. Documented NASA roles and source names apply within the original experiment. Additional independent studies or specimens would be needed to estimate transport to a new population.

## Time, memory and delivery boundaries

| Quantity | Start, end and interpretation |
| --- | --- |
| Fresh qualified wall and CPU | The Windows Job Object covers process launch through exit, including interpreter, model open/upload, host work, reconstruction, export and shutdown. The controller adds elapsed time and process CPU for the subsequent independent verifier. That verifier is sequential and outside the job. |
| Resident service | Begins after initialization and the start barrier; includes the request producer, readiness authentication, service, case-product verification and retention, inner journaling, and any scheduled observation tail or companion completion. The end barrier, shutdown, subsequent receipt audit and process teardown lie outside this interval. |
| Event availability | Ends when the verified case receipt has been written and hashed. Per-event resource sampling and the journal append follow this timestamp. Scheduled-arrival latency includes queue delay. |
| Initialization and upload | Runtime construction includes opening a CPU session or starting the PLUS worker and loading a NEF. The recorded model-upload interval is a component of initialization. A batch reuses its one model load for its lifetime. |
| Prepared neural operation | CPU measures the prepared model forward. KL720 measures worker send through receive. Host-side array/file preparation, IPC with the worker, packet processing, decoding and checks take place in the enclosing workflow. These nested intervals cannot be added to full delivery wall. DNAi uses nine windows per field. |
| Host resources | Process-tree user plus kernel CPU is in core-seconds. Whole-job peak committed bytes measure launch-to-exit allocation. The periodic sum of working sets samples resident pages at particular events and may double-count shared pages. Neither measured value gives electrical energy. |

The [original block table and intervals](../evidence/efficiency_20261202_results.md) retain every arm. The primary estimand is a within-block KL720/CPU ratio or KL720-minus-CPU difference. Each paired technical block contributes once. Different source crops, repeated deliveries, companion previews and technical blocks have different denominators. The four-route benchmark used 213 arms, 105 CPU/device pairs and 1,776 qualified deliveries. Throughput depended on workflow and boundary; in the eight primary pairs for each route the median resident rate ratio was below one for all four. Spotiflow's fresh rate ratio was 1.118 and its resident ratio was 0.588. Lower host CPU for a particular route or configuration does not measure battery life.

The earlier 12-slot ground mission exercised stored-input CPU replay. The separate physical recovery experiment repeated a six-slot stored-input plan through interruption and resume with CPU and KL720, retaining the deliberate missed slot. Neither experiment sampled a specimen during the run. See the [reader figure package](../../reader/figures/README.md) for exact membership, comparable outputs and commands, and the [sensitivity protocol](DNAI_SENSITIVITY_PROTOCOL.md) for the subsequent experiment.

## Reproduction and use

Six main figures are available from the self-contained [reader package](../../reader/figures/README.md). It supplies redistributable derived numbers, model and configuration identities, source units, plot commands and expected figure checks. The [CPU audit](../CPU_PILOT_ENDPOINT_AUDIT.md) links per-window, field, instance and pilot-arm tables. Rebuilding physical inference requires the identified device, licensed software and qualified local artifacts. Reader-side figure rendering and arithmetic verification have independent commands.

Compact deployment feasibility, disconnected electrical endurance, acquisition from a live microscope and biological performance in independent specimens require additional measurements. A defensible next test for compact-host cost is the same full qualified resident field on a specified compact host with calibrated, synchronized electrical measurements of host input and accelerator path. For assay transfer, predeclare source-level splits and score predictions against independent labels, including unmatched instances and per-source errors.
