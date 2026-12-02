# DNAi CPU pilot endpoint audit

On public training image `train_V0_1135`, a restricted-thread CPU reconstruction changed floating-point outputs in all nine windows. The final class mask and the exported valid-fiber table were byte-identical to registered FP512. The archived KL720 also retained every valid FP512 fiber on this field. Its red and green tract lengths differed. This retrospective examination covers one 1024 × 1024 field at 0.26 µm/pixel. FP512 is the computational reference. The pilot provides no human annotations, independent biological units beyond this field or evidence of biological equivalence.

## What the historical pilot retained

Both blocks used the same registered FP32 ONNX graph, source image, nine overlapping normalized 512 × 512 RGB windows, CPUExecutionProvider and ONNX Runtime 1.29.0. Both settings disabled ORT graph optimization. The original used ORT thread defaults. The alternative used two intra-op threads, one inter-op thread and explicitly disabled spinning in both pools. Block 1 ran original then restricted. Block 2 reversed the order. Each arm created a fresh session. The timed interval summed nine prepared forward calls and recorded process user-plus-kernel CPU time. Preparation, reconstruction, verification, startup and export fall outside this timer. [Original admission protocol](EFFICIENCY_CPU_PILOT_20261202.md) · [Historical arms](evidence/dnai_cpu_pilot_20261202/pilot_arms.csv)

| Block | Original wall (s) | Restricted wall (s) | Original process CPU (core-s) | Restricted process CPU (core-s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.25275 | 2.64246 | 12.546875 | 4.937500 |
| 2 | 1.36566 | 2.69363 | 13.531250 | 4.953125 |

The median of the two within-block restricted/original ratios was **2.040871 for wall time and 0.379788 for process CPU**. The recorded exact-window counts were 9/9 for each original arm and 0/9 for each restricted arm. The historical implementation tested dtype and NumPy elementwise exact equality. That test permits opposite signs of zero and stores one boolean per window. The pilot wrote neither run-specific floating-point arrays nor their output digests. The original reference logits, final classes and tract CSV survived in the source acquisition archive. A registered resident CPU event also retained stitched probabilities. The original comparator admission still failed on both exactness and wall time. [Historical pilot implementation](../scripts/analysis/pilot_dnai_efficiency_cpu.py) · [Registered workflow results](evidence/efficiency_20261202_results.md)

The audit authenticated the reference index, both archived backend journals and their source receipts, field identity, nine window positions and input hashes, archived logits, reconstructed products, processing code and scientific dependency versions. It ran **one fresh restricted forward per authenticated window**, without collecting comparative times, and preserved the resulting NPY hashes. Historical restricted-run hashes are unavailable, so these measurements describe the recreation. Both original archived field maps and valid-fiber tables regenerated exactly. Standard and KL720 probabilities regenerated bit for bit against the existing resident CPU and physical arrays. [Diagnostic identities](evidence/dnai_cpu_pilot_20261202/diagnostic.json) · [Audit manifest and product digests](evidence/dnai_cpu_pilot_20261202/audit.json)

## Consequences at three levels

Each candidate is compared with the same archived standard FP512. Window logit differences pool 7,077,888 values (9 × 3 × 512 × 512). Overlapping windows share image pixels. Window probabilities use the production three-channel softmax. The field averages probabilities across the Gaussian-weighted overlap. The exported class mask includes upstream dilation after field argmax. The class-map comparison covers 1,048,576 pixels. The historical greedy one-to-one reconstructed-fiber bounding-box matcher uses IoU ≥ 0.5, with local row indexes breaking ties. [Per-window table](evidence/dnai_cpu_pilot_20261202/windows.csv) · [Field table and complete class confusion matrices](evidence/dnai_cpu_pilot_20261202/fields.csv) · [Historical instance protocol](DNAI_VALID_FIBER_INSTANCE_AUDIT_V0_12.md)

| Endpoint against standard FP512 | Restricted CPU recreation | Archived KL720 v3 |
| --- | ---: | ---: |
| Windows with identical logit bytes / 9 | 0 | 0 |
| Logit values changed / 7,077,888 | 224,344 | 7,077,887 |
| Logit mean / maximum absolute difference | 1.20480e−8 / 3.33786e−6 | 0.654088 / 90.4863 |
| Window probability mean / maximum absolute difference | 5.38256e−11 / 6.55651e−7 | 0.00232589 / 0.991578 |
| Window argmax pixels changed / 2,359,296 | 0 | 2,233 |
| Stitched probability values changed / 3,145,728 | 80,593 | 3,145,717 |
| Stitched probability mean / maximum absolute difference | 2.48946e−11 / 4.17233e−7 | 0.00234602 / 0.930230 |
| Stitched argmax pixels changed | 0 | 716 |
| Final class pixels changed / 1,048,576 | 0 | 845 |
| Foreground Dice | 1 | 0.962875 |
| Candidate reconstructions, all / valid (FP512 12 / 11) | 12 / 11 | 14 / 11 |
| Matched valid fibers / FP512 valid, with unmatched candidate valid | 11/11, 0 | 11/11, 0 |
| Lowest matched valid-fiber IoU | 1 | 0.845091 |
| Red tract absolute error, mean / maximum (µm) | 0 / 0 | 0.291051 / 0.735391 |
| Green tract absolute error, mean / maximum (µm) | 0 / 0 | 0.825881 / 3.936955 |
| Green/red ratio absolute error, mean / maximum | 0 / 0 | 0.055146 / 0.137606 |

All tract and ratio errors above use the 11 spatially matched valid reconstructions. The second instance analysis includes invalid objects to check eligibility. All 12 original reconstructions matched for both candidates, and no matched object changed eligibility. Physical KL720 had two additional invalid objects. The per-instance table records both local identities, bounding boxes, validity, red and green lengths, and signed changes. Choose one population at a time in that table. Its `all` rows include the valid objects. [Per-instance table](evidence/dnai_cpu_pilot_20261202/instances.csv)

## Interpretation for a workflow comparison

This field supports a shared **count and spatial identity** endpoint. One can require identical valid count, a one-to-one match for every reference valid fiber at the historical IoU threshold and zero unmatched valid candidates. The rule treats both candidates identically. Both satisfy it on this field. No transferable biological tolerance for changes to red or green tract length was established here. Equal valid counts and complete spatial matches therefore coexist with a 3.94 µm individual green-tract displacement on KL720. Other DNAi development fields lost or gained valid identities. [Prior physical characterization](DNAI_PHYSICAL_CHARACTERIZATION_AUDIT.md)

Prepared forward CPU savings were 7.609 and 8.578 core-s per field in the two pilot blocks. The primary eight-block registered resident comparison measured a median paired KL720-minus-standard difference of −9.672 process-tree core-s per field. The pilot does not observe how thread scheduling changes cost during host preprocessing, stitching or export. Subtracting these timings would mix measurement boundaries. Any resource comparison with the restricted comparator must keep its evidence separate and state which scientific endpoints are shared. [Original measurement boundaries](KL720_EFFICIENCY_PROTOCOL_20261202.md)

## Reproduction

The four public CSVs and two JSON manifests contain derived measures and digests. The following focused check reads them from a repository checkout using Python and pytest. It covers arm membership, reported denominators, field confusion matrices, spatial matching and tract-error arithmetic.

```powershell
python -m pytest -q tests/test_dnai_cpu_endpoint_audit.py
```

Regenerating the arrays requires the entitled registered optimized ONNX graph, original application and efficiency archives, and the registered DNAi scientific environment, including its upstream source and pinned processing packages. The source is the public DNAi v2 Zenodo training split, `train/images/V0/1135.png`, SHA256 `b89deb9f56eb4f24b463a4d9af4196db2abc930cc3b86446030918038cd973f2`. The protocol uses the project’s registered scale of 0.26 µm/pixel. Supply full paths for the interpreter, data root and a fresh output parent. `recreate` invokes CPU inference once for the nine windows. `score` reads saved arrays and reconstructs the fields offline. Each output directory must be new. [DNAi dataset and upstream attribution](https://zenodo.org/records/18868353) · [Analysis source](../scripts/analysis/audit_dnai_cpu_endpoints.py)

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$campaign = Join-Path $DataRoot 'scratch/efficiency_lssr_20261202'
$limited = Join-Path $AuditRoot 'limited'
$score = Join-Path $AuditRoot 'score'
& $SciencePy scripts/analysis/audit_dnai_cpu_endpoints.py recreate --data-root $DataRoot --campaign $campaign --diagnostic $limited
& $SciencePy scripts/analysis/audit_dnai_cpu_endpoints.py score --data-root $DataRoot --campaign $campaign --diagnostic $limited --out $score
```
