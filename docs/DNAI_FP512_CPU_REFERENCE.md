# DNAi FP512 CPU reference replay

The Windows workflow can compare the original FP512 reference with a fresh CPU inference run. It uses only the three archived fields `1__tile_4`, `2__tile_9` and `16__tile_5`. Each field already has nine registered three-channel 512 × 512 windows. The registered Kneron-optimized floating ONNX graph has SHA256 `a901d1b309a9a0e5026febd5070252787e4b110a2a7d2828e16a19364d6094d0`. The model is loaded into one ONNX Runtime CPU session for all 27 windows.

~~~powershell
$env:PYTHONPATH = "src"
$data = "D:\radiation-edge-ai-data"
& "$data\envs\dnai311\Scripts\python.exe" -m radiation_edge_ai.dna_fiber.research_reference_cpu --data-root $data --out "$data\scratch\new_dnai_fp512_reference"
~~~

The source fixes the graph, input manifest, per-window input inventory, per-field mask inventory and historical fiber counts by SHA256. It also authenticates the nine archived logit files and stitched-probability file for each field. The latter hashes were recorded from the existing FP512 archive before this CPU replay. All 27 model inputs are exactly those used in the historical physical panel.

The runner applies the original CPU ONNX settings, Gaussian blending at 50% overlap, DNAi segmentation and fiber extraction. Each field produces a fresh class map and a labelled side-by-side view of archived and replayed segmentations. Windows remain in their original normalized geometry. The CLI saves per-window neural timing and numerical error to `windows.csv`, field measurements to `measurements.csv` and model, runtime and output identities to `receipt.json`. The `bitwise_reproduced` field requires identical logit and probability words, masks and fiber counts. If differences occur, the measured differences and outputs are preserved under the new run directory.

This route concerns fixed-reference reproducibility. The KL720 physical qualification and grader-supported instance comparisons have their own evidence. [Four-model milestone](FOUR_MODEL_KL720_MILESTONE_20261130.md)

## November 30 CPU measurements

All 27 logit arrays and three stitched probability arrays reproduced the original FP512 values bit for bit. All 3,145,728 segmentation class pixels matched. Per-field valid fiber counts and median neural times were as follows.

| Field | Archived and replayed valid fibers | Median CPU ms/window |
| --- | ---: | ---: |
| `1__tile_4` | 14 | 137.33 |
| `2__tile_9` | 11 | 143.06 |
| `16__tile_5` | 11 | 148.35 |

One ONNX Runtime 1.29.0 CPU session served the entire panel. Session creation took 282.78 ms after scientific imports and artifact verification. Median neural inference across the 27 windows was 143.06 ms. A Windows observer sampled the process peak working set every two seconds, obtaining a maximum of 1,305,874,432 bytes for the complete runtime.

Under the external data root the receipt is `scratch/platform_research_20261130_v1/dnai_fp512/receipt.json` with SHA256 `5f7166d190884d6dfdc801d6486b0946692ff2ca6c94ac0730ebbc83ddd6c290`. The per-window CSV has SHA256 `64862646beabe3214c4bcce6750cd6b18cfd7aac8659ca49c01cc49c8e68e10a`. The corresponding field measurement CSV has SHA256 `7ee33b62ed112a2cdeb23cd9a5072061628920a168c5f70749af07ee481dca50`.
