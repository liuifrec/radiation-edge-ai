# Spotiflow research batches

Use Spotiflow general to locate point-like signals in new, single-channel microscopy crops. The PyTorch and ONNX Runtime CPU options share the released normalization, network heads, peak threshold, subpixel localization and mask assignment. Each invocation loads its model once for the batch. The registered variant name identifies the graph used by the four-model milestone. Both CPU backends produce FP32 neural outputs.

## Run a batch

From the source checkout with the registered Spotiflow 0.6.5 environment, use the following PowerShell command. The CLI accepts a single TIFF or NumPy plane, a nonrecursive folder of images, or a UTF-8 CSV. Folder selection treats every supported file as an input, so use a manifest when images and masks share a folder.

~~~powershell
$env:PYTHONPATH = "src"
python -m radiation_edge_ai.research_batch --model spotiflow/general@full_int16_transport --backend onnx --input "D:\microscopy\cases.csv" --data-root "D:\radiation-edge-ai-data" --out "D:\radiation-edge-ai-data\scratch\my-first-spot-run"
~~~

Select an existing Spotiflow Python environment or install the project with its `spotiflow` extra. The pretrained catalogue supplies the paths and SHA256 of the released weights, ONNX graph and threshold. Use a fresh output directory under the configured external data root. Ordinary CPU research runs do not require Docker or a KL720. The physical playback command and device evidence remain in the deployment catalogue.

For first-time native use with an empty external model tree, run `python scripts/research_batch_nasa_demo.py stage-native --data-root D:\radiation-edge-ai-data` from the checkout. This fetches the original 0.6.0 release archive and BSD-3-Clause weight license, then verifies the checkpoint, configuration and threshold against the catalogue. Select `pytorch` to run with these public files. The ONNX option additionally requires the separately registered exported graph under the configured data root. [Upstream release](https://github.com/weigertlab/spotiflow-models/releases/tag/0.6.0)

## Input and measurement contract

Both image axes must be 113 through 128 pixels. Supply one finite, real-valued intensity plane in its native pixel grid. The registered adapter performs the upstream Spotiflow normalization and centered reflect padding to 128 × 128. Select the intended fluorescence channel and projection before import. This workflow does not tile, resize, produce a Z projection or segment nuclei.

~~~csv
item_id,image,channel,mask,target_label,source_id,condition
case-01,images/01.tif,FITC_53BP1,masks/01.tif,4,donor-A,4h
case-02,images/02.tif,grayscale,,,donor-A,4h
~~~

Only `item_id` and `image` are mandatory. The default channel is `grayscale`. A `FITC_53BP1` value records the user's channel assignment. A mask must contain nonnegative integer instance labels at exactly the image geometry. Supply a positive target label present in the mask. Use `image_sha256` and `mask_sha256` to enforce known file hashes. Relative paths resolve next to the manifest. Every input and mask is hashed before the batch begins and rechecked at inference.

- `measurements.csv` gives crop counts, target counts when available, source metadata, neural latency and elapsed time from image read to count.
- `points.csv` gives subpixel Y and X in original pixel coordinates, confidence and target membership. Assignment uses the nearest pixel center with ties towards the higher index.
- Each case has raw FP32 heads, points, an overlay and a hashed case record. The blue contour traces the supplied target mask. Green rings indicate spots in the target, orange rings indicate the other spots. All spots are green without a mask. The preview uses display contrast stretching.
- `receipt.json` records model/runtime identities, per-case and CSV hashes, load time and completion status. Load and export costs are outside the per-image input-to-count time. Frozen engineering and biological qualifications are reported in the deployment catalogue.
- Pass `--cancel-file <path>` when starting a job. Creating that file requests cancellation at the next case boundary. Resume with the same arguments and `--resume`, using a fresh, absent cancellation signal. Completed case hashes and original membership are checked before reuse. A changed acquisition requires a new output directory. A completed run is read-only on resume.

## Public NASA demonstration

The pinned locator table contains 47 FITC projections and corresponding publisher nucleus masks, drawn from the historical Spotiflow engineering panel on two previously examined female-fold training sources (44 C57BLM1, 3 BALBCM2). These are nine-plane maximum intensity projections of mouse fibroblast nuclei. The NASA BPS microscopy entry lists unrestricted use, and the associated OSDR accession is OSD-366, DOI 10.26030/v8w4-rg83. [NASA BPS data and terms](https://registry.opendata.aws/bps_microscopy/) · [NASA OSD-366](https://osdr.nasa.gov/bio/repo/data/studies/OSD-366)

The following commands fetch only the 94 pinned TIFFs, verify their hashes and run the CPU comparison. A public locator includes a filename, SHA256, source, condition and target mask label. Neither raw microscopy data nor outputs enter Git. To use already acquired verified TIFFs, add `--cache D:\radiation-edge-ai-data\data\nasa_bps_microscopy\r1_v2_development\images` to `acquire`.

~~~powershell
$env:PYTHONPATH = "src"
$root = "D:\radiation-edge-ai-data"
$demo = Join-Path $root "scratch\spotiflow-public-demo"
python scripts/research_batch_nasa_demo.py acquire --out "$demo\inputs"
foreach ($backend in "pytorch","onnx") {
  python -m radiation_edge_ai.research_batch --model spotiflow/general@full_int16_transport --backend $backend --input "$demo\inputs\manifest.csv" --data-root $root --out "$demo\$backend"
  if ($LASTEXITCODE -ne 0) { throw "$backend inference failed" }
}
python scripts/research_batch_nasa_demo.py compare --native "$demo\pytorch" --onnx "$demo\onnx" --out "$demo\comparison"
~~~

The comparison reauthenticates paired source metadata and raw heads, then measures joined-head error, paired point displacement and exact counts. The target masks identify the nucleus to score. There are no per-focus annotations in this reference. NASA's well summaries support sample-level burden comparisons. The 47 engineering crops have uneven sampling across sources and conditions. In the earlier 1,200-nucleus native training-source screen, general had bag MAE of 11.7242 foci/nucleus and recovered two of six matched radiation directions. The new-input adapter is for exploratory point measurement. [Pretrained model registry](PRETRAINED_MODEL_REGISTRY.md)

The locator can be reproduced with the script's `freeze` subcommand using the original panel JSON and the training-source selection JSON. Both SHA256 identities are checked before use. The historical comparator and device evidence remain in the frozen milestone. [Four-model milestone](FOUR_MODEL_KL720_MILESTONE_20261130.md)
