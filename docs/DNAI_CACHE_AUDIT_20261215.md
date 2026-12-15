# DNAi v3 cache audit, 15 December 2026

## What the earlier times establish

At the start of this cycle (`81ed4d2`), [the previous measurements](KL720_RESIDENT_BATCH_20261215.md) covered a single training image, `train_V0_1135`, in two different comparisons.

| Comparison | Observed time | Interpretation |
| --- | --- | --- |
| Replay of nine saved KL720 outputs, four pairs with fresh host processes | 5.72 s vs 2.61 s median export time | The updated path combined an already populated Numba disk cache and a new three-class operation. One separate initial population took 15.76 s including export. The pairwise comparison cannot isolate the effect of either change. |
| Two physical jobs in order on the same image | 13.410 s then 10.253 s from launch through process exit | Each job uploaded the NEF once and matched nine device replies. Compiler lookups went from 0 hits and 10 misses to 5 hits and 0 misses. One pair cannot estimate typical savings on new images. |

Both times include scientific processing. Only the second comparison includes physical inference. Historical replay checks covered 21 fields and 189 windows. They checked implementation agreement and supplied no new biological validation. The original evidence remains in `scratch/kl720_host_followup_20261215` under the data root.

## What can be reused

The two process-local setup caches in `research_assay_batch.py` each hold one entry. On the fixed path they share a key for the registered DNAi model, graph and NEF digests, upstream wrapper digests and input geometry. The wrapper check also requires the supported MONAI and Albumentations versions. Geometry is one 1024 x 1024 RGB field at 0.26 micrometres per pixel, clarity 1, nine 512 x 512 windows, 256-pixel stride and 50% overlap. A different fixed geometry or clarity is rejected.

| Entry | Dependencies and invalidation | Content |
| --- | --- | --- |
| RGB transform | Shared key, channel means and standard deviations, and the loaded Compose, Normalize and ToTensorV2 implementations. A changed key rebuilds the transform. | A callable. Each incoming image is independently read, preprocessed, normalized and tiled. |
| Stitching weights | Shared key, tile size, Gaussian sigma scale 0.125 and the expected SHA-256 of the CPU FP32 weights. An unsupported tile or scale is rejected. Changed weight bytes trigger the original decoder path. | A read-only array, or a cached indication that the original decoder is required. No probabilities are retained. |
| Compiled postprocessing functions | Numba 0.67.0, fixed adapter and the two pinned upstream kernel modules. See the disk and memory checks below. | Executable code for typed signatures in skan and skeletonization. |
| Loaded KL720 model | Independently managed by the device worker and verified against the selected NEF. Connection lifetime and upload counts are separate from host cache statistics. | A loaded model can serve fresh requests. |

The transform and weight computations are defined by the loaded Python functions. Restart the process after replacing code or packages. No application entry holds decoded images, preprocessed tensors, received logits, stitched probabilities, masks, fibers, overlays or exported tables for reuse on another acquisition. These remain case-specific evidence. Neither a repeated filename nor the same decoded content bypasses a device call in a new physical acquisition.

## Compiled-code checks

The new namespace includes the model identifier and registered v3 NEF hash, fixed geometry, Python executable and version, compiler settings, hashes of the host adapter, USB export and cache implementation, and the full staged processing identity. That identity covers processing sources, the editable DNAi modules, library versions and the selected adapter. Numba also checks its own source stamp, signature and target. A key change selects a separate disk namespace. If managed dispatchers still contain incompatible compiled signatures the job requires a fresh host process.

The production cache is confined to the local Windows profile under `AppData/Local/RadiationEdgeAI/Numba`. The new namespace leaves old entries untouched. Existing explicit Numba cache configuration takes precedence. Setting `RADEDGE_DNAI_JIT_CACHE=0` disables the application disk adapter. Only a fresh process clears already compiled signatures.

Each successful export records a sibling manifest of relative filenames and SHA-256 digests for the compiler index and code files. An exclusive namespace lock covers inspection, use and publication. The next job checks the inventory before enabling any Numba reads. Unexpected, redirected, missing, altered or unsealed files cause a bypass. They remain untouched. A busy namespace or an unavailable cache also allows ordinary processing. No failed assay is retried as a cache miss. A failed publication is reported in `publish_error`. The manifest detects accidental corruption within the trusted user profile. It cannot authenticate a writer who can replace both the manifest and executable code. Never supply a cache from an image directory, downloaded archive or result bundle.

## Interpreting receipts

- `dnai_setup` gives per-job hits and misses for the transform and weight constructors. A hit means the constructor was skipped. Image processing still runs.
- `dnai_compilation_cache.cache_state` reports `cold`, `verified`, `disabled` or `invalid`. A verified inventory can still lack a required signature. `setup_error` records a setup failure when present.
- `hits` and `misses` count Numba disk lookup events for the managed dispatchers during the job when enabled. A warm process can record zero of each. `in_memory_signatures_before`, `in_memory_signatures_after` and `new_signatures` count available compiled overloads, including those loaded from disk. They do not count executions.
- `setup_ms` covers cache setup and inventory verification. `compile_ms`, when available, covers Numba compile events during export including nested compilation once. It excludes loading and saving an overload. `publish_ms` covers the final inventory and any manifest write. These intervals fall inside `dnai_export_ms`. Avoid adding them again to elapsed time. Use the complete cold job for end-to-end population cost.
- Count physical acquisitions from fresh job, field and window identities matched to actual device replies. Each complete field requires nine requests and nine replies. Count uploads separately.

For a matched cold comparison, start each arm in its own fresh host process. Before the first export, the private harness may override `research_dnai_cache._cache_base` with a zero-argument function returning an empty absolute directory specific to that arm and session. This hook works at `81ed4d2` and in the revision. Keep the same directory for that session's incoming and repeated jobs. There is no production path override. The procedure leaves operating-system file caches uncontrolled. The incoming-panel script records file and decoded-pixel identities so alternate encodings cannot inflate the count of distinct fields.

## Focused verification

Run the synthetic checks from the development checkout with the project test dependencies.

```powershell
python -m pytest -q tests/test_research_dnai_cache.py tests/test_research_setup_identity.py
```

All 26 tests passed locally. Same-shape synthetic images A, B, A produced their own expected transforms and class maps. Changing normalization, implementation or model identity rebuilt setup. Unsupported stride, clarity or Gaussian scale produced a clear rejection. A changed weight digest forced fallback. Missing, corrupted and unexpected compiler files were bypassed without changes to the files. Algorithm errors propagated.

A separate synthetic addition function in the pinned Numba runtime produced one cold miss, zero lookups with one live signature, then one disk hit using a new dispatcher. After intentional damage to its temporary index the function returned the correct value with disk reuse disabled. These checks used no microscopy models or hardware. Physical qualification, distinct-input membership and timing require the separate device receipts.
