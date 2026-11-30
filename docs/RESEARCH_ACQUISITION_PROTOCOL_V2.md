# Prospective research acquisition adapter checks

These checks apply to newly implemented host adapters. Frozen model advancement gates and previous receipts retain their original scope.

* Compare original FITC/DAPI TIFF preparation bitwise with the eight training arrays specified in `scripts/check_burden_acquisition.py`. Preserve both channels, native geometry and the zero channel.
* Score those eight raw pairs through one CPU session per registered burden model. Compare each prediction with that same graph evaluated on the authenticated original tensor at absolute tolerance 0 and relative tolerance 0. Verify grouping, finite scalars and model identity. Record numerical fidelity separately from biological performance.
* Start DNAi raw RGB input verification with the existing three published development fields. Require a declared 0.26 µm/pixel, 1024 × 1024 RGB input, the original channel policy, nine windows and one FP512 session. Compare all 27 prepared input arrays to original windows bitwise. Compare all output logits, reconstructed masks and valid fiber counts to archived FP512 results bitwise or exactly as applicable.
* For new-input USB batch code, use an injected SDK double to test exactly one upload for multiple images, descriptor mismatch handling, echoed request identifiers, raw packet retention, failure stop and cleanup. Independently verify authenticated historical packing/retrieval examples offline where available. A live research batch and fresh physical end-to-end latency require separate approval.
* An arbitrary acquisition receipt records observations, sample membership, model identity, processing scope and timings. Biological qualification and historical expected predictions are separate records.
