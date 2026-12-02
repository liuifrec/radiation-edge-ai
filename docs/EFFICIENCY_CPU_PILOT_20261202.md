# DNAi CPU comparator admission

The installed DNAi FP512 CPU graph keeps ONNX Runtime graph optimization disabled. This separate pilot changes only host scheduling. It compares the original runtime settings with two intra-op threads, one inter-op thread and spinning explicitly disabled for both pools. NASA and Spotiflow retain their installed two-intra/one-inter configuration.

Use the nine archived, hash-verified prepared windows of public training field train_V0_1135. Run two paired blocks in original/limited then limited/original order, creating a new CPU session for each arm. Record whole-field forward wall and process user-plus-kernel CPU seconds, ORT identity and per-window exact equality with the archived FP32 logits. These are prepared-input development trials used for comparator selection, separate from the main experiment.

Admit the limited configuration for three descriptive resident CPU sessions only if all nine outputs exactly match in each run, at least one paired median time or CPU cost improves by 10% or more and the other increases by no more than 20%. If it fails, retain its result and the installed comparator. Retain all pilot costs. It cannot replace the primary CPU result.
