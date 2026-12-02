# Training-only StarDist input and output precision

This diagnostic applies if the clean default INT8 simulation fails the engineering limits. It uses all 12 previously registered calibration fields in four acquisitions to diagnose the existing BIE. Its sample is in-sample. The 16 engineering fields are excluded from the diagnostic and from choosing a precision change.

Read the input, probability and ray signed codebooks from `ioinfo.json` inside the authenticated clean BIE. On the fixed-repeat optimized FP32 graph compare these counterfactuals with the same unaltered FP32 heads for every training field.

1. Map original FP32 probability and rays to their closest representable output values. This gives a lower bound on the absolute error of the existing output grid.
2. Map the normalized input to the closest representable signed input, rerun the graph and keep the two heads as FP32. This measures sensitivity to the input boundary under nearest rounding, including clipping.
3. Apply both boundaries to measure their joint effect. Record the actual default BIE heads on these same fields to measure the remaining difference from those predictions.

Use the existing probability MAE and maximum error, ray MAE and 95th-percentile error limits for each field. Record every field, every failing check, clipping fractions and the four acquisition groups. A single-boundary change can advance to a training-only pilot if a failing head and criterion recur for the default BIE and the corresponding isolated boundary in at least two different acquisitions while the other isolated boundary passes that criterion. For an input-only candidate, verify the vendor's actual input encoding agrees with the simulated perturbation first. The candidate needs a new identity, pinned settings and a declared resource budget before generation. Check its training behavior before reopening the engineering panel. A residual between the joint boundary control and the actual BIE can arise from neural activation or weight quantization, compiler changes or several effects together. Localizing that residual requires additional evidence before selecting a precision change.
