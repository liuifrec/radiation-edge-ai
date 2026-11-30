"""Registered NASA native-scale FITC and DAPI preparation used by both burden pipelines."""
import numpy as np


def prepare_burden(fitc, dapi):
    """Prepare one matched pair of native fluorescence planes as float32 NCHW."""
    fitc, dapi = np.asarray(fitc), np.asarray(dapi)
    if fitc.ndim != 2 or fitc.shape != dapi.shape or any(not 1 <= size <= 256 for size in fitc.shape):
        raise ValueError("FITC and DAPI require matched 2D crops with each axis between 1 and 256 pixels")
    height, width = fitc.shape
    top, left = (256-height)//2, (256-width)//2
    tensor = np.zeros((1, 3, 256, 256), dtype=np.float32)
    for index, plane in enumerate((fitc, dapi)):
        if plane.dtype.kind not in "uif" or not np.isfinite(plane).all():
            raise ValueError("Expected finite real-valued FITC and DAPI planes")
        with np.errstate(over="ignore", invalid="ignore"):
            x = plane.astype(np.float32, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("Fluorescence values exceed the FP32 input range")
        # The frozen training code evaluated these scalar percentiles separately.
        lo = float(np.percentile(x, 1.0))
        hi = float(np.percentile(x, 99.5))
        if hi > lo:
            scaled = (x - lo) / (hi - lo)
            if not np.isfinite(scaled).all():
                raise ValueError("Input intensity range cannot be normalized in FP32")
            tensor[0, index, top:top+height, left:left+width] = np.clip(scaled, 0., 1.)
    return tensor
