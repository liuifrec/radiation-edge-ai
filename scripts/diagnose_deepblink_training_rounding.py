"""Compare one registered training crop's BIE error with ideal rounding on its terminal grid."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from deepblink_smfish_bie import IMAGE, INPUTS_SHA256, POLICY, REGISTERED_BIE, inputs, sha, tensor


def terminal_grid(reference, decoded, codes):
    """Fit the code axis on this training crop and test only values in its observed code range."""
    values = reference.ravel().astype(np.float64)
    actual = decoded.ravel().astype(np.float64)
    words = codes.ravel().astype(np.float64)
    if np.unique(words).size < 2:
        raise ValueError("A constant fixed channel cannot identify the scale")
    step, origin = np.linalg.lstsq(np.column_stack((words, np.ones_like(words))), actual, rcond=None)[0]
    if step <= 0:
        raise ValueError("Unexpected fixed-to-float relationship")
    residual = float(np.max(np.abs(actual - (step * words + origin))))
    nearest = np.rint((values - origin) / step)
    interior = (nearest >= words.min()) & (nearest <= words.max())
    if not interior.any() or residual > 1e-6:
        raise ValueError("The simulator outputs do not identify a common linear terminal grid")
    err = np.abs(values[interior] - actual[interior])
    ideal = np.abs(values[interior] - (step * nearest[interior] + origin))
    return {"step": float(step), "origin": float(origin), "max_decode_residual": residual,
            "observed_code_range": [int(words.min()), int(words.max())],
            "compared_cells": int(interior.sum()), "all_cells": len(words),
            "ideal_terminal_mae": float(ideal.mean()), "observed_bie_mae": float(err.mean()),
            "cells_over_half_step": int(np.count_nonzero(err > step/2 + residual + 1e-6))}


def simulate():
    import ktc

    source = np.load("/input.npy", allow_pickle=False)
    for mode in ("float", "fixed"):
        result, = ktc.kneron_inference([source], input_names=["image"], bie_file="/model.bie",
                                      platform=720, data_type=mode)
        np.save("/evidence/" + mode + ".npy", np.asarray(result), allow_pickle=False)


def run(placement, prepared, measured, out):
    import onnxruntime as ort

    receipt, policy = inputs(prepared, INPUTS_SHA256, POLICY)
    entry = receipt["calibration"][0]
    arr = tensor(prepared, entry)
    graph, bie = placement / "optimized.onnx", measured / "fixed_pooling_int8.bie"
    if sha(graph) != policy["optimized_sha256"] or sha(bie) != REGISTERED_BIE:
        raise ValueError("The frozen FP32 graph or retained BIE differs")
    out.mkdir(parents=True, exist_ok=False)
    (out / "work").mkdir()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(graph), opts, providers=["CPUExecutionProvider"])
    reference, = session.run(None, {session.get_inputs()[0].name: arr})
    np.save(out / "optimized.npy", reference, allow_pickle=False)
    input_path = prepared / (entry["id"] + ".npy")
    cmd = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--cpus", "2",
           "--memory", "3g", "--memory-swap", "3g", "-v", f"{input_path.resolve()}:/input.npy:ro",
           "-v", f"{bie.resolve()}:/model.bie:ro", "-v", f"{out.resolve()}:/evidence",
           "-v", f"{Path(__file__).resolve()}:/diagnose.py:ro",
           "-v", f"{Path(__file__).with_name('deepblink_smfish_bie.py').resolve()}:/deepblink_smfish_bie.py:ro",
           "-w", "/evidence/work", "--entrypoint", "/usr/bin/timeout", IMAGE, "-k", "10", "240",
           "/workspace/miniconda/bin/python", "-B", "-u", "/diagnose.py", "--worker"]
    with (out / "vendor.log").open("xb") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    record = {"scope": "training-only mechanism diagnosis", "id": entry["id"], "input_sha256": sha(input_path),
              "graph_sha256": sha(graph), "bie_sha256": sha(bie), "vendor_returncode": rc,
              "numpy_version": np.__version__, "onnxruntime_version": ort.__version__,
              "vendor_image": IMAGE, "vendor_log_sha256": sha(out / "vendor.log")}
    if not rc:
        decoded = np.load(out / "float.npy", allow_pickle=False)
        codes = np.load(out / "fixed.npy", allow_pickle=False)
        if (decoded.shape != (1,64,64,3) or decoded.shape != reference.shape or codes.shape != decoded.shape
                or decoded.dtype != np.float32 or codes.dtype != np.int32 or not np.isfinite(reference).all()
                or not np.isfinite(decoded).all()):
            raise ValueError("Unexpected training output")
        record["array_sha256"] = {name: sha(out / (name+".npy")) for name in ("optimized", "float", "fixed")}
        record["channels"] = {name: terminal_grid(reference[...,i], decoded[...,i], codes[...,i])
                              for i, name in enumerate(("probability", "row_offset", "col_offset"))}
    (out / "diagnosis.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        simulate()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("placement", "prepared", "measured", "out"):
            parser.add_argument(name, type=Path)
        raise SystemExit(run(**vars(parser.parse_args())))
