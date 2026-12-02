"""Exercise a named range constraint on a two-convolution synthetic KL720 fixture."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TARGET = "probe_relu"
REQUEST = {TARGET: {"scale": [1, 1, 1, 1], "radix": [7, 6, 5, 4]}}


def fixture():
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("probe_input", TensorProto.FLOAT, [1, 1, 32, 32])
    y = helper.make_tensor_value_info("probe_output", TensorProto.FLOAT, [1, 1, 32, 32])
    weights = [
        numpy_helper.from_array(np.asarray([1, 2, 3, 4], np.float32).reshape(4, 1, 1, 1), "w1"),
        numpy_helper.from_array(
            np.asarray([1, -0.5, 0.25, -0.125], np.float32).reshape(1, 4, 1, 1), "w2"
        ),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["probe_input", "w1"], ["hidden"], name="probe_conv1", kernel_shape=[1, 1]
        ),
        helper.make_node("Relu", ["hidden"], ["after_relu"], name=TARGET),
        helper.make_node(
            "Conv", ["after_relu", "w2"], ["probe_output"], name="probe_conv2", kernel_shape=[1, 1]
        ),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "range_contract", [x], [y], initializer=weights),
        opset_imports=[helper.make_opsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def run(out):
    import ktc
    from sys_flow.run import gen_fx_model

    out.mkdir(parents=True, exist_ok=False)
    sample = np.linspace(-1, 1, 1024, dtype=np.float32).reshape(1, 1, 32, 32)
    for name, constraint in (("default", None), ("named", REQUEST)):
        directory = out / name
        directory.mkdir()
        model = ktc.ModelConfig(32805, "0001", "720", onnx_model=fixture())
        gen_fx_model(
            model.onnx_path,
            {"probe_input": [sample, sample[:, :, ::-1, :].copy()]},
            720,
            data_analysis_threads=1,
            mode=1,
            optimize="o0",
            quan_config=constraint,
            p_output=str(directory),
        )
        summary = json.loads((directory / "model_fx_report.json").read_bytes())
        bie = directory / summary["kdp720/bie"]
        metadata = directory / "metadata"
        metadata.mkdir()
        dll = ctypes.CDLL("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
        dump = dll.dump_radix_json
        dump.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
        dump.restype = None
        dump(720, os.fsencode(bie), os.fsencode(metadata))
        shapes = json.loads((metadata / "SnrShapeInfo.json").read_bytes())["dp_info"]
        (node,) = shapes["after_relu"]["node_name"]
        descriptor = json.loads((metadata / "radix.json").read_bytes())[node]
        scale, radix = descriptor["output_scale"][0], descriptor["output_datapath_radix"][0]
        data = {
            "target": node,
            "requested": constraint,
            "scale": scale,
            "radix": radix,
            "distinct_requested_grids": name == "named"
            and np.array_equal(
                np.exp2(radix) * scale, np.exp2(REQUEST[TARGET]["radix"]) * REQUEST[TARGET]["scale"]
            ),
            "bie_sha256": hashlib.sha256(bie.read_bytes()).hexdigest(),
        }
        with (directory / "range.json").open("x") as f:
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--graph-only", action="store_true")
    args = parser.parse_args()
    if args.graph_only:
        with args.output.open("xb") as stream:
            stream.write(fixture().SerializeToString())
    else:
        run(args.output)
