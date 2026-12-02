"""Prepare and run one first-ReLU range constraint in the pinned native KL720 INT8 flow."""

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
CANDIDATE = "stardist-fixed-repeat-clean12-int8-first-relu-range-v3"
TARGET = "functional_1/conv2d_1/Relu"
GRAPH = "206a7e4ca94a1ed71fd7c47820e82b1475326ed93c0eef913deba000f8556ec4"
INPUTS = "da918fab71b6c9a5668db46c60aa2623a06fd776a5fe77a69682d122855672af"
SDK = "e6a85ae2241d1d90fa6f060e438ed9d513ee9f62d0f2b5b1bbb42a2a554a8393"
CONFIG = "be9767690c95a46e64c1a91905a09f8edd79ed9b664cb560f3a19ace9e663791"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(test, reason):
    if not test:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def prepare(args):
    import onnx
    import onnxruntime as ort
    from stardist_bie import load_tensor, prepared
    from stardist_training_precision import CLEAN_BIE, nearest

    policy = read(Path(__file__).resolve().parents[2] / "docs/STARDIST_STEM_RANGE_V3.json")
    graph = args.graph / "optimized.onnx"
    bie = args.ancestor / "stardist_fixed_repeat.bie"
    checked(
        sha(graph) == GRAPH
        and sha(bie) == CLEAN_BIE
        and sha(args.intervention) == policy["causal_training_score_sha256"],
        "Changed causal evidence, BIE or graph",
    )
    meta = args.metadata / "radix.json"
    checked(
        sha(meta) == "5c51270ec98b60718c30e7aa66c9e728922f81cb6f2ed65d9dd26de4b06793d4",
        "Changed native first-ReLU descriptor",
    )
    record = read(meta)[TARGET]
    (scale,), (radix,) = record["output_scale"], record["output_datapath_radix"]
    checked(
        len(scale) == len(radix) == 32 and record["output_datapath_bitwidth"] == [8],
        "Different stem",
    )
    with zipfile.ZipFile(bie) as z:
        (input_info,) = json.loads(z.read("ioinfo.json"))["input"]
    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    name = TARGET + ":0"
    (out_tensor,) = [v for v in model.graph.value_info if v.name == name]
    model.graph.output.append(out_tensor)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    max_value = np.zeros(32)
    fields = []
    for r in prepared(args.inputs, INPUTS)["calibration"]:
        projected, _ = nearest(load_tensor(args.inputs, r), input_info)
        (activation,) = session.run([name], {"fluorescence": projected})
        checked(
            activation.shape == (1, 32, 320, 320) and np.isfinite(activation).all(),
            "Wrong stem activation",
        )
        maxima = activation.max(axis=(0, 2, 3))
        max_value = np.maximum(max_value, maxima)
        fields.append(
            {"id": r["id"], "input_sha256": r["input_sha256"], "max_per_channel": maxima.tolist()}
        )
    upper = 127 / (np.exp2(radix) * np.asarray(scale))
    shifts = np.ceil(np.log2(np.maximum(max_value / upper, 1.0))).astype(np.int32)
    new = (np.asarray(radix) - shifts).tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    config = args.output / "config.json"
    write(config, {TARGET: {"scale": scale, "radix": new}})
    write(
        args.output / "preparation.json",
        {
            "candidate": CANDIDATE,
            "config_sha256": sha(config),
            "graph_sha256": GRAPH,
            "inputs_sha256": INPUTS,
            "ancestor_bie_sha256": CLEAN_BIE,
            "causal_training_score_sha256": sha(args.intervention),
            "fields": fields,
            "old_radix": radix,
            "new_radix": new,
            "shift_bits": shifts.tolist(),
            "train_max": max_value.tolist(),
        },
    )


def generate(cfg_digest):
    import ktc
    import onnx
    from stardist_bie import load_tensor, prepared
    from sys_flow.run import gen_fx_model

    inputs, out = Path("/inputs"), Path("/evidence")
    cfg = Path("/config/config.json")
    graph = Path("/graph/optimized.onnx")
    checked(
        sha(cfg) == cfg_digest == CONFIG
        and sha(graph) == GRAPH
        and sha(Path(inspect.getfile(gen_fx_model))) == SDK,
        "Changed config, graph or native SDK",
    )
    gate = prepared(inputs, INPUTS)
    conf = read(cfg)
    checked(
        set(conf) == {TARGET}
        and set(conf[TARGET]) == {"scale", "radix"}
        and all(len(v) == 32 for v in conf[TARGET].values()),
        "Constraint must target only the 32 first-ReLU channels",
    )
    shutil.copyfile(str(cfg), str(out / "config.json"))
    receipt = {
        "candidate": CANDIDATE,
        "model_version": "0003",
        "status": "started",
        "config_sha256": cfg_digest,
        "graph_sha256": GRAPH,
        "inputs_sha256": INPUTS,
        "sdk_sha256": SDK,
    }
    try:
        model = ktc.ModelConfig(32804, "0003", "720", onnx_model=onnx.load(str(graph)))
        samples = [load_tensor(inputs, r) for r in gate["calibration"]]
        flow = out / "kneron_flow"
        ret = gen_fx_model(
            model.onnx_path,
            {"fluorescence": samples},
            720,
            datapath_range_method="percentage",
            data_analysis_pct=0.999,
            data_analysis_16b_pct=0.999999,
            data_analysis_threads=2,
            datapath_bitwidth_mode="int8",
            weight_bitwidth_mode="int8",
            model_in_bitwidth_mode="int8",
            model_out_bitwidth_mode="int8",
            cpu_node_bitwidth_mode="int8",
            percentile=0.001,
            outlier_factor=1.0,
            quantize_mode="default",
            p_output=str(flow),
            compiler_tiling="default",
            mode=1,
            optimize="o0",
            quan_config=conf,
        )
        checked(ret is not None and len(ret) > 0, "Native flow rejected the first-ReLU constraint")
        report = flow / "model_fx_report.json"
        filename = read(report)["kdp720/bie"]
        checked(
            Path(filename).name == filename and (flow / filename).is_file(), "Missing returned BIE"
        )
        bie = out / "stardist_stem_range.bie"
        shutil.copyfile(str(flow / filename), str(bie))
        meta = out / "metadata"
        meta.mkdir()
        library = ctypes.CDLL("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
        dump = library.dump_radix_json
        dump.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
        dump.restype = None
        dump(720, os.fsencode(bie), os.fsencode(meta))
        receipt.update(
            status="bie_generated", bie_sha256=sha(bie), precision_report_sha256=sha(report)
        )
    except (Exception, SystemExit) as exc:
        receipt.update(status="failed", error=repr(exc))
        raise
    finally:
        write(out / "worker.json", receipt)


def launch(args):
    config = args.config / "config.json"
    prep = read(args.config / "preparation.json")
    checked(
        prep["candidate"] == CANDIDATE
        and prep["config_sha256"] == sha(config) == CONFIG
        and sha(args.graph / "optimized.onnx") == GRAPH
        and sha(args.inputs / "inputs.json") == INPUTS,
        "Different pilot inputs",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    work = args.output / "work"
    work.mkdir()
    here = Path(__file__).resolve()
    mounts = []
    for path, name in (
        (args.config, "config"),
        (args.inputs, "inputs"),
        (args.graph, "graph"),
        (here, "pilot.py"),
        (here.with_name("stardist_bie.py"), "stardist_bie.py"),
    ):
        mounts += ["-v", f"{path.resolve()}:/{name}:ro"]
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "3g",
        "--memory-swap",
        "3g",
        *mounts,
        "-v",
        f"{args.output.resolve()}:/evidence",
        "-w",
        "/evidence/work",
        "--entrypoint",
        "/usr/bin/timeout",
        IMAGE,
        "-k",
        "10",
        "1200",
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        "/pilot.py",
        "--generate",
        sha(config),
    ]
    with (work / "vendor.log").open("xb") as stream:
        code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    write(
        work / "launch.json",
        {"returncode": code, "command": cmd, "log_sha256": sha(work / "vendor.log")},
    )
    return code


if __name__ == "__main__":
    if sys.argv[1:2] == ["--generate"]:
        generate(sys.argv[2])
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, params in (
        ("prepare", ("graph", "ancestor", "inputs", "metadata", "intervention", "output")),
        ("generate", ("graph", "inputs", "config", "output")),
    ):
        p = sub.add_parser(action)
        for param in params:
            p.add_argument(param, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        sys.exit(launch(args))
