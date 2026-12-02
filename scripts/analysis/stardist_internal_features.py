"""Inspect and map the pinned vendor's internal StarDist feature descriptors."""

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
BIE = "2e4ff49dfcd3737c348e2373a953b2388a462b8e8a8f5f78dc137b66b34364f5"
GRAPH = "206a7e4ca94a1ed71fd7c47820e82b1475326ed93c0eef913deba000f8556ec4"
DIAG = "8e964054107224afd5a9fc6248f056652392747ba61ac3ff3b0068dac3e40e1e"
META = {
    "SnrShapeInfo.json": "6b5b686b5d4c565c911f40bdc6a76a34323c6fd9086a33c24adbd1a014bf32dd",
    "radix.json": "5c51270ec98b60718c30e7aa66c9e728922f81cb6f2ed65d9dd26de4b06793d4",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def ensure(ok, detail):
    if not ok:
        raise ValueError(detail)


def mapping(onnx_path, model_dir, inputs, diagnosis, training, metadata_dir):
    import onnx
    from stardist_bie import prepared
    from stardist_training_precision import INPUTS

    ensure(
        digest(onnx_path) == GRAPH
        and digest(model_dir / "stardist_fixed_repeat.bie") == BIE
        and digest(diagnosis) == DIAG,
        "Changed graph, BIE or training diagnosis",
    )
    protocol = Path(__file__).resolve().parents[2] / "docs/STARDIST_LAYER_PROBE_V1.json"
    ensure(
        hashlib.sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "ef20fb09c99239877cc270948d8b5d1399532e2fdeddc6789d1946b1d9eba5de",
        "Changed internal localization protocol",
    )
    policy = read(protocol)
    report = read(metadata_dir / "metadata.json")
    ensure(
        report["bie_sha256"] == BIE
        and report["image"] == IMAGE
        and report["artifacts"] == META
        and "dump_level" in report["simulator_parameters"]
        and all(digest(metadata_dir / k) == h for k, h in META.items()),
        "Unbound vendor metadata",
    )
    shape = read(metadata_dir / "SnrShapeInfo.json")["dp_info"]
    radix = read(metadata_dir / "radix.json")
    g = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path))).graph
    sizes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*g.value_info, *g.output]
    }
    layers = []
    skipped = []
    for i, n in enumerate(g.node):
        if n.op_type not in ("Relu", "ConvTranspose", "Sigmoid"):
            continue
        name = n.output[0]
        options = [
            (key, d) for key, d in shape.items() if key == name or d["node_name"] == [n.name]
        ]
        if len(options) != 1 or len(options[0][1]["node_name"]) != 1:
            skipped.append(name)
            continue
        vendor, meta = options[0]
        (node,) = meta["node_name"]
        ensure(
            sizes[name] == meta["onnx_shape"] == meta["hw_shape"]
            and meta["hw_c_in_onnx"] == [1]
            and node in radix,
            "Unverified named internal node shape or scale",
        )
        layers.append(
            {
                "index": i,
                "source_tensor": name,
                "source_node": n.name,
                "operator": n.op_type,
                "vendor_tensor": vendor,
                "vendor_node": node,
                "shape": sizes[name],
            }
        )
    ensure(
        len(layers) > 1 and len({x["vendor_node"] for x in layers}) == len(layers),
        "No unique internal maps",
    )
    q = read(diagnosis)
    selected = {}
    for r in q["fields"]:
        if "probability_max_abs" in r["failed"]["default_bie"]:
            selected.setdefault(r["group"], r["id"])
    ensure(list(selected.values()) == policy["members"], "Changed training selection")
    members = []
    for i, r in enumerate(prepared(inputs, INPUTS)["calibration"]):
        if r["id"] not in selected.values():
            continue
        receipt = training / f"field-{i:02d}.json"
        earlier = q["fields"][i]
        ensure(
            digest(receipt) == earlier["witness_sha256"]
            and earlier["id"] == r["id"]
            and read(receipt)["input_sha256"] == r["input_sha256"],
            "Changed training readout",
        )
        members.append(dict(r, training_index=i, heads=read(receipt)["heads"]))
    ensure([r["id"] for r in members] == policy["members"], "Incomplete training sample")
    return {
        "bie_sha256": BIE,
        "graph_sha256": GRAPH,
        "inputs_sha256": INPUTS,
        "diagnosis_sha256": DIAG,
        "metadata_sha256": digest(metadata_dir / "metadata.json"),
        "layers": layers,
        "unmapped": skipped,
        "members": members,
    }


def features(mapping_digest, inputs_only=False):
    import numpy as np
    from sys_flow.inference import get_model_io, inference_dynasty_fx

    out, model, inputs, training, meta = map(
        Path, ["/evidence", "/model/stardist_fixed_repeat.bie", "/inputs", "/training", "/metadata"]
    )
    ensure(
        digest(out / "mapping.json") == mapping_digest and digest(model) == BIE,
        "Different mapped model",
    )
    plan = read(out / "mapping.json")
    ensure(all(digest(meta / k) == h for k, h in META.items()), "Changed metadata")
    scales = read(meta / "radix.json")
    for i, member in enumerate(plan["members"]):
        case = out / f"case-{i:02d}"
        case.mkdir()
        src = inputs / member["input"]
        ensure(digest(src) == member["input_sha256"], "Changed training data")
        x = np.load(str(src), allow_pickle=False)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            local_model = work / "model.bie"
            shutil.copyfile(str(model), str(local_model))
            names, outputs, shapes, io = get_model_io(local_model, 720)
            ensure(
                names == ["fluorescence"] and outputs == ["Identity:0", "Identity_1:0"],
                "Different endpoints",
            )
            os.environ["PARALLEL"] = (
                f"--jobs 1 --results {work}/console/{{#}}/ --joblog {work}/jobs.tsv"
            )
            decoded, _ = inference_dynasty_fx(
                local_model,
                720,
                {names[0]: [x]},
                input_nodes=names,
                out_node_shape=shapes,
                d_ioinfo=io,
                p_working=work,
                dump_level=1 if inputs_only else 2,
            )
            for name, role in zip(outputs, ("probability", "distance")):
                hd = member["heads"][role]
                fp = training / hd["file"]
                ensure(
                    digest(fp) == hd["sha256"]
                    and np.array_equal(decoded[name][0], np.load(str(fp), allow_pickle=False)),
                    "Native simulator differs from the actual public training API",
                )
            (folder,) = work.glob("res_kdp720_*/in_000000.txt/mode_720_piano")
            names_on_disk = sorted(p.name for p in folder.iterdir() if p.is_file())
            write(case / "native_files.json", names_on_disk)
            if inputs_only:
                with zipfile.ZipFile(str(local_model)) as archive:
                    (input_desc,) = json.loads(archive.read("ioinfo.json"))["input"]
                ensure(
                    input_desc["name"] == "fluorescence"
                    and input_desc["bitw"] == 8
                    and input_desc["radix"] == [6]
                    and input_desc["scale"] == [1.0],
                    "Unexpected signed input descriptor",
                )
                fp = folder / "layer_input_fluorescence_fx.bin"
                ensure(fp.is_file(), "This vendor dump level does not expose native input words")
                words = np.fromfile(str(fp), dtype="i1").reshape(x.shape)
                should = np.clip(np.rint(x * 64.0), -128, 127).astype("i1")
                delta = words.astype(np.int16) - should.astype(np.int16)
                target = case / "input.i8"
                shutil.copyfile(str(fp), str(target))
                write(
                    case / "input.json",
                    {
                        "id": member["id"],
                        "input_sha256": member["input_sha256"],
                        "mapping_sha256": mapping_digest,
                        "bie_sha256": BIE,
                        "signed_sha256": digest(target),
                        "native_words": int(words.size),
                        "mismatched_nearest": int(np.count_nonzero(delta)),
                        "largest_word_difference": int(np.max(np.abs(delta))),
                    },
                )
                print(f"{i + 1}/4 native input", flush=True)
                continue
            records = []
            for t in plan["layers"]:
                prefix = ("layer_output_" if t["vendor_tensor"] in outputs else "layer_") + t[
                    "vendor_tensor"
                ].replace("/", "_")
                ensure(
                    (folder / (prefix + "_fx.bin")).is_file(),
                    "Missing native tensor " + t["vendor_tensor"],
                )
                desc = scales[t["vendor_node"]]
                (bits,) = desc["output_datapath_bitwidth"]
                typ = {8: "i1", 15: "<i2", 16: "<i2"}[bits]
                native = folder / (prefix + "_fx.bin")
                words = np.fromfile(str(native), dtype=typ)
                _, c, h, w = t["shape"]
                dims = tuple(
                    int(v)
                    for v in (folder / (prefix + "_output_size.csv"))
                    .read_text()
                    .replace(",", " ")
                    .split()
                )
                ensure(
                    dims == (c, w, h, 1) and words.size == c * h * w,
                    "Different native feature dimensions",
                )
                scale = np.asarray(desc["output_scale"], dtype=np.float32).reshape(c, 1)
                power = np.exp2(
                    np.asarray(desc["output_datapath_radix"], dtype=np.float32)
                ).reshape(c, 1)
                nums = words.reshape(c, -1).astype(np.float32) / power / scale
                native_float = np.fromfile(
                    str(folder / (prefix + "_fl.txt")), dtype=np.float32, sep=" "
                )
                ensure(native_float.size == words.size, "Incomplete native float file")
                delta = float(np.max(np.abs(nums.ravel() - native_float)))
                ensure(
                    delta <= 1e-7,
                    "Signed feature decoding differs from native float for "
                    + t["vendor_node"]
                    + " "
                    + str(delta),
                )
                file = case / f"tap-{t['index']:02d}.bin"
                shutil.copyfile(str(native), str(file))
                records.append(
                    {
                        "index": t["index"],
                        "file": file.name,
                        "dtype": np.dtype(typ).str,
                        "sha256": digest(file),
                        "native_float_max_abs": delta,
                        "native_float_sha256": digest(folder / (prefix + "_fl.txt")),
                        "native_prefix": prefix,
                    }
                )
            write(
                case / "receipt.json",
                {
                    "id": member["id"],
                    "input_sha256": member["input_sha256"],
                    "bie_sha256": BIE,
                    "mapping_sha256": mapping_digest,
                    "features": records,
                },
            )
            print(str(i + 1) + "/4 " + member["id"], flush=True)


def metadata():
    from sys_flow.inference import inference_dynasty_fx

    model = Path("/model/stardist_fixed_repeat.bie")
    if digest(model) != BIE:
        raise ValueError("Wrong clean BIE")
    out = Path("/evidence")
    lib = Path("/workspace/libs/dynasty/E2ESimulator/libdynasty.so")
    fn = ctypes.CDLL(str(lib)).dump_radix_json
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    fn.restype = None
    fn(720, os.fsencode(model), os.fsencode(out))
    artifacts = {p.name: digest(p) for p in out.glob("*.json")}
    if not {"SnrShapeInfo.json", "radix.json"} <= set(artifacts):
        raise ValueError("Vendor omitted internal shape or quantization metadata")
    write(
        out / "metadata.json",
        {
            "bie_sha256": BIE,
            "image": IMAGE,
            "library_sha256": digest(lib),
            "sdk_sha256": digest(inspect.getfile(inference_dynasty_fx)),
            "simulator_parameters": list(inspect.signature(inference_dynasty_fx).parameters),
            "artifacts": artifacts,
        },
    )


def start(model, output, extra=None, inputs_only=False):
    if digest(model / "stardist_fixed_repeat.bie") != BIE:
        raise ValueError("Wrong clean BIE")
    plan = None
    if extra is not None:
        plan = mapping(
            extra.graph, model, extra.inputs, extra.diagnosis, extra.training, extra.metadata
        )
    output.mkdir(parents=True, exist_ok=False)
    mounts = []
    args = ["--vendor-metadata"]
    budget = 120
    if plan is not None:
        write(output / "mapping.json", plan)
        args = ["--vendor-features", digest(output / "mapping.json")]
        if inputs_only:
            args.append("--inputs-only")
        for p, mount in (
            (extra.inputs, "inputs"),
            (extra.training, "training"),
            (extra.metadata, "metadata"),
        ):
            mounts += ["-v", f"{p.resolve()}:/{mount}:ro"]
        budget = 180 if inputs_only else 900
    command = [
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
        "-v",
        f"{model.resolve()}:/model:ro",
        "-v",
        f"{Path(__file__).resolve()}:/probe.py:ro",
        "-v",
        f"{output.resolve()}:/evidence",
        *mounts,
        "--entrypoint",
        "/usr/bin/timeout",
        IMAGE,
        "-k",
        "10",
        str(budget),
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        "/probe.py",
        *args,
    ]
    with (output / "vendor.log").open("xb") as stream:
        code = subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, check=False
        ).returncode
    write(
        output / "launch.json",
        {"command": command, "returncode": code, "log_sha256": digest(output / "vendor.log")},
    )
    return code


if __name__ == "__main__":
    if sys.argv[1:] == ["--vendor-metadata"]:
        metadata()
        sys.exit(0)
    if sys.argv[1:2] == ["--vendor-features"]:
        features(sys.argv[2], sys.argv[3:] == ["--inputs-only"])
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] in (["capture"], ["input-words"]):
        for param in (
            "graph",
            "bie_directory",
            "inputs",
            "diagnosis",
            "training",
            "metadata",
            "output",
        ):
            parser.add_argument(param, type=Path)
        args = parser.parse_args(sys.argv[2:])
        sys.exit(start(args.bie_directory, args.output, args, sys.argv[1] == "input-words"))
    parser.add_argument("bie_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.exit(start(args.bie_directory, args.output))
