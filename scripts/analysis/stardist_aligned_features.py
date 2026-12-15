"""Diagnose the failed v5 training screen using four prior witnesses and two native taps."""

import argparse
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import stardist_aligned_training as train
import stardist_bie as bie
import stardist_internal_features as prior
from stardist_internal_features import IMAGE, digest, ensure, read, write

TRAINING = "45252cb8cbb2ad8752de716196a3da140e4d6b06c583ffccbf551e18404cfe9c"
DESCRIPTOR = "9b5a140af525648d5e7553f9225e950498ae8f731a9aed67aa8751faa4dd55be"
BIE = "b75dc86c8b8eeff6f15902511d36dbfd23e8109ac2bab8cb6b6a428c1733862f"
HISTORICAL = "13033311674e85d8e182a57be76b572dfc00f85b3109b7f022deffb94ebec6d4"
INDICES = (1, 4, 7, 10)
TAPS = (42, 87)
INPUTS = "stardist_ptq_inputs_clean12_01"


def witnesses(inputs, training, report, original, rows):
    ensure(tuple(m["training_index"] for m in original) == INDICES, "Different four witnesses")
    ensure(len(report["fields"]) == len(rows) == 12, "Incomplete training panel")
    members = []
    for i, row in enumerate(rows):
        raw = training / "raw"
        field = report["fields"][i]
        heads = field["heads"]
        ensure(
            row["input"] == f"train-{i:02d}.npy"
            and all(field[k] == v for k, v in row.items())
            and read(raw / f"{i:02d}.json")
            == {"input": row, "manifest": report["manifest_sha256"], "heads": heads}
            and set(heads) == {"probability", "distance"},
            "Changed training witness",
        )
        bound = {}
        for name, code in heads.items():
            file = f"{i:02d}-{name}.npy"
            ensure(digest(raw / file) == code, "Changed terminal head")
            bound[name] = {"file": file, "sha256": code}
        if i in INDICES:
            old = original[len(members)]
            ensure(
                all(old[k] == v for k, v in row.items())
                and digest(inputs / row["input"]) == row["input_sha256"],
                "Changed historical training input",
            )
            members.append(dict(row, training_index=i, heads=bound))
    return members


def mapping(campaign, root):
    import stardist_aligned as v5
    import stardist_aligned_ptq as ptq

    inputs, training = campaign / INPUTS, root / "stem-v5-training"
    source, generation = root / "stem-v5", root / "stem-v5-bie"
    descriptor = root / "stem-v5-descriptor.json"
    historical = campaign / "stardist_clean12_internal_capture_02/mapping.json"
    ensure(
        digest(historical) == HISTORICAL and digest(training / "training.json") == TRAINING,
        "Different historical mapping or v5 training score",
    )
    old, report = read(historical), read(training / "training.json")
    plan = v5.protocol()
    record = train.descriptor(
        SimpleNamespace(
            descriptor=descriptor,
            descriptor_sha256=DESCRIPTOR,
            generation=generation,
            source=source,
            authorize_training=True,
        ),
        plan,
    )
    gate = read(descriptor)
    sdk = campaign / "stardist_clean12_internal_metadata_01/metadata.json"
    launch = training / "launch.json"
    manifest = training / "training-inputs.json"
    rows = record["calibration"]
    ensure(
        report["candidate"] == plan["id"]
        and report["descriptor_sha256"] == DESCRIPTOR
        and report["phase"] == "training_only_bie"
        and report["training_screen_passed"] is False
        and report["qualified"] is False
        and report["physical_execution"] is False
        and report["provenance"] == gate["provenance"]
        and report["script_sha256"] == digest(train.__file__)
        and gate["checker_sha256"] == digest(Path(__file__).with_name("check_stardist_aligned.py"))
        and gate["base_checker_sha256"]
        == digest(Path(__file__).with_name("check_stardist_equalize.py"))
        and record["script_sha256"] == digest(ptq.__file__)
        and record["protocol_sha256"] == v5.POLICY
        and record["bie_sha256"] == BIE
        and record["graph_sha256"] == ptq.GRAPH
        and record["placement_sha256"] == digest(root / "stem-v5-place/screen.json")
        and record["shape_sha256"] == prior.META["SnrShapeInfo.json"]
        and record["inputs_sha256"] == old["inputs_sha256"] == digest(inputs / "inputs.json")
        and record["split_audit_sha256"] == digest(inputs / "split-audit.json")
        and report["manifest_sha256"] == digest(manifest)
        and read(manifest)
        == {
            "candidate": plan["id"],
            "descriptor_sha256": DESCRIPTOR,
            "bie_sha256": BIE,
            "calibration": rows,
        }
        and report["launch_sha256"] == digest(launch)
        and read(launch)["returncode"] == 0
        and read(launch)["log_sha256"] == digest(training / "vendor.log")
        and digest(sdk) == old["metadata_sha256"]
        and read(sdk)["image"] == IMAGE,
        "Unbound training evidence",
    )
    layers = [x for x in old["layers"] if x["index"] in TAPS]
    ensure(tuple(x["index"] for x in layers) == TAPS, "Incomplete historical taps")
    return {
        "candidate": plan["id"],
        "graph_sha256": ptq.GRAPH,
        "bie_sha256": BIE,
        "inputs_sha256": record["inputs_sha256"],
        "training_sha256": TRAINING,
        "descriptor_sha256": DESCRIPTOR,
        "historical_mapping_sha256": HISTORICAL,
        "metadata_sha256": gate["worker_sha256"],
        "shape_sha256": record["shape_sha256"],
        "radix_sha256": record["radix_sha256"],
        "sdk_sha256": read(sdk)["sdk_sha256"],
        "library_sha256": read(sdk)["library_sha256"],
        "script_sha256": digest(__file__),
        "layers": layers,
        "members": witnesses(inputs, training, report, old["members"], rows),
    }


def terminal(decoded, outputs, member, training):
    ensure(outputs == ["Identity:0", "Identity_1:0"], "Different terminal order")
    for key, (name, channels) in zip(outputs, train.HEADS):
        info = member["heads"][name]
        path = training / info["file"]
        ensure(digest(path) == info["sha256"], "Different terminal witness")
        saved = np.load(str(path), allow_pickle=False)
        actual = decoded[key][0]
        if actual.ndim == 3:
            actual = actual[None]
        ensure(
            saved.shape == actual.shape == (1, channels, 160, 160)
            and saved.dtype == actual.dtype == np.float32
            and np.isfinite(saved).all()
            and np.array_equal(saved, actual),
            "Native output differs from saved v5 " + name,
        )


def tap(folder, case, layer, desc):
    """Use the prior signed layout and require independent agreement with the vendor float dump."""
    prefix = "layer_" + layer["vendor_tensor"].replace("/", "_")
    native = folder / (prefix + "_fx.bin")
    floating = folder / (prefix + "_fl.txt")
    size = folder / (prefix + "_output_size.csv")
    _, channels, h, w = layer["shape"]
    dims = tuple(map(int, size.read_text().replace(",", " ").split()))
    ensure(
        dims == (channels, w, h, 1)
        and desc["output_datapath_bitwidth"] == [8]
        and native.stat().st_size == channels * h * w,
        "Unexpected signed layout",
    )
    words = np.fromfile(str(native), dtype="i1").reshape(channels, -1)
    scale = np.asarray(desc["output_scale"], np.float32).reshape(channels, 1)
    power = np.exp2(np.asarray(desc["output_datapath_radix"], np.float32)).reshape(channels, 1)
    dequantized = words.astype(np.float32) / power / scale
    values = np.fromfile(str(floating), dtype=np.float32, sep=" ")
    ensure(values.size == words.size, "Incomplete native floats")
    delta = float(np.abs(dequantized.ravel() - values).max())
    ensure(delta <= 1e-7, "Signed decoding differs from native float")
    path = case / f"tap-{layer['index']:02d}.bin"
    shutil.copyfile(str(native), str(path))
    return {
        "index": layer["index"],
        "file": path.name,
        "dtype": words.dtype.str,
        "sha256": digest(path),
        "native_float_max_abs": delta,
        "native_float_sha256": digest(floating),
        "native_prefix": prefix,
    }


def capture(identity):
    from sys_flow.inference import get_model_io, inference_dynasty_fx

    out, model, radix = Path("/evidence"), Path("/model.bie"), Path("/radix.json")
    ensure(
        sys.version_info[:2] == (3, 7) and digest(out / "mapping.json") == identity,
        "Changed mapped run",
    )
    plan = read(out / "mapping.json")
    ensure(
        digest(model) == plan["bie_sha256"] == BIE
        and digest(radix) == plan["radix_sha256"]
        and digest(__file__) == plan["script_sha256"]
        and digest(inspect.getfile(inference_dynasty_fx)) == plan["sdk_sha256"]
        and digest("/workspace/libs/dynasty/E2ESimulator/libdynasty.so") == plan["library_sha256"],
        "Changed native model, descriptor or simulator",
    )
    scales = read(radix)
    for i, member in enumerate(plan["members"]):
        case = out / f"case-{i:02d}"
        case.mkdir()
        x = bie.load_tensor(Path("/inputs"), member)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            local = work / "model.bie"
            shutil.copyfile(str(model), str(local))
            names, outputs, shapes, io = get_model_io(local, 720)
            ensure(names == ["fluorescence"], "Unexpected input")
            os.environ["PARALLEL"] = (
                f"--jobs 1 --results {work}/console/{{#}}/ --joblog {work}/jobs.tsv"
            )
            decoded, _ = inference_dynasty_fx(
                local,
                720,
                {names[0]: [x]},
                input_nodes=names,
                out_node_shape=shapes,
                d_ioinfo=io,
                p_working=work,
                dump_level=2,
            )
            terminal(decoded, outputs, member, Path("/training"))
            (folder,) = work.glob("res_kdp720_*/in_000000.txt/mode_720_piano")
            features = [tap(folder, case, t, scales[t["vendor_node"]]) for t in plan["layers"]]
            write(
                case / "receipt.json",
                {
                    "id": member["id"],
                    "input_sha256": member["input_sha256"],
                    "mapping_sha256": identity,
                    "bie_sha256": BIE,
                    "matched_heads": member["heads"],
                    "features": features,
                },
            )
            print(str(i + 1) + "/4 " + member["id"], flush=True)


def command(campaign, root, output, plan):
    model, raw = root / "stem-v5-bie", root / "stem-v5-training/raw"
    files = [
        (Path(__file__), "worker.py"),
        (Path(train.__file__), "stardist_aligned_training.py"),
        (Path(bie.__file__), "stardist_bie.py"),
        (Path(prior.__file__), "stardist_internal_features.py"),
        (model / train.BIE, "model.bie"),
        (model / "metadata/radix.json", "radix.json"),
    ]
    ensure(
        tuple(m["training_index"] for m in plan["members"]) == INDICES,
        "Only four historical training witnesses permitted",
    )
    for m in plan["members"]:
        i = m["training_index"]
        name = f"train-{i:02d}.npy"
        ensure(m["input"] == name, "Unexpected training mount")
        files.append((campaign / INPUTS / name, "inputs/" + name))
        for head, _ in train.HEADS:
            name = f"{i:02d}-{head}.npy"
            ensure(m["heads"][head]["file"] == name, "Unexpected terminal mount")
            files.append((raw / name, "training/" + name))
    mounts = []
    for p, target in files:
        mounts.extend(["-v", f"{p.resolve(strict=True)}:/{target}:ro"])
    return [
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
        f"{output.resolve()}:/evidence",
        "--entrypoint",
        "/usr/bin/timeout",
        IMAGE,
        "-k",
        "10",
        "900",
        "/workspace/miniconda/bin/python",
        "-B",
        "-u",
        "/worker.py",
        "--capture",
        digest(output / "mapping.json"),
    ]


def receipts(output):
    return [output / f"case-{i:02d}/receipt.json" for i in range(len(INDICES))]


def verify(campaign, root, output):
    plan = mapping(campaign, root)
    identity = digest(output / "mapping.json")
    launch = read(output / "launch.json")
    ensure(
        read(output / "mapping.json") == plan
        and launch["mapping_sha256"] == identity
        and launch["returncode"] == 0
        and launch["physical_execution"] is False
        and launch["command"] == command(campaign, root, output, plan)
        and launch["log_sha256"] == digest(output / "vendor.log")
        and launch["receipts_sha256"] == [digest(p) for p in receipts(output)],
        "Changed capture or launch",
    )
    for m, path in zip(plan["members"], receipts(output)):
        record = read(path)
        ensure(
            record["id"] == m["id"]
            and record["input_sha256"] == m["input_sha256"]
            and record["mapping_sha256"] == identity
            and record["bie_sha256"] == BIE
            and record["matched_heads"] == m["heads"]
            and tuple(f["index"] for f in record["features"]) == TAPS,
            "Unbound feature witness",
        )
        for layer, f in zip(plan["layers"], record["features"]):
            file = path.parent / f"tap-{layer['index']:02d}.bin"
            ensure(
                f["file"] == file.name
                and f["dtype"] == "|i1"
                and file.stat().st_size == np.prod(layer["shape"])
                and digest(file) == f["sha256"]
                and 0 <= f["native_float_max_abs"] <= 1e-7
                and f["native_prefix"] == "layer_" + layer["vendor_tensor"].replace("/", "_"),
                "Unverified feature buffer",
            )
    return plan


def launch(campaign, root, output):
    plan = mapping(campaign, root)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "mapping.json", plan)
    cmd = command(campaign, root, output, plan)
    start = time.monotonic()
    with (output / "vendor.log").open("xb") as stream:
        code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    write(
        output / "launch.json",
        {
            "command": cmd,
            "returncode": code,
            "elapsed_seconds": time.monotonic() - start,
            "log_sha256": digest(output / "vendor.log"),
            "mapping_sha256": cmd[-1],
            "receipts_sha256": [digest(p) if p.is_file() else None for p in receipts(output)],
            "physical_execution": False,
        },
    )
    ensure(code == 0, "Feature capture failed")
    verify(campaign, root, output)
    print("Verified training-only capture", digest(output / "launch.json"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        capture(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("campaign", "root", "output"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--verify", action="store_true")
        args = parser.parse_args()
        (verify if args.verify else launch)(args.campaign, args.root, args.output)
