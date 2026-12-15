"""Locate StarDist v5 decoder discrepancies with four frozen training witnesses.

At each complete cut, substitute every live fixed-point tensor into the FP32
suffix. The residual at the next cut is conditional on those measured inputs.
Neither these hybrids nor the original failed v5 are deployment candidates.
"""

import argparse
import hashlib
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import stardist_aligned_features as source
from stardist_bie import load_tensor, read, sha, write
from stardist_bie import expect as require

# Each entry ends in the newly measured node. Earlier entries keep all live
# skip inputs present until the corresponding concat has consumed them.
CUTS = (
    (42,),
    (44,),
    (47,),
    (49,),
    (49, 52),
    (49, 54),
    (49, 54, 57),
    (49, 54, 59),
    (49, 54, 59, 62),
    (49, 54, 59, 64),
    (49, 54, 59, 66),
    (49, 54, 67),
    (49, 54, 69),
    (49, 54, 71),
    (49, 54, 73),
    (49, 74),
    (49, 76),
    (49, 78),
    (49, 80),
    (81,),
    (83,),
    (85,),
    (87,),
)
TAPS = tuple(cut[-1] for cut in CUTS)
CONCATS = {67: (66, 59), 74: (73, 54), 81: (80, 49)}
WIDE = {44, 64, 71, 78}


def mapping(campaign, root, follow):
    import onnx
    from stardist_coupled_control import CONTROL

    old_path = follow / "stem-v5-features-control.json"
    require(sha(old_path) == CONTROL, "Wrong historical training control")
    old = read(old_path)
    plan = source.mapping(campaign, root)
    graph = root / "stem-v5/optimized.onnx"
    require(
        sha(graph) == old["graph_sha256"] == plan["graph_sha256"]
        and plan["training_sha256"] == old["training_sha256"]
        and plan["bie_sha256"] == old["bie_sha256"]
        and old["training_screen_passed"] is False
        and [m["id"] for m in plan["members"]] == [f["id"] for f in old["fields"]],
        "Changed v5 graph, model, fields or historical disposition",
    )
    history = read(campaign / "stardist_clean12_internal_capture_02/mapping.json")
    mapped = {x["index"]: x for x in history["layers"]}
    metadata = root / "stem-v5-bie/metadata"
    shapes = read(metadata / "SnrShapeInfo.json")["dp_info"]
    scales = read(metadata / "radix.json")
    nodes = onnx.shape_inference.infer_shapes(onnx.load(str(graph))).graph
    sizes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in nodes.value_info}
    layers = []
    for k in TAPS:
        node = nodes.node[k]
        name = node.output[0]
        if k in CONCATS:
            up, skip = CONCATS[k]
            vendor = shapes[name]["node_name"][0]
            require(
                node.op_type == "Concat"
                and list(node.input) == [mapped[i]["source_tensor"] for i in (up, skip)]
                and scales[vendor]["input_node_name"]
                == [
                    mapped[up]["vendor_node"],
                    mapped[skip]["vendor_node"] + "_split_KNOPT_dummy_bn_1",
                ],
                "Unmatched upsample or skip order",
            )
            mapped[k] = {
                "index": k,
                "source_tensor": name,
                "source_node": node.name,
                "operator": "Concat",
                "vendor_tensor": name,
                "vendor_node": vendor,
                "shape": sizes[name],
            }
        layer = mapped[k]
        native = shapes[layer["vendor_tensor"]]
        bits = 15 if k in WIDE else 8
        require(
            name == layer["source_tensor"]
            and node.op_type == layer["operator"]
            and node.name == layer["source_node"]
            and sizes[name] == layer["shape"] == native["onnx_shape"] == native["hw_shape"]
            and native["hw_c_in_onnx"] == [1]
            and native["node_name"] == [layer["vendor_node"]]
            and scales[layer["vendor_node"]]["output_datapath_bitwidth"] == [bits],
            "Different graph binding at layer " + str(k),
        )
        layers.append(layer)
    anchors = [[t["activation"]["native_signed_sha256"] for t in f["taps"]] for f in old["fields"]]
    return {
        **plan,
        "layers": layers,
        "control_sha256": CONTROL,
        "anchors": anchors,
        "worker_sha256": sha(Path(__file__)),
        "cuts": [list(c) for c in CUTS],
    }


def save_tap(folder, case, layer, desc):
    if layer["index"] not in WIDE:
        return source.tap(folder, case, layer, desc)
    prefix = "layer_" + layer["vendor_tensor"].replace("/", "_")
    native, floating = (folder / (prefix + suffix) for suffix in ("_fx.bin", "_fl.txt"))
    sizes = (folder / (prefix + "_output_size.csv")).read_text().replace(",", " ").split()
    _, channels, height, width = layer["shape"]
    require(
        tuple(map(int, sizes)) == (channels, width, height, 1)
        and desc["output_datapath_bitwidth"] == [15]
        and native.stat().st_size == 2 * channels * height * width,
        "Invalid signed 15-bit layout",
    )
    words = np.fromfile(str(native), dtype="<i2").reshape(channels, -1)
    require(words.min() >= -16384 and words.max() <= 16383, "Invalid signed 15-bit value")
    scale = np.asarray(desc["output_scale"], np.float32).reshape(channels, 1)
    power = np.exp2(np.asarray(desc["output_datapath_radix"], np.float32)).reshape(channels, 1)
    values = np.fromfile(str(floating), dtype=np.float32, sep=" ")
    require(values.size == words.size, "Incomplete 15-bit float dump")
    error = float(np.abs((words.astype(np.float32) / power / scale).ravel() - values).max())
    require(error <= 1e-7, "15-bit decoding differs from native float")
    path = case / f"tap-{layer['index']:02d}.bin"
    shutil.copyfile(str(native), str(path))
    return {
        "index": layer["index"],
        "file": path.name,
        "dtype": "<i2",
        "sha256": sha(path),
        "native_float_max_abs": error,
        "native_float_sha256": sha(floating),
        "native_prefix": prefix,
    }


def worker(digest):
    from sys_flow.inference import get_model_io, inference_dynasty_fx

    out, model, radix = Path("/evidence"), Path("/model.bie"), Path("/radix.json")
    require(sys.version_info[:2] == (3, 7) and sha(out / "mapping.json") == digest, "Bad worker")
    plan = read(out / "mapping.json")
    require(
        sha(model) == plan["bie_sha256"] == source.BIE
        and sha(radix) == plan["radix_sha256"]
        and sha(Path(__file__)) == plan["worker_sha256"]
        and sha(Path(source.__file__)) == plan["script_sha256"]
        and sha(Path(inspect.getfile(inference_dynasty_fx))) == plan["sdk_sha256"]
        and sha(Path("/workspace/libs/dynasty/E2ESimulator/libdynasty.so"))
        == plan["library_sha256"]
        and tuple(m["training_index"] for m in plan["members"]) == source.INDICES
        and tuple(x["index"] for x in plan["layers"]) == TAPS,
        "Unexpected native model, mapping, selection or simulator",
    )
    scales = read(radix)
    for i, member in enumerate(plan["members"]):
        case = out / f"case-{i:02d}"
        case.mkdir()
        x = load_tensor(Path("/inputs"), member)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            local = work / "model.bie"
            shutil.copyfile(str(model), str(local))
            names, outputs, shapes, info = get_model_io(local, 720)
            require(names == ["fluorescence"], "Unexpected input")
            os.environ["PARALLEL"] = (
                f"--jobs 1 --results {work}/console/{{#}}/ --joblog {work}/jobs.tsv"
            )
            result, _ = inference_dynasty_fx(
                local,
                720,
                {names[0]: [x]},
                input_nodes=names,
                out_node_shape=shapes,
                d_ioinfo=info,
                p_working=work,
                dump_level=2,
            )
            source.terminal(result, outputs, member, Path("/training"))
            (native,) = work.glob("res_kdp720_*/in_000000.txt/mode_720_piano")
            features = [save_tap(native, case, t, scales[t["vendor_node"]]) for t in plan["layers"]]
            require(
                [features[j]["sha256"] for j in (0, -1)] == plan["anchors"][i], "Anchor changed"
            )
            write(
                case / "receipt.json",
                {
                    "id": member["id"],
                    "input_sha256": member["input_sha256"],
                    "matched_heads": member["heads"],
                    "mapping_sha256": digest,
                    "features": features,
                },
            )
            print("Matched fixed-point heads and captures", i + 1, "of 4", flush=True)


def command(campaign, root, out, plan):
    # Inherit the exact four-field mounts, no-network image and 900 s bound.
    cmd = source.command(campaign, root, out, plan)
    script = Path(source.__file__).resolve()
    i = cmd.index(f"{script}:/worker.py:ro")
    cmd[i : i + 1] = [
        f"{script}:/stardist_aligned_features.py:ro",
        "-v",
        f"{Path(__file__).resolve()}:/worker.py:ro",
    ]
    return cmd


def verify_case(path, plan, i, identity):
    row = plan["members"][i]
    record = read(path)
    taps = record["features"]
    require(
        record["id"] == row["id"]
        and record["input_sha256"] == row["input_sha256"]
        and record["mapping_sha256"] == identity
        and record["matched_heads"] == row["heads"]
        and tuple(t["index"] for t in taps) == TAPS
        and [taps[j]["sha256"] for j in (0, -1)] == plan["anchors"][i],
        "Wrong training capture, tap order or heads",
    )
    for layer, tap in zip(plan["layers"], taps):
        k = layer["index"]
        file = path.parent / f"tap-{k:02d}.bin"
        require(
            tap["file"] == file.name
            and tap["dtype"] == ("<i2" if k in WIDE else "|i1")
            and file.stat().st_size == np.prod(layer["shape"]) * np.dtype(tap["dtype"]).itemsize
            and sha(file) == tap["sha256"]
            and 0 <= tap["native_float_max_abs"] <= 1e-7
            and tap["native_prefix"] == "layer_" + layer["vendor_tensor"].replace("/", "_"),
            "Changed signed capture at layer " + str(k),
        )
    return taps


def check_preparation(args, digest):
    out = args.directory
    require(sha(out / "prepare.json") == digest, "Different preparation")
    receipt = read(out / "prepare.json")
    plan = mapping(args.campaign, args.root, args.follow)
    require(
        receipt["mapping_sha256"] == sha(out / "mapping.json")
        and read(out / "mapping.json") == plan
        and receipt["all_controls_bitwise"] is True
        and len(receipt["cuts"]) == len(CUTS),
        "Unverified complete-boundary plan",
    )
    return plan, command(args.campaign, args.root, out, plan)


def launch(args):
    require(args.authorize_capture, "Explicit authorization required")
    plan, cmd = check_preparation(args, args.prepare_sha256)
    out = args.directory
    require({p.name for p in out.iterdir()} == {"prepare.json", "mapping.json"}, "Already launched")
    start = time.monotonic()
    with (out / "vendor.log").open("xb") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    receipts = source.receipts(out)
    write(
        out / "launch.json",
        {
            "command": cmd,
            "returncode": code,
            "elapsed_seconds": time.monotonic() - start,
            "prepare_sha256": args.prepare_sha256,
            "mapping_sha256": cmd[-1],
            "log_sha256": sha(out / "vendor.log"),
            "physical_execution": False,
            "receipts_sha256": [sha(p) if p.is_file() else None for p in receipts],
        },
    )
    require(code == 0, "Native diagnostic failed")
    for i, path in enumerate(receipts):
        verify_case(path, plan, i, cmd[-1])
    print("Verified launch", sha(out / "launch.json"))


def verified_capture(args):
    out = args.directory
    require(sha(out / "launch.json") == args.launch_sha256, "Different launch")
    launch_record = read(out / "launch.json")
    plan, cmd = check_preparation(args, launch_record["prepare_sha256"])
    receipts = source.receipts(out)
    require(
        launch_record["command"] == cmd
        and launch_record["returncode"] == 0
        and launch_record["physical_execution"] is False
        and launch_record["mapping_sha256"] == cmd[-1]
        and launch_record["log_sha256"] == sha(out / "vendor.log")
        and launch_record["receipts_sha256"] == [sha(p) for p in receipts],
        "Changed command, status or receipt",
    )
    return plan, [verify_case(p, plan, i, cmd[-1]) for i, p in enumerate(receipts)]


def exact_feature(actual, expected):
    require(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype == np.float32
        and np.isfinite(actual).all()
        and actual.tobytes() == expected.tobytes(),
        "Unmodified suffix changed the next intermediate",
    )


def interval(prediction, captured, stats):
    """Previous measured frontier through only the next FP32 interval, in destination steps."""
    bits = stats["bits"]
    scale = np.asarray(stats["scale_per_channel"], np.float64)
    radix = np.asarray(stats["radix_per_channel"], np.float64)
    step = (np.exp2(-radix) / scale)[None, :, None, None]
    require(
        prediction.shape == captured.shape
        and prediction.shape[1] == step.shape[1]
        and np.isfinite(prediction).all()
        and np.isfinite(captured).all()
        and np.isfinite(step).all()
        and (step > 0).all()
        and bits in (8, 15),
        "Invalid matched interval",
    )
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    source_units = prediction / step
    measured = np.rint(captured / step)
    error = np.abs(source_units - measured)
    clipped = (source_units < lo) | (source_units > hi)
    return {
        "elements": error.size,
        "mean_absolute_steps": float(error.mean()),
        "peak_absolute_steps": float(error.max()),
        "outside_one_step_count": int(np.count_nonzero(error > 1)),
        "outside_one_step_in_range": int(np.count_nonzero((error > 1) & ~clipped)),
        "unavoidable_over_one_step": int(
            np.count_nonzero((source_units < lo - 1) | (source_units > hi + 1))
        ),
        "nearest_code_mismatches": int(
            np.count_nonzero(np.clip(np.rint(source_units), lo, hi) != measured)
        ),
    }


def cut_session(model, names, outputs):
    import onnx
    import onnxruntime as ort

    cut = onnx.utils.Extractor(model).extract_model(names, outputs)
    onnx.checker.check_model(cut)
    require(
        [x.name for x in cut.graph.input] == names
        and [x.name for x in cut.graph.output] == outputs
        and all(any(name in node.input for node in cut.graph.node) for name in names),
        "Incomplete or redundant cut boundary",
    )
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 2
    blob = cut.SerializeToString()
    return (
        ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"]),
        hashlib.sha256(blob).hexdigest(),
    )


def cases(args, plan, scoring):
    import stardist_aligned as v5
    from check_stardist_kl720 import runtime
    from score_stardist_aligned_features import exact
    from score_stardist_features import PUBLIC_HEADS, sessions
    from stardist_training_precision import nearest

    parent, inputs, rows, _, _, desc = v5.training(args.campaign, args.root / "shared-step.json")
    original, tapped = sessions(args.root / "stem-v5/optimized.onnx", plan["layers"])
    ancestor, output_names = runtime(parent)
    names = [layer["source_tensor"] for layer in plan["layers"]]
    fields = []
    for member in plan["members"]:
        row = rows[member["training_index"]]
        require(all(member[k] == v for k, v in row.items()), "Different training tensor")
        raw = load_tensor(inputs, row)
        projected, _ = nearest(raw, desc)
        feed = {desc["name"]: projected}
        control = original.run(list(PUBLIC_HEADS), feed)
        expected = ancestor.run(output_names, {desc["name"]: raw})
        exact(control, ancestor.run(output_names, feed))
        exact(expected, original.run(list(PUBLIC_HEADS), {desc["name"]: raw}))
        values = tapped.run([*names, *PUBLIC_HEADS], feed)
        exact(values[-2:], control)
        field = {
            "clean": dict(zip(TAPS, values[:-2])),
            "projected": control,
            "reference": expected,
            "fixed": {},
            "scores": [],
            "next": None,
        }
        if scoring:
            raw_dir = args.root / "stem-v5-training/raw"
            field["bie"] = [
                np.load(raw_dir / member["heads"][name]["file"], allow_pickle=False)
                for name in ("probability", "distance")
            ]
        fields.append(field)
    return fields


def summarize(scores):
    def first(predicate):
        return next((s["index"] for s in scores if predicate(s)), None)

    def failure(s, name):
        return not s["vs_unprojected_ancestor"]["checks"][name]

    def unmatched(s):
        counts = s["vs_unprojected_ancestor"]["nuclei"]
        return counts["tp"] != counts["reference"] or counts["tp"] != counts["predicted"]

    return {
        "first_over_one_step": first(lambda s: s["activation"]["outside_one_step_count"]),
        "first_interval_over_one_step": first(
            lambda s: s["interval"] and s["interval"]["outside_one_step_count"]
        ),
        "first_failed_limit": {
            k: first(lambda s: failure(s, k))
            for k in scores[0]["vs_unprojected_ancestor"]["checks"]
        },
        "first_unmatched_instance": first(unmatched),
    }


def run_cuts(args, plan, captures=None):
    import onnx
    import onnxruntime as ort
    from score_stardist_aligned_features import compare, exact
    from score_stardist_features import PUBLIC_HEADS, compare_feature
    from stardist_bie import POLICY_HASH, policy
    from stardist_training_precision import metrics

    history = read(args.follow / "stem-v5-features-control.json")
    fields = cases(args, plan, captures is not None)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(args.root / "stem-v5/optimized.onnx")))
    names = {x["index"]: x["source_tensor"] for x in plan["layers"]}
    cuts = []
    if captures is not None:
        from radiation_edge_ai.mnfinder_screen import STAR_FILES

        path = args.release / "stardist-fluo/thresholds.json"
        require(
            sha(path) == history["thresholds_sha256"] == STAR_FILES["thresholds.json"],
            "Changed decoder thresholds",
        )
        thresholds = read(path)
        limits = policy()["quantized"]
        scales = read(args.root / "stem-v5-bie/metadata/radix.json")
    for j, cut in enumerate(CUTS):
        k = cut[-1]
        layer = plan["layers"][j]
        inputs = [names[n] for n in cut]
        outputs = list(PUBLIC_HEADS)
        if j + 1 < len(TAPS):
            outputs.append(names[TAPS[j + 1]])
        session, identity = cut_session(model, inputs, outputs)
        cuts.append({"frontier": list(cut), "suffix_sha256": identity})
        for i, field in enumerate(fields):
            clean = field["clean"]
            pristine = session.run(outputs, {names[n]: clean[n] for n in cut})
            exact(pristine[:2], field["projected"])
            if len(outputs) == 3:
                exact_feature(pristine[2], clean[TAPS[j + 1]])
            if captures is None:
                continue
            feature = captures[i][j]
            stats, measured = compare_feature(
                args.directory / f"case-{i:02d}" / feature["file"],
                feature,
                layer,
                scales[layer["vendor_node"]],
                clean[k],
            )
            local = interval(field["next"], measured, stats) if j else None
            field["fixed"][k] = measured.astype(np.float32)
            hybrid = session.run(outputs, {names[n]: field["fixed"][n] for n in cut})
            field["next"] = hybrid[2] if len(outputs) == 3 else None
            effects = compare(
                hybrid[:2], field["reference"], field["projected"], thresholds, limits
            )
            if k in (42, 87):
                anchor = history["fields"][i]["taps"][int(k == 87)]
                require(
                    all(anchor[key] == value for key, value in effects.items()),
                    "Historical anchor effects changed",
                )
            field["scores"].append(
                {
                    "index": k,
                    "activation": stats,
                    "interval": local,
                    **effects,
                    "vs_actual_bie": metrics(hybrid[:2], field["bie"]),
                }
            )
        print("Checked complete frontier", cut, flush=True)
    report = {
        "candidate": plan["candidate"],
        "training_screen_passed": False,
        "physical_execution": False,
        "qualified": False,
        "all_controls_bitwise": True,
        "cuts": cuts,
        "onnxruntime": ort.__version__,
        "policy_sha256": POLICY_HASH,
        "control_sha256": plan["control_sha256"],
        "graph_sha256": plan["graph_sha256"],
        "bie_sha256": plan["bie_sha256"],
        "script_sha256": plan["worker_sha256"],
    }
    if captures is not None:
        report.update(
            phase="training_only_decoder_localization",
            scope="FP32 suffixes after complete native boundaries. Interval errors include all intervening operators.",
            launch_sha256=args.launch_sha256,
            thresholds_sha256=history["thresholds_sha256"],
            fields=[
                {
                    "training_index": member["training_index"],
                    "id": member["id"],
                    "source_group": member["source_group"],
                    "input_sha256": member["input_sha256"],
                    "actual_bie": history["fields"][i]["actual_bie"],
                    "projected_vs_unprojected": history["fields"][i]["projected_vs_unprojected"],
                    "first": summarize(fields[i]["scores"]),
                    "scores": fields[i]["scores"],
                }
                for i, member in enumerate(plan["members"])
            ],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare, capture, score = [actions.add_parser(name) for name in ("prepare", "capture", "score")]
    for sub in (prepare, capture, score):
        for key in ("campaign", "root", "follow", "directory"):
            sub.add_argument(key, type=Path)
    capture.add_argument("--prepare-sha256", required=True)
    capture.add_argument("--authorize-capture", action="store_true")
    score.add_argument("--launch-sha256", required=True)
    score.add_argument("--release", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.directory
    if args.action == "prepare":
        require(not out.exists(), "Use a new capture directory")
        plan = mapping(args.campaign, args.root, args.follow)
        report = run_cuts(args, plan)
        out.mkdir(parents=True, exist_ok=False)
        write(out / "mapping.json", plan)
        report["mapping_sha256"] = sha(out / "mapping.json")
        write(out / "prepare.json", report)
        print("Verified preparation", sha(out / "prepare.json"))
    elif args.action == "capture":
        launch(args)
    else:
        require(not args.output.exists(), "Choose a fresh score path")
        plan, captures = verified_capture(args)
        report = run_cuts(args, plan, captures)
        require(report["cuts"] == read(out / "prepare.json")["cuts"], "Changed suffixes")
        write(args.output, report)
        for field in report["fields"]:
            print(field["training_index"], field["first"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        worker(sys.argv[2])
    else:
        main()
