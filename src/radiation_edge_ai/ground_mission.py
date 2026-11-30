"""Execute a scheduled terrestrial microscopy demonstration using local, authenticated CPU graphs."""
import argparse
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware.pretrained_infer import read_plane
from radiation_edge_ai.research_batch import _exclusive, _infer, _json
from radiation_edge_ai.research_batch_runtime import MODEL, SpotiflowCPU
from radiation_edge_ai.research_workflow import R1_ONNX_SHA

R1_GRAPH = "models/nasa_bps_53bp1/r1_v2_deployment/onnx/r1_countnet_v2_final_fp32_1x3x256x256_opset11.onnx"
SPOT_GRAPH_SHA = "02f77830ef524c9fe55a71ba2f4e3fe3cf4aeaf914123f256675dfd37b4bf7b4"
CHANNELS = ("fitc", "dapi", "mask")
SCOPE = "Ground microscopy, accelerated simulated arrivals and constrained transmission; CPU ONNX"


def offline_guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Network unavailable during the offline mission")


def validate(plan):
    if (plan.get("schema") != "radedge.ground-mission/1" or plan.get("backend") != "CPUExecutionProvider"
            or plan.get("models") != {"r1": R1_ONNX_SHA, "spotiflow": SPOT_GRAPH_SHA}
            or not 0 <= plan["thumbnail_count"] <= 2 or plan["downlink_budget_bytes"] <= 0):
        raise ValueError("Unknown mission schema, backend, model identity or communication settings")
    ids = set()
    previous = -1
    for v in plan["acquisitions"]:
        if (not v["id"] or v["id"] in ids or not isinstance(v["delivered"], bool)
                or not math.isfinite(v["simulated_arrival_min"]) or previous >= v["simulated_arrival_min"]
                or not all(math.isfinite(v[k]) and v[k] >= 0 for k in ("dose_gy", "post_exposure_h"))
                or not all(v[k] for k in ("source", "well", "particle")) or v["target_label"] < 1
                or v["assays"] != ["r1", "spotiflow"] or set(v["inputs"]) != set(CHANNELS)):
            raise ValueError("Invalid schedule, sample metadata or assay request")
        for f in v["inputs"].values():
            if (not f["filename"] or Path(f["filename"]).name != f["filename"] or
                    any(c not in "0123456789abcdef" for c in f["sha256"]) or len(f["sha256"]) != 64):
                raise ValueError("Invalid channel descriptor")
        previous = v["simulated_arrival_min"]
        ids.add(v["id"])
    if not ids:
        raise ValueError("Empty schedule")


def _acquire(visit, root, dest):
    planes, paths, qc = {}, {}, {}
    for channel in CHANNELS:
        entry = visit["inputs"][channel]
        origin = root / channel / entry["filename"]
        raw = origin.read_bytes()
        local = dest / (channel + ".tif")
        local.write_bytes(raw)
        plane, digest = read_plane(local)
        if digest != entry["sha256"]:
            raise ValueError(f"{channel} input identity mismatch")
        if plane.ndim != 2 or not all(113 <= d <= 128 for d in plane.shape):
            raise ValueError("Unsupported acquisition geometry")
        if channel == "mask":
            if plane.dtype.kind not in "iu" or plane.min() < 0 or not np.any(plane == visit["target_label"]):
                raise ValueError("Invalid labelled target mask")
        elif plane.dtype.kind not in "uif" or np.min(plane) == np.max(plane):
            raise ValueError(f"Flat or unsupported {channel} plane")
        qc[channel] = dict(shape=list(plane.shape), dtype=str(plane.dtype), minimum=float(plane.min()),
                           maximum=float(plane.max()), bytes=len(raw))
        planes[channel], paths[channel] = plane, local
    if any(p.shape != planes["fitc"].shape for p in planes.values()):
        raise ValueError("Mismatched channel geometry")
    return planes, paths, qc


def _load(name, root, options):
    import onnxruntime as ort

    if name == "spotiflow":
        runtime = SpotiflowCPU(MODEL, "onnx", root)
        if runtime.identity["artifacts"]["onnx"] != SPOT_GRAPH_SHA:
            raise ValueError("Spotiflow identity changed")
        return runtime
    path = root / R1_GRAPH
    if sha256_file(path) != R1_ONNX_SHA:
        raise ValueError("R1 graph identity changed")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _measure(name, runtime, visit, planes, paths, folder):
    if name == "spotiflow":
        item = dict(item_id=visit["id"], image=str(paths["fitc"]), mask=str(paths["mask"]),
                    target_label=visit["target_label"], image_sha256=visit["inputs"]["fitc"]["sha256"],
                    mask_sha256=visit["inputs"]["mask"]["sha256"])
        result = _infer(item, runtime, folder)
        return dict(target_spots=result["target_count"], crop_spots=result["crop_count"],
                    inference_ms=result["backend_ms"], input_to_measurement_ms=result["input_to_count_ms"],
                    tensor_sha256=result["tensor_bytes_sha256"])
    from radiation_edge_ai.research_acquisition import prepare_burden

    start = perf_counter()
    tensor = prepare_burden(planes["fitc"], planes["dapi"])
    ready = perf_counter()
    outputs = runtime.run(None, {runtime.get_inputs()[0].name: tensor})
    stop = perf_counter()
    if len(outputs) != 1 or outputs[0].size != 1 or not np.isfinite(outputs[0]).all():
        raise RuntimeError("R1 returned an invalid scalar")
    np.save(folder / "r1_input.npy", tensor, allow_pickle=False)
    np.save(folder / "r1_output.npy", outputs[0], allow_pickle=False)
    return dict(latent_burden=float(outputs[0].item()), inference_ms=1000*(stop-ready),
                input_to_measurement_ms=1000*(stop-start))


def _event(visit, images, data, dest, opts, proc):
    start = perf_counter()
    result = dict(id=visit["id"], simulated_arrival_min=visit["simulated_arrival_min"],
                  source=visit["source"], well=visit["well"], dose_gy=visit["dose_gy"],
                  particle=visit["particle"], post_exposure_h=visit["post_exposure_h"])
    if not visit["delivered"]:
        result.update(status="missed", reason="Scheduled missing-frame exercise")
    else:
        try:
            planes, paths, qc = _acquire(visit, images, dest)
        except (ValueError, OSError) as exc:
            result.update(status="rejected", reason=str(exc))
        else:
            result.update(qc=qc, models={}, status="measured")
            for name in visit["assays"]:
                clock = perf_counter()
                runtime = _load(name, data, opts)
                loaded = perf_counter()
                measures = _measure(name, runtime, visit, planes, paths, dest)
                del runtime
                gc.collect()
                result["models"][name] = dict(measures, load_and_verify_ms=1000*(loaded-clock),
                                              elapsed_ms=1000*(perf_counter()-clock))
    mem = proc.memory_info()
    result["rss_after_event_bytes"] = mem.rss
    result["process_peak_working_set_bytes"] = getattr(mem, "peak_wset", None)
    result["total_ms"] = 1000*(perf_counter()-start)
    result["files"] = {p.name: sha256_file(p) for p in sorted(dest.iterdir()) if p.is_file()}
    return result


def _table(rows):
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return file.getvalue().encode()


def _summaries(rows, schedule, out):
    from PIL import Image

    measures, quality, groups = [], [], {}
    for i, row in enumerate(rows):
        quality.append({k: row.get(k, "") for k in ("id", "simulated_arrival_min", "status", "reason")})
        if row["status"] != "measured":
            continue
        key = tuple(row[k] for k in ("post_exposure_h", "source", "well", "particle", "dose_gy"))
        signals = [row["models"]["r1"]["latent_burden"], row["models"]["spotiflow"]["target_spots"]]
        groups.setdefault(key, []).append(signals)
        measures.append(dict(id=row["id"], scheduled_min=row["simulated_arrival_min"], post_exposure_h=key[0],
                             source=key[1], well=key[2], particle=key[3], dose_gy=key[4],
                             r1_latent_burden=signals[0], detected_target_spots=signals[1]))
    trajectories = [dict(post_exposure_h=k[0], source=k[1], well=k[2], particle=k[3], dose_gy=k[4],
                         n=len(v), mean_r1_latent_burden=float(np.mean(v, axis=0)[0]),
                         mean_detected_target_spots=float(np.mean(v, axis=0)[1])) for k, v in groups.items()]
    files = {"qc.csv": _table(quality), "scope.json": json.dumps(dict(scope=SCOPE, models=schedule["models"],
              schedule_sha256=sha256_file(out/"schedule.json"))).encode()}
    if measures:
        files.update({"measurements.csv": _table(measures), "trajectory.csv": _table(trajectories)})
    for name, data in files.items():
        (out / name).write_bytes(data)
    # First successfully acquired field at each biological time. Fixed selection, independent of outcomes.
    times = set()
    for i, r in enumerate(rows):
        if r["status"] == "measured" and r["post_exposure_h"] not in times and len(times) < schedule["thumbnail_count"]:
            with Image.open(out / f"event-{i:03d}" / "overlay.png") as im:
                im.thumbnail((128, 128))
                encoded = io.BytesIO()
                im.save(encoded, format="PNG")
                files[f"preview-{i:03d}.png"] = encoded.getvalue()
            times.add(r["post_exposure_h"])
    tmp = out / (".packet-" + uuid4().hex)
    with ZipFile(tmp, "x", ZIP_DEFLATED) as packet:
        for name, content in files.items():
            packet.writestr(name, content)
    if tmp.stat().st_size > schedule["downlink_budget_bytes"]:
        raise ValueError("Simulated downlink budget exceeded; full local evidence retained")
    os.replace(tmp, out / "transmission.zip")
    return sum(sum(c["bytes"] for c in r.get("qc", {}).values()) for r in rows)


def run(manifest, data, images, out, resume=False, stop_after=None):
    import onnxruntime as ort
    import psutil
    from importlib.metadata import version
    from radiation_edge_ai import research_acquisition, research_batch, research_batch_runtime

    clock = perf_counter()
    schedule = json.loads(manifest.read_bytes())
    validate(schedule)
    if stop_after is not None and stop_after < 1:
        raise ValueError("Choose a positive interruption boundary")
    identity = dict(manifest=sha256_file(manifest), module=sha256_file(Path(__file__)),
                    software={m.__name__: sha256_file(Path(m.__file__)) for m in (
                        research_acquisition, research_batch, research_batch_runtime)},
                    versions={k: version(k) for k in ("spotiflow", "onnxruntime", "numpy", "torch", "tifffile")},
                    data=str(data.resolve()), images=str(images.resolve()))
    out.mkdir(parents=True, exist_ok=resume)
    with _exclusive(out):
        if resume:
            state = json.loads((out/"checkpoint.json").read_bytes())
            if state["identity"] != identity or sha256_file(out/"schedule.json") != identity["manifest"]:
                raise ValueError("Mission inputs, versions or processing identity changed")
        else:
            (out/"schedule.json").write_bytes(manifest.read_bytes())
            state = dict(identity=identity, events={}, attempts=[])
            _json(out/"checkpoint.json", state)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        proc = psutil.Process()
        rows = []
        for i, visit in enumerate(schedule["acquisitions"]):
            folder = out / f"event-{i:03d}"
            path = folder / "event.json"
            if str(i) in state["events"]:
                if sha256_file(path) != state["events"][str(i)]:
                    raise ValueError("Stored event receipt changed")
                row = json.loads(path.read_bytes())
                if row["id"] != visit["id"] or any(sha256_file(folder/f) != h for f, h in row["files"].items()):
                    raise ValueError("Stored acquisition or output changed")
            else:
                tmp = out / (".attempt-" + uuid4().hex)
                tmp.mkdir()
                row = _event(visit, images, data, tmp, opts, proc)
                _json(tmp/"event.json", row)
                if folder.exists():  # A previous process stopped between directory rename and checkpoint.
                    folder.rename(out / (".uncommitted-" + uuid4().hex))
                tmp.rename(folder)
                state["events"][str(i)] = sha256_file(path)
                _json(out/"checkpoint.json", state)
                print(f"{i+1}/{len(schedule['acquisitions'])} {visit['id']} {row['status']}", flush=True)
            rows.append(row)
            if stop_after == i+1 and not (out/"receipt.json").exists() and i+1 < len(schedule["acquisitions"]):
                state["attempts"].append(dict(status="interrupted", elapsed_s=perf_counter()-clock, committed=i+1))
                _json(out/"checkpoint.json", state)
                return "interrupted"
        receipt = out/"receipt.json"
        if receipt.exists():
            sealed = json.loads(receipt.read_bytes())
            if (sha256_file(out/"checkpoint.json") != sealed["checkpoint_sha256"] or
                    sha256_file(out/"transmission.zip") != sealed["packet_sha256"] or
                    any(sha256_file(out/f) != h for f, h in sealed["output_sha256"].items())):
                raise ValueError("Completed mission export identity changed")
            return "completed"
        raw = _summaries(rows, schedule, out)
        state["attempts"].append(dict(status="completed", elapsed_s=perf_counter()-clock, committed=len(rows)))
        _json(out/"checkpoint.json", state)
        _json(out/"receipt.json", dict(scope=SCOPE, raw_tiff_bytes=raw, packet_bytes=(out/"transmission.zip").stat().st_size,
              raw_fluorescence_bytes=sum(r["qc"][ch]["bytes"] for r in rows if "qc" in r for ch in ("fitc", "dapi")),
              supplied_target_mask_bytes=sum(r["qc"]["mask"]["bytes"] for r in rows if "qc" in r),
              packet_sha256=sha256_file(out/"transmission.zip"), checkpoint_sha256=sha256_file(out/"checkpoint.json"),
              identity=identity, statuses=[r["status"] for r in rows], attempts=state["attempts"],
              output_sha256={f.name: sha256_file(f) for f in out.glob("*.csv")},
              qc_policy="Finite nonflat core channels; equal 113–128 px geometry and an integer target mask",
              runtime="One active CPU graph. Load time includes hash verification; peak working set where supported.",
              network_policy="Local files and ORT CPU graph; Python outbound socket operations disabled by CLI",
              energy_joules=None, physical_usb=False))
        return "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    sys.addaudithook(offline_guard)
    return 75 if run(args.manifest, args.data_root, args.images, args.out, args.resume, args.stop_after) == "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())

