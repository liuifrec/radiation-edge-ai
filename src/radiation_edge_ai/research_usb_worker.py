"""Resident PLUS worker for an explicitly authorized, sealed research batch."""
import argparse
import hashlib
import json
import math
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from . import _kl720_worker as usb
from .audit_utils import sha256_file
from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT, catalogue
from .hardware.spotiflow_plus import DLL_SHA
from .hardware.spotiflow_transport import check_device
from .nasa_bps import neural16_transport as neural16

MODEL_IDS = {NASA: 32770, RESNET16: 32783, SPOT: 32821, DNAI: 32769}
INPUT_SHAPES = {NASA: neural16.SHAPE, RESNET16: neural16.SHAPE, SPOT: (1, 1, 128, 128), DNAI: (1, 3, 512, 512)}
FIELD_OFFSETS = [(y, x) for y in (0, 256, 512) for x in (0, 256, 512)]
SINGLE = (1, 1, 1, 1)
# Registered v3 replay, raw_receive_buffers/00_00_1__tile_4.bin.
DNAI_OUTPUT_QUANTIZATION = (0, 1.0214648246765137)


def checked(value, message):
    if not value:
        raise ValueError(message)


def tensor(path, expected, model):
    blob = path.read_bytes()
    checked(hashlib.sha256(blob).hexdigest() == expected, "Prepared input SHA256 changed")
    from io import BytesIO
    x = np.load(BytesIO(blob), allow_pickle=False)
    checked(x.shape == INPUT_SHAPES[model] and x.dtype == np.float32 and np.isfinite(x).all(), "Invalid neural input")
    if model in (NASA, RESNET16):
        checked(x.min() >= 0 and x.max() <= 1 and not np.any(x[0, 2]), "Expected FITC/DAPI and zero channel")
    return x


@contextmanager
def device_lock(root, kn):
    """Exclude another workspace USB owner for this device until disconnect."""
    name = f"RadiationEdgeAI-KL720-{kn:x}"
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateMutexW
        create.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
        create.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        # Keep the named object alive with a non-inherited process handle.
        ctypes.set_last_error(0)
        handle = create(None, False, "Global\\" + name)
        error = ctypes.get_last_error()
        if not handle:
            raise ctypes.WinError(error)
        try:
            checked(error != 183, "KL720 already owned by another workspace worker")
            yield
        finally:
            kernel.CloseHandle(handle)
    else:
        import fcntl
        with (root / (name + ".lock")).open("a+b") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("KL720 already owned by another workspace worker") from exc
            yield


def checked_plan(root, path, expected, request):
    path = path.resolve(strict=True)
    checked(root in path.parents, "Batch plan path differs")
    blob = path.read_bytes()
    checked(hashlib.sha256(blob).hexdigest() == expected, "Batch plan SHA256 differs")
    plan = json.loads(blob)
    checked(plan["model"] == request and request in MODEL_IDS and plan["schema"] == "research_usb_inputs_v1", "Wrong research batch")
    nef_rel, digest = catalogue()[request]["artifacts"]["nef"]
    nef = (root / nef_rel).read_bytes()
    checked(hashlib.sha256(nef).hexdigest() == plan["nef_sha256"] == digest, "Unregistered NEF")
    rows = plan["rows"]
    checked(bool(rows) and len({r["item_id"] for r in rows}) == len(rows), "Empty or duplicate USB inputs")
    if request == DNAI:
        fields = plan["fields"]
        checked(len(fields) * len(FIELD_OFFSETS) == len(rows), "Incomplete DNAi field window membership")
        for i, row in enumerate(rows):
            f, w = divmod(i, len(FIELD_OFFSETS))
            checked((row["field_index"], row["window_index"], row["field_id"], row["y"], row["x"]) ==
                    (f, w, fields[f]["input"]["item_id"], *FIELD_OFFSETS[w]), "Different DNAi window origins or order")
    for index, item in enumerate(rows):
        checked(item["tensor"] == f"input-{index:05d}.npy", "Unexpected tensor path or sequence")
        staged = path.parent / item["tensor"]
        checked(staged.resolve(strict=True) == staged, "Tensor escapes staging folder")
        x = tensor(staged, item["tensor_sha256"], request)
        if "tensor_bytes_sha256" in item:
            checked(hashlib.sha256(x.tobytes()).hexdigest() == item["tensor_bytes_sha256"],
                    "Prepared tensor values differ")
    return plan, nef


def descriptor_record(value, *, indexed=False):
    """Use JSON keys for PLUS quantization ordinals; preserve every other type and field."""
    if type(value) is dict:
        record = {}
        for key, child in value.items():
            if indexed and type(key) is int and key >= 0:
                key = str(key)
            checked(type(key) is str and key not in record, "Ambiguous or unsupported descriptor key")
            record[key] = descriptor_record(child, indexed=key == "quantized_fixed_point_descriptor_list")
        return record
    if type(value) is list:
        return [descriptor_record(child) for child in value]
    checked(value is None or type(value) in (str, bool, int) or
            (type(value) is float and math.isfinite(value)), "Unsupported descriptor value")
    return value


def loaded_contract(kp, model, selected, spot_smoke, descriptors=None):
    checked(int(model.id) == MODEL_IDS[selected], "Loaded model ID changed")
    node, = model.input_nodes
    checked(usb.descriptor_shape(node) == INPUT_SHAPES[selected], "Loaded input geometry differs")
    layouts = kp.ModelTensorDataLayout
    expected_layout = (layouts.KP_MODEL_TENSOR_DATA_LAYOUT_4W4C8B if selected in (NASA, DNAI) else
                       layouts.KP_MODEL_TENSOR_DATA_LAYOUT_1W16C8BHL)
    checked(node.data_layout == expected_layout, "Unexpected input layout")
    radix = {NASA: 7, RESNET16: 15, SPOT: 14, DNAI: 5}[selected]
    entries = node.quantization_parameters.v1.quantized_fixed_point_descriptor_list
    checked(len(entries) in ((1, 3) if selected == RESNET16 else (1,))
            and all(x.radix == radix and x.scale.value == 1 for x in entries), "Unexpected input scaling")
    if selected == SPOT:
        expected = {"input": spot_smoke["input_descriptor"], "outputs": spot_smoke["output_descriptors"]}
        # JSON spelling distinguishes booleans, integers and floats that compare equal in Python.
        checked(int(model.version) == 1 and
                json.dumps(descriptors, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False),
                "Spotiflow descriptors differ from the authenticated received model")
    elif selected == DNAI:
        out, = model.output_nodes
        checked(int(model.version) == 0x8B28 and usb.descriptor_shape(out) == INPUT_SHAPES[DNAI]
                and usb.kl720_quantization(out) == DNAI_OUTPUT_QUANTIZATION,
                "DNAi v3 version, three-class logit geometry or scaling changed")
    else:
        out, = model.output_nodes
        checked(usb.descriptor_shape(out) == SINGLE, "Expected a single burden scalar")
        if selected == RESNET16:
            checked(int(model.version) == 1 and out.data_layout == layouts.KP_MODEL_TENSOR_DATA_LAYOUT_8W1C16B
                    and usb.kl720_quantization(out) == (13, neural16.SCALE), "ResNet transport differs")
        else:
            checked(int(model.version) == int("8b29", 16), "R1 version differs from the deployment freeze")
    return node


def decode(kp, response, model_key, outputs):
    values = []
    for j, output in enumerate(outputs):
        ordering = (kp.ChannelOrdering.KP_CHANNEL_ORDERING_DEFAULT if model_key == DNAI
                    else kp.ChannelOrdering.KP_CHANNEL_ORDERING_CHW)
        args = j, response, ordering
        value = kp.inference.generic_inference_retrieve_float_node(*args).ndarray
        if model_key == DNAI and value.shape == INPUT_SHAPES[DNAI][1:]:
            value = value[np.newaxis, ...]
        checked(value.dtype == np.float32 and value.shape == usb.descriptor_shape(output)
                and np.isfinite(value).all(), "Unexpected PLUS output")
        if model_key in (RESNET16, SPOT, DNAI):
            fixed = kp.inference.generic_inference_retrieve_fixed_node(*args).ndarray
            radix, scale = usb.kl720_quantization(output)
            checked(fixed.dtype == (np.int8 if model_key == DNAI else np.int16) and fixed.shape == value.shape and
                    np.array_equal(value.view(np.uint32), (fixed.astype(np.float32) /
                       np.float32(2**radix*scale)).view(np.uint32)), "PLUS fixed/float retrieval differs")
        values.append(value)
    return np.concatenate(values, axis=1) if model_key == SPOT else values[0]


def load_resident(kp, group, nef, model_key, state, spot_smoke=None):
    tic = perf_counter()
    state["model_upload_attempts"] = 1
    loaded = kp.core.load_model(group, nef)
    state.update(model_uploads=1, load_ms=(perf_counter()-tic)*1000)
    (model,) = loaded.models
    state.update(model_id=int(model.id), version=int(model.version))
    inputs = [n.get_member_variable_dict() for n in model.input_nodes]
    raw = {"outputs": [n.get_member_variable_dict() for n in model.output_nodes]}
    if len(inputs) == 1:
        raw["input"] = inputs[0]
    else:
        raw["inputs"] = inputs
    try:
        state["descriptors"] = descriptor_record(raw)
    except ValueError:
        # JSON cannot represent a key collision or an unknown SDK value losslessly.
        state["descriptor_diagnostic_repr"] = repr(raw)
        raise
    node = loaded_contract(kp, model, model_key, spot_smoke, state["descriptors"])
    return model, node


def exchange(kp, group, model_key, model, node, x, index, item, out, state, *, started=None,
             expected_packed_sha256=None, check_active=None):
    start = perf_counter() if started is None else started
    pack_start = perf_counter()
    packed = (neural16.input_buffer(x) if model_key == RESNET16 else usb.pack_kl720_input(kp, node, x)[0])
    pack_ms = (perf_counter()-pack_start)*1000
    if expected_packed_sha256 is not None:
        checked(hashlib.sha256(packed).hexdigest() == expected_packed_sha256, "Packed input differs")
    _exchange_packet(kp, group, model_key, model, packed, index, item, out, state, start, check_active)
    state["rows"][-1]["pack_ms"] = pack_ms


def _exchange_packet(kp, group, model_key, model, packed, index, item, out, state, start, check_active=None):
    number = state.get("inference_start", 0) + index
    request = kp.GenericDataInferenceDescriptor(model_id=model.id, inference_number=number,
              input_node_data_list=[kp.GenericInputNodeData(buffer=packed)])
    if check_active is not None:
        check_active()
    state["send_attempts"] = index + 1
    sent = perf_counter()
    kp.inference.generic_data_inference_send(group, request)
    state["physical_execution"] = True
    state["submitted"] = index + 1
    received = kp.inference.generic_data_inference_receive(group)
    done = perf_counter()
    state["replies_received"] = index + 1
    raw = usb.record_raw_receive(received, out/f"{index:05d}.bin", number)
    saved_raw = perf_counter()
    header = raw["header"]
    state["last_received"] = {"item_id":item["item_id"], "index":index, "raw":raw}
    checked(all(int(header[k]) == v for k,v in {"product_id": 0x720, "inference_number": number,
            "crop_number": 0, "num_output_node": len(model.output_nodes)}.items()), "Unexpected response header")
    result = decode(kp, received, model_key, model.output_nodes)
    decoded = perf_counter()
    filename = f"output-{index:05d}.npy"
    np.save(out/filename, result, allow_pickle=False)
    output_sha = sha256_file(out/filename)
    saved_output = perf_counter()
    state["rows"].append({"inference_number": number, "item_id": item["item_id"], "tensor_sha256": item["tensor_sha256"],
                         "packed_sha256": hashlib.sha256(packed).hexdigest(), "raw": raw,
                         "output": filename, "output_sha256": output_sha,
                         "raw_capture_ms": (saved_raw-done)*1000, "decode_ms": (decoded-saved_raw)*1000,
                         "save_output_ms": (saved_output-decoded)*1000,
                         "pack_and_stage_ms": (sent-start)*1000,"send_receive_ms": (done-sent)*1000,
                         "worker_host_ms": (perf_counter()-start)*1000})


def report_stage(message):
    print(json.dumps({"event": "kl720_stage", "message": message}), flush=True)


def _pack_three_channels(x, factor):
    """Registered batch-1 4W4C8B layouts have aligned width and one empty lane."""
    lanes = np.empty((*x.shape[-2:], 4), dtype=np.int8)
    codes = np.rint(x[0] * factor)
    np.clip(codes, -128, 127, out=codes)
    lanes[:, :, :3] = codes.transpose(1, 2, 0)
    lanes[:, :, 3] = 0
    return lanes.tobytes()


def _stage_input(item, folder, model_key, factor):
    # This is the only background task. It never sees the device, SDK or model.
    start = perf_counter()
    x = tensor(folder/item["tensor"], item["tensor_sha256"], model_key)
    ready = perf_counter()
    if model_key == RESNET16:
        packet = neural16.input_buffer(x)
    elif model_key in (NASA, DNAI):
        packet = _pack_three_channels(x, factor)
    else:
        packet = None  # Keep the released Spotiflow layout in the foreground.
    return x, packet, (ready-start)*1000, (perf_counter()-ready)*1000


def resident(kp, group, nef, plan, folder, out, state, spot_smoke=None, *, prefetch=True):
    model_key = plan["model"]
    model, node = load_resident(kp, group, nef, model_key, state, spot_smoke)
    report_stage("KL720 model loaded. Starting USB inference.")
    run_loaded(kp, group, model, node, plan, folder, out, state, prefetch=prefetch)


def _progress(event):
    print(json.dumps(event), flush=True)


def run_loaded(kp, group, model, node, plan, folder, out, state, *,
               prefetch=True, check_active=None, emit=_progress):
    overlap = prefetch and len(plan["rows"]) > 1
    state["input_lookahead"] = int(overlap)
    loop_start = perf_counter()
    pool = nullcontext()
    if overlap:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=1)
    try:
        with pool as executor:
            _run_rows(kp, group, model, node, plan, folder, out, state, executor, check_active, emit)
    finally:
        # This interval includes evidence writes and outstanding preparation.
        # USB round trips include transfers and are not silicon occupancy.
        state["resident_loop_ms"] = (perf_counter()-loop_start)*1000


def _run_rows(kp, group, model, node, plan, folder, out, state, executor, check_active, emit):
    model_key = plan["model"]
    rows = plan["rows"]
    factor = None
    if executor and model_key in (NASA, DNAI):
        radix, scale = usb.kl720_quantization(node)
        factor = float(2**radix * scale)
    pending = None
    for index, item in enumerate(rows):
        if check_active is not None:
            check_active()
        start = perf_counter()
        if executor is None:
            x = tensor(folder/item["tensor"], item["tensor_sha256"], model_key)
            read_ms = (perf_counter()-start)*1000
            exchange(kp, group, model_key, model, node, x, index, item, out, state,
                     started=start, check_active=check_active)
        else:
            x, packed, read_ms, pack_ms = (pending.result() if pending else
                                           _stage_input(item, folder, model_key, factor))
            stage_ms = read_ms + pack_ms
            if packed is None:
                tic = perf_counter()
                packed = usb.pack_kl720_input(kp, node, x)[0]
                pack_ms = (perf_counter()-tic)*1000
            elif index == 0 and model_key in (NASA, DNAI):
                checked(packed == usb.pack_kl720_input(kp, node, x)[0], "Resident input packing differs")
            if index+1 < len(rows):
                pending = executor.submit(_stage_input, rows[index+1], folder, model_key, factor)
            _exchange_packet(kp, group, model_key, model, packed, index, item, out, state, start, check_active)
            # Foreground pack_and_stage_ms includes waiting, not overlapped work.
            state["rows"][-1].update(input_stage_service_ms=stage_ms, pack_ms=pack_ms)
        state["rows"][-1]["tensor_read_ms"] = read_ms
        if model_key == DNAI:
            emit({"event": "kl720_stage", "message": f"KL720 verified {index+1}/{len(rows)} "
                  f"window replies. Field {item['field_id']}."})
            if item["window_index"] == len(FIELD_OFFSETS) - 1:
                emit({"event":"progress", "item_id":item["field_id"],
                      "completed":item["field_index"]+1, "total":len(plan["fields"])})
        else:
            emit({"event":"progress", "item_id":item["item_id"], "completed":index+1, "total":len(rows)})


def runtime_identity(kp, root, model):
    identity_start = perf_counter()
    plus_version = kp.core.get_version()
    checked(plus_version == "3.2.0" and sha256_file(Path(kp.__file__).parent/"lib/libkplus.dll") == DLL_SHA,
            "Unexpected PLUS version or DLL")
    plus_identity_ms = (perf_counter()-identity_start)*1000
    if model == DNAI:
        path, digest = catalogue()[DNAI]["artifacts"]["physical_replay"]
        archived = (root/path).read_bytes()
        checked(hashlib.sha256(archived).hexdigest() == digest, "Registered DNAi v3 replay changed")
        smoke = json.loads(archived)["hardware_summary"]
    else:
        from .hardware.pretrained_models import model_record, verified_artifact
        record = model_record("spotiflow/general", variant="full_int16_transport")
        smoke = json.loads(verified_artifact(record, "physical_smoke", root).read_bytes())
    kn = int(str(smoke["device"]["kn_number"]), 0)
    firmware = smoke["system_info"]["firmware_version"]
    check_device(smoke["device"], smoke["system_info"], firmware, expected_kn=kn)
    return plus_version, plus_identity_ms, smoke, kn, firmware


def run(args):
    import_start = perf_counter()
    import kp
    plus_import_ms = (perf_counter()-import_start)*1000
    root = args.data_root.resolve(strict=True)
    plan, nef = checked_plan(root, args.plan, args.plan_sha256, args.model)
    plus_version, plus_identity_ms, smoke, kn, firmware = runtime_identity(kp, root, args.model)
    out = args.out.resolve()
    checked(root in out.parents and args.plan.resolve().parent != out, "Use a fresh output directory under the external root")
    out.mkdir(parents=True, exist_ok=False)
    state = {"schema":"research_usb_batch_v1","model":args.model, "plan_sha256":args.plan_sha256,
             "nef_sha256":plan["nef_sha256"], "runtime":plus_version, "dll_sha256":DLL_SHA,
             "plus_import_ms":plus_import_ms, "plus_identity_ms":plus_identity_ms,
             "scope":"new research inputs","model_uploads":0,"rows":[],"physical_execution":False,"status":"started"}
    ownership = ExitStack()
    try:
        if not args.execute:
            state.update(status="offline_preflight", inputs_verified=len(plan["rows"]))
            return state
        ownership.enter_context(device_lock(root, kn))
        connect_start = perf_counter()
        selected = usb.select_kl720(usb.scan_descriptors(kp), args.port)
        state["device"] = selected.get_member_variable_dict()
        check_device(state["device"], expected_kn=kn)
        port = int(selected.usb_port_id)
        group = kp.core.connect_devices(usb_port_ids=[port])
        ownership.callback(kp.core.disconnect_devices, group)
        kp.core.set_timeout(device_group=group, milliseconds=10000)
        state["system"] = kp.core.get_system_info(group, port).get_member_variable_dict()
        check_device(state["device"], state["system"], firmware, expected_kn=kn)
        state["device_connect_and_identity_ms"] = (perf_counter()-connect_start)*1000
        report_stage("KL720 identity checked. Uploading one model for this batch.")
        resident(kp, group, nef, plan, args.plan.resolve().parent, out, state, smoke,
                 prefetch=not getattr(args, "serial_inputs", False))
        state.update(status="complete",physical_execution=True)
        return state
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        try:
            ownership.close()
        finally:
            (out/"receipt.json").write_text(json.dumps(state,indent=2,allow_nan=False),encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODEL_IDS,required=True)
    for name in ("plan","out","data-root"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--port",type=int)
    p.add_argument("--serial-inputs", action="store_true", help="Disable host lookahead for a control run")
    p.add_argument("--execute",action="store_true",help="Authorize one physical upload and this specified batch")
    run(p.parse_args())


if __name__ == "__main__":
    main()
