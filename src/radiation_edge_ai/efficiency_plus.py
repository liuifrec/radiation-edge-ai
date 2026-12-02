"""One authenticated PLUS connection for a bounded, explicitly requested event schedule."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

from . import _kl720_worker as usb
from . import research_usb_worker as transport
from .audit_utils import sha256_file
from .hardware.deployment_catalogue import SPOT, catalogue
from .efficiency_offline import install as install_guard
from .hardware.spotiflow_transport import check_device


def reply(data):
    print("EFFICIENCY " + json.dumps(data, allow_nan=False), flush=True)


def run(args):
    root = args.data_root.resolve(strict=True)
    spec_path = args.spec.resolve(strict=True)
    if root not in spec_path.parents or sha256_file(spec_path) != args.spec_sha256 or not args.execute:
        raise ValueError("Physical schedule path, SHA256 or execution authorization differs")
    schedule = json.loads(spec_path.read_bytes())
    key = schedule["model"]
    transport.checked(not args.offline_guard or (key == SPOT and schedule["offline_guard"] and schedule["interval_s"] > 0),
                      "Physical offline guard is specific to paced Spot replay")
    transport.checked(bool(schedule.get("offline_guard",False)) == args.offline_guard, "Offline execution policy differs")
    guard = install_guard(args.offline_guard)
    if schedule["schema"] != "efficiency_usb_schedule_v1" or not schedule["requests"]:
        raise ValueError("Invalid physical event schedule")
    out = spec_path.parent / "transport"
    out.mkdir()
    nef_rel, digest = catalogue()[key]["artifacts"]["nef"]
    nef = (root / nef_rel).read_bytes()
    transport.checked(hashlib.sha256(nef).hexdigest() == digest, "Unregistered physical model")
    state = {"schema":"efficiency_usb_session_v1", "model":key, "nef_sha256":digest, "physical_execution":False,
             "model_uploads":0, "submitted":0, "received":0, "status":"started", "rows":[],
             "schedule_sha256":args.spec_sha256, "python_network_guard":guard}
    group = None
    try:
        tick = perf_counter()
        import kp
        state["plus_import_ms"] = (perf_counter()-tick)*1000
        version, elapsed, smoke, kn, firmware = transport.runtime_identity(kp, root, key)
        state.update(runtime=version, dll_sha256=transport.DLL_SHA, plus_identity_ms=elapsed)
        tick = perf_counter()
        selected = usb.select_kl720(usb.scan_descriptors(kp), args.port)
        state["device"] = selected.get_member_variable_dict()
        check_device(state["device"], expected_kn=kn)
        port = int(selected.usb_port_id)
        group = kp.core.connect_devices(usb_port_ids=[port])
        kp.core.set_timeout(device_group=group, milliseconds=10000)
        state["system"] = kp.core.get_system_info(group, port).get_member_variable_dict()
        check_device(state["device"], state["system"], firmware, expected_kn=kn)
        state["device_connect_and_identity_ms"] = (perf_counter()-tick)*1000
        network, node = transport.load_resident(kp, group, nef, key, state, smoke)
        reply({"kind":"ready", "identity":dict(state, rows=[])})
        for line in sys.stdin:
            msg = json.loads(line)
            if msg == {"stop":True}:
                break
            i = state["received"]
            transport.checked(i < len(schedule["requests"]) and msg["index"] == i, "Unexpected request ordinal")
            expected = schedule["requests"][i]
            x = transport.tensor(out / f"input-{i:05d}.npy", msg["tensor_sha256"], key)
            transport.checked(hashlib.sha256(x.tobytes()).hexdigest() == expected["tensor_bytes_sha256"],
                              "Physical neural input differs from frozen event")
            item = {"item_id":expected["event_id"], "tensor_sha256":msg["tensor_sha256"]}
            transport.exchange(kp, group, key, network, node, x, i, item, out, state,
                               expected_packed_sha256=expected["packed_sha256"])
            row = state["rows"].pop()
            transport.checked(row["packed_sha256"] == expected["packed_sha256"], "Packed input differs")
            state["received"] += 1
            reply({"kind":"output", "index":i, "row":row})
        state["status"] = "complete" if state["received"] == len(schedule["requests"]) else "stopped"
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        reply({"kind":"error", "error":repr(exc)})
        raise
    finally:
        try:
            if group is not None:
                kp.core.disconnect_devices(group)
        finally:
            (out/"receipt.json").write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--offline-guard", action="store_true")
    run(parser.parse_args())
