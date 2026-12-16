"""One authorized KL720 model and connection for consecutive sealed workspace jobs.

The parent sends one JSON line and waits for its correlated result. EOF releases the
device. Any error, cancellation or identity change requires a new child process.
"""

import argparse
import hashlib
import importlib
import json
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from . import research_usb_worker as worker
from .audit_utils import sha256_file
from .research_usb_worker import checked

REQUIRED = {"request_id", "model", "plan", "plan_sha256", "out", "cancel_path"}


class Cancelled(Exception):
    pass


def decoder_files():
    paths = [
        Path(p) for p in (__file__, worker.__file__, worker.usb.__file__, worker.neural16.__file__)
    ]
    paths.extend(
        Path(__file__).parent / "hardware" / name
        for name in ("spotiflow_transport.py", "spotiflow_plus.py", "deployment_catalogue.py")
    )
    return {p.name: sha256_file(p) for p in paths}


def verified_rows(plan, state, out):
    count = len(plan["rows"])
    checked(
        state["physical_execution"] is True
        and state["submitted"] == state["replies_received"] == len(state["rows"]) == count,
        "Incomplete USB batch",
    )
    for i, (item, row) in enumerate(zip(plan["rows"], state["rows"])):
        number = state["inference_start"] + i
        raw = row["raw"]
        checked(
            item["item_id"] == row["item_id"]
            and item["tensor_sha256"] == row["tensor_sha256"]
            and type(raw["header"]["inference_number"]) is int
            and number == row["inference_number"] == raw["header"]["inference_number"]
            and sha256_file(out / f"{i:05d}.bin") == raw["allocation"]["sha256"]
            and row["output"] == f"output-{i:05d}.npy"
            and sha256_file(out / row["output"]) == row["output_sha256"],
            "USB reply identity or saved output changed",
        )


class Session:
    def __init__(self, root, model, port=None):
        self.root = root.resolve(strict=True)
        self.model = model
        self.port = port
        self.session_id = uuid.uuid4().hex
        self.ownership = ExitStack()
        self.closed = False
        self.close_error = self.owned_key = None
        self.identity = None
        self.sources = decoder_files()
        self.requests, self.plans = set(), set()
        self.sent = self.verified = self.connections = self.uploads = 0
        self.load_request_id = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.ownership.close()
        except Exception as exc:
            self.close_error = f"PLUS disconnect failed: {exc}"
            raise

    def _path(self, value):
        path = Path(value)
        checked(path.is_absolute(), "Expected absolute workspace path")
        resolved = path.resolve()
        checked(self.root in resolved.parents, "Workspace path escapes the external data root")
        return resolved

    def _bind(self, state, nef, active, stage):
        tic = perf_counter()
        if self.identity is not None:
            checked(self.identity["nef_sha256"] == state["nef_sha256"], "Loaded NEF changed")
            version, elapsed, smoke, kn, firmware = worker.runtime_identity(self.kp, self.root, self.model)
            checked(
                (version, smoke, kn, firmware)
                == (self.identity["runtime"], self.smoke, self.kn, self.firmware),
                "PLUS runtime or registered device identity changed",
            )
            state.update(self.identity, plus_identity_ms=elapsed)
            system = self.kp.core.get_system_info(self.group, self.port).get_member_variable_dict()
            worker.check_device(state["device"], system, self.firmware, expected_kn=self.kn)
            worker.loaded_contract(
                self.kp, self.network, self.model, self.smoke, state["descriptors"]
            )
            state.update(
                system=system,
                resident_reused=True,
                session_recheck_ms=(perf_counter() - tic) * 1000,
            )
            stage("KL720 connection and loaded model verified. Reusing the current session.")
            return

        stage("Initializing the KL720 PLUS runtime.")
        start = perf_counter()
        self.kp = importlib.import_module("kp")
        state["plus_import_ms"] = (perf_counter() - start) * 1000
        version, elapsed, self.smoke, self.kn, self.firmware = worker.runtime_identity(
            self.kp, self.root, self.model
        )
        state.update(runtime=version, plus_identity_ms=elapsed, dll_sha256=worker.DLL_SHA)
        active()
        self.ownership.enter_context(worker.device_lock(self.root, self.kn))
        self.owned_key = self.kn
        start = perf_counter()
        selected = worker.usb.select_kl720(worker.usb.scan_descriptors(self.kp), self.port)
        state["device"] = selected.get_member_variable_dict()
        worker.check_device(state["device"], expected_kn=self.kn)
        self.port = int(selected.usb_port_id)
        active()
        state["connection_attempts"] = 1
        self.group = self.kp.core.connect_devices(usb_port_ids=[self.port])
        state["device_connections"] = 1
        self.ownership.callback(self.kp.core.disconnect_devices, self.group)
        self.kp.core.set_timeout(device_group=self.group, milliseconds=10000)
        state["system"] = self.kp.core.get_system_info(
            self.group, self.port
        ).get_member_variable_dict()
        worker.check_device(state["device"], state["system"], self.firmware, expected_kn=self.kn)
        state["device_connect_and_identity_ms"] = (perf_counter() - start) * 1000
        stage("KL720 identity checked. Uploading the registered model.")
        active()
        self.load_request_id = state["request_id"]
        self.network, self.node = worker.load_resident(
            self.kp, self.group, nef, self.model, state, self.smoke
        )
        self.identity = {
            k: state[k]
            for k in (
                "runtime",
                "dll_sha256",
                "device",
                "model_id",
                "version",
                "descriptors",
                "nef_sha256",
            )
        }

    def _execute(self, req, plan_path, out, cancel_path, state, emit):
        def active():
            if cancel_path.exists():
                raise Cancelled("KL720 job cancelled")

        def stage(message):
            emit({"event": "kl720_stage", "message": message})

        active()
        stage("Verifying the sealed KL720 plan and registered model.")
        start = perf_counter()
        checked(decoder_files() == self.sources, "KL720 decoder source changed")
        plan, nef = worker.checked_plan(self.root, plan_path, req["plan_sha256"], self.model)
        checked(self.sent + len(plan["rows"]) <= 2**32, "Inference sequence exhausted")
        state.update(
            nef_sha256=plan["nef_sha256"], plan_verification_ms=(perf_counter() - start) * 1000
        )
        active()
        self._bind(state, nef, active, stage)
        stage("Starting KL720 inference.")
        worker.run_loaded(
            self.kp,
            self.group,
            self.network,
            self.node,
            plan,
            plan_path.parent,
            out,
            state,
            prefetch=not req.get("serial_inputs", False),
            check_active=active,
            emit=emit,
        )
        start = perf_counter()
        verified_rows(plan, state, out)
        checked(sha256_file(plan_path) == req["plan_sha256"], "Plan changed during execution")
        state["output_verification_ms"] = (perf_counter() - start) * 1000
        active()

    def _stage(self, req):
        checked(not self.closed and isinstance(req, dict), "Inactive session or invalid request")
        checked(
            REQUIRED <= req.keys() <= REQUIRED | {"serial_inputs"}
            and type(req.get("serial_inputs", False)) is bool,
            "Invalid USB request",
        )
        from .research_resident import MAX_SUBMISSIONS

        checked(len(self.requests) < MAX_SUBMISSIONS, "Start a fresh KL720 session")
        key = req["request_id"]
        checked(
            isinstance(key, str)
            and uuid.UUID(key, version=4).hex == key
            and key not in self.requests,
            "Invalid or duplicate request ID",
        )
        checked(req["model"] == self.model, "Changing models requires a new PLUS session")
        plan, out, cancel = (self._path(req[k]) for k in ("plan", "out", "cancel_path"))
        checked(
            plan.is_file()
            and plan not in self.plans
            and plan.parent != out
            and plan.parent not in out.parents,
            "Each request requires a fresh sealed plan",
        )
        self.requests.add(key)
        self.plans.add(plan)
        out.mkdir(parents=True, exist_ok=False)
        return plan, out, cancel

    def request(self, req, emit, *, close_on_failure=True):
        key = req.get("request_id") if isinstance(req, dict) else None
        terminal = {
            "event": "result",
            "request_id": key,
            "ok": False,
            "cancelled": False,
            "receipt": None,
            "receipt_sha256": None,
        }
        try:
            plan, out, cancel = self._stage(req)
            state = {
                "schema": "research_usb_batch_v1",
                "scope": "new research inputs",
                "request_id": key,
                "session_id": self.session_id,
                "model": self.model,
                "plan_sha256": req["plan_sha256"],
                "inference_start": self.sent,
                "decoder_files_sha256": self.sources,
                "decoder_sha256": hashlib.sha256(
                    json.dumps(self.sources, sort_keys=True).encode()
                ).hexdigest(),
                "resident_reused": False,
                "physical_execution": False,
                "rows": [],
                "submitted": 0,
                "send_attempts": 0,
                "replies_received": 0,
                "connection_attempts": 0,
                "device_connections": 0,
                "model_upload_attempts": 0,
                "model_uploads": 0,
                "plus_import_ms": 0,
                "plus_identity_ms": 0,
                "device_connect_and_identity_ms": 0,
                "load_ms": 0,
                "session_recheck_ms": 0,
            }
            try:
                self._execute(
                    req, plan, out, cancel, state, lambda event: emit({**event, "request_id": key})
                )
                state["status"] = "complete"
            except Exception as exc:  # noqa: BLE001 - record any vendor failure and retire the process
                terminal.update(error=repr(exc), cancelled=isinstance(exc, Cancelled))
                state.update(
                    status="cancelled" if terminal["cancelled"] else "failed", error=repr(exc)
                )
            self.sent += state["submitted"]
            self.verified += len(state["rows"])
            self.connections += state["device_connections"]
            self.uploads += state["model_uploads"]
            state.update(
                load_request_id=self.load_request_id,
                session_connections=self.connections,
                session_uploads=self.uploads,
                session_submitted=self.sent,
                verified_replies=len(state["rows"]),
                session_verified_replies=self.verified,
            )
            receipt = out / "receipt.json"
            with receipt.open("x", encoding="utf-8") as stream:
                json.dump(state, stream, indent=2, allow_nan=False)
            terminal.update(
                ok=state["status"] == "complete",
                receipt=str(receipt),
                receipt_sha256=sha256_file(receipt),
            )
        except (ValueError, TypeError, OSError, RuntimeError, OverflowError) as exc:
            terminal.update(error=repr(exc))
        if not terminal["ok"] and close_on_failure:
            try:
                self.close()
            except Exception as exc:  # noqa: BLE001 - retain the receipt on vendor cleanup failure
                terminal["error"] += f". Disconnect failed: {exc!r}"
        return terminal


def serve(session, stream, emit):
    token = None
    try:
        while True:
            line = stream.readline(65537)
            if not line:
                return 0
            checked(len(line) <= 65536 and line.endswith("\n"), "Invalid USB request frame")
            message = json.loads(line)
            token = message["request_id"]
            # Let the parent start its close deadline before vendor teardown,
            # even when a failed or cancelled request ends the session.
            result = session.request(message, emit, close_on_failure=False)
            # Connection may have succeeded even when the first request failed.
            # Report actual lock ownership before attempting vendor teardown.
            result["shutdown_owner"] = dict(session_id=session.session_id, device_key=session.owned_key)
            emit(result)
            if not result["ok"]:
                # The request failure was delivered in the terminal frame.
                return 0
    finally:
        try:
            session.close()
        except Exception:
            # Report the stored disconnect failure separately from the job.
            if not session.close_error:
                raise
        emit(dict(
            event="closed", role="worker", request_id=token, session_id=session.session_id,
            device_key=session.owned_key, ok=session.close_error is None,
            error=session.close_error,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", choices=worker.MODEL_IDS, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    session = Session(args.data_root, args.model, args.port)
    return serve(
        session, sys.stdin, lambda event: print(json.dumps(event, allow_nan=False), flush=True)
    )


if __name__ == "__main__":
    raise SystemExit(main())
