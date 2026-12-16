"""One scientific host and one exclusive PLUS subprocess per active KL720 route."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from uuid import uuid4

from .research_session_close import save_close
from .research_session_pipe import Link, check_receipt

BATCH = "radiation_edge_ai.research_usb_batch"
HOST = "radiation_edge_ai.research_resident"
# Rotate whole processes, never evict individual request IDs from a live session.
MAX_SUBMISSIONS = 32


def _stdio(line):
    sys.stdout.buffer.write(line)
    sys.stdout.buffer.flush()


def _stage(message):
    print(json.dumps({"event": "kl720_stage", "message": message}), flush=True)


def _identity(model, plan, data_root):
    from .hardware.deployment_catalogue import DNAI, SPOT
    from .research_assay_batch import processing_identity
    from .research_usb_worker import INPUT_SHAPES, FIELD_OFFSETS
    from .audit_utils import sha256_file

    root = Path(__file__).parent
    modules = [
        "research_usb_batch.py",
        "research_assay_batch.py",
        "research_batch.py",
        "research_usb_worker.py",
        "research_usb_session.py",
        "research_manifest.py",
        "hardware/deployment_catalogue.py",
        "research_resident.py",
    ]
    if model == DNAI:
        modules += ["research_dnai_usb.py", "research_dnai_cache.py"]
        processing = plan["processing"]
    elif model == SPOT:
        from importlib.metadata import version
        from .research_usb_batch import spot_threshold

        modules += [
            "hardware/spotiflow.py", "hardware/pretrained_infer.py",
            "hardware/pretrained_models.py", "hardware/pretrained_models.json",
        ]
        processing = {
            "threshold": spot_threshold(data_root),
            "versions": {
                k: version(k)
                for k in ("numpy", "Pillow", "spotiflow", "torch", "scipy", "tifffile", "PyYAML")
            },
        }
    else:
        processing = processing_identity(model)
    return (
        model,
        plan["nef_sha256"],
        processing,
        INPUT_SHAPES[model],
        tuple(FIELD_OFFSETS) if model == DNAI else None,
        tuple(sha256_file(root / name) for name in modules),
    )


class Transport:
    """Keep a verified model until a change or failure. Never resend a request."""

    def __init__(self):
        self.link = self.identity = self.binding = None
        self.next_number = 0

    def close(self):
        if self.link:
            return self.link.close()
        return None

    def exchange(self, args, plan, digest, out):
        from .research_session_proof import upload_verified

        identity = _identity(args.model, plan, args.data_root)
        if self.link is None:
            self.identity = identity
            command = [
                str(args.plus_python),
                "-B",
                "-u",
                "-m",
                "radiation_edge_ai.research_usb_session",
                "--data-root",
                str(args.data_root),
                "--model",
                args.model,
                "--execute",
            ]
            if args.port is not None:
                command.extend(["--port", str(args.port)])
            _stage("Initializing the KL720 runtime and checking device identity.")
            self.command = command
            self.link = Link(command, role="worker", root=args.data_root)
        elif self.identity != identity:
            raise ValueError(
                "The model or processing implementation changed. Start a fresh session."
            )
        else:
            _stage("Checking the loaded KL720 model and preparing new requests.")
        reply = self.link.request(
            dict(
                request_id=args.request_id,
                model=args.model,
                plan=str(out / "inputs/plan.json"),
                plan_sha256=digest,
                out=str(out / "transport"),
                cancel_path=str(args.cancel_file),
                serial_inputs=args.serial_inputs,
            ),
            _stdio,
        )
        if not reply.get("ok"):
            if reply.get("cancelled"):
                raise InterruptedError("KL720 batch stopped. No automatic retry.")
            raise RuntimeError(reply.get("error") or "KL720 worker failed")
        state = check_receipt(reply, out / "transport/receipt.json")
        binding = tuple(
            state[k]
            for k in (
                "session_id",
                "load_request_id",
                "decoder_sha256",
                "model_id",
                "version",
                "nef_sha256",
            )
        )
        if (
            not upload_verified(state)
            or state["inference_start"] != self.next_number
            or self.binding is not None
            and self.binding != binding
        ):
            raise ValueError("Resident model identity or reply numbering changed")
        self.binding = binding
        self.link.session_id = state["session_id"]
        self.link.device_key = int(str(state["device"]["kn_number"]), 0)
        if identity != _identity(args.model, plan, args.data_root):
            raise ValueError("Processing configuration changed during KL720 execution")
        self.next_number += len(plan["rows"])
        return state


def _serve():
    from .research_usb_batch import arguments, run
    from .audit_utils import sha256_file

    transport = Transport()
    selected = token = None
    try:
        while True:
            line = sys.stdin.readline(65537)
            if not line:
                break
            if len(line) > 65536 or not line.endswith("\n"):
                raise ValueError("Invalid workspace request frame")
            message = json.loads(line)
            token = message["request_id"]
            result = dict(event="result", request_id=token, ok=False)
            try:
                args = arguments(message["args"])
                root = args.data_root.resolve(strict=True)
                args.request_id = token
                args.cancel_file = Path(message["cancel_path"]).resolve()
                route = args.model, root, args.port, args.plus_python.resolve(strict=True)
                if (
                    not args.execute
                    or root not in args.cancel_file.parents
                    or selected is not None
                    and route != selected
                ):
                    raise ValueError("Unexpected resident workflow or route change")
                selected = route
                run(args, transport=transport)
                receipt = args.out / "receipt.json"
                result.update(ok=True, receipt=str(receipt), receipt_sha256=sha256_file(receipt))
            except Exception as exc:
                result.update(error=str(exc), cancelled=isinstance(exc, InterruptedError))
            result["shutdown_owner"] = (
                transport.link.shutdown_owner if transport.link is not None
                else dict(session_id=None, device_key=None)
            )
            print(json.dumps(result), flush=True)
            if not result["ok"]:
                break
    finally:
        # Forward success only after the worker acknowledged disconnect, exited
        # with its descendants and gave up the device lock.
        frame = dict(event="closed", role="host", request_id=token, ok=False,
                     session_id=transport.binding[0] if transport.binding else None)
        try:
            closed = transport.close()
            if closed and transport.binding is None:
                frame["session_id"] = closed["session_id"]
            frame.update(ok=True, device_key=closed["device_key"] if closed else None)
        except RuntimeError as exc:
            frame.update(error=str(exc))
        print(json.dumps(frame), flush=True)


class WorkspaceSession:
    """Lazy desktop-owned session. Calls must be made on the workspace job thread."""

    def __init__(self):
        self._link = None
        self._key = None
        self._access = threading.Lock()
        self.shutdown_error = None
        self.close_record_error = None
        self._exports = []
        self.export_path = self.export_digest = None
        self.model = None
        self.session_id = None
        self.submissions = 0

    @property
    def active(self):
        return self._link is not None and self._link.alive

    @property
    def needs_close(self):
        return self._link is not None

    def _retire(self, reason):
        if self.shutdown_error:
            raise RuntimeError(self.shutdown_error)
        link, session_id = self._link, self.session_id
        exports, self._exports = self._exports, []
        self._link = self._key = self.model = self.session_id = None
        self.submissions = 0
        if link is not None:
            self.close_record_error = None
            try:
                link.close()
            except Exception as exc:
                self.shutdown_error = str(exc) or "Unverified KL720 shutdown"
                raise RuntimeError(self.shutdown_error) from exc
            finally:
                if exports:
                    try:
                        save_close(exports, session_id, link, reason, self.shutdown_error)
                    except (OSError, ValueError, TypeError, RuntimeError) as exc:
                        # Recording is independent of the observed cleanup verdict.
                        self.close_record_error = f"Session close record was not saved: {exc}"

    def close(self, reason="release"):
        if not self._access.acquire(blocking=False):
            raise RuntimeError("Stop the current job before releasing the KL720")
        try:
            self._retire(reason)
        finally:
            self._access.release()

    def _start(self, job, repo, env):
        root = Path(job.argv[job.argv.index("--data-root") + 1])
        return Link([job.argv[0], "-B", "-u", "-m", HOST], cwd=repo, env=env,
                    role="host", root=root)

    def execute(self, job, repo, env, write, cancel_file):
        if cancel_file is None:
            cancel_file = Path(job.output).parent / (".cancel_" + uuid4().hex)
        if (
            job.argv[1:5] != ("-B", "-u", "-m", BATCH)
            or not job.hardware_requested
            or "--execute" not in job.argv
            or job.action != "research-workflow"
        ):
            raise ValueError("A resident session requires an explicit physical research batch")
        if not self._access.acquire(blocking=False):
            raise RuntimeError("The KL720 workspace already has an active batch")
        try:
            if self.shutdown_error:
                raise RuntimeError(self.shutdown_error)
            self.export_path = self.export_digest = None
            args = job.argv[5:]

            def option(name):
                return args[args.index(name) + 1] if name in args else None

            key = (
                repo,
                job.argv[0],
                job.assay_id,
                option("--data-root"),
                option("--plus-python"),
                option("--port"),
                # The child inherits this snapshot only once. Do not keep stale
                # interpreter, compiler, thread or processing settings.
                tuple(sorted(
                    (k, v) for k, v in env.items()
                    if k.upper().startswith((
                        "RADEDGE_", "PYTHON", "NUMBA_", "OMP_", "MKL_", "OPENBLAS_",
                        "CUDA_", "TORCH_", "LOCALAPPDATA", "PATH",
                    ))
                )),
            )
            if self._key != key:
                self._retire("configuration_change")
            if self._link is None:
                write(b'{"event":"kl720_stage","message":"Starting the scientific host."}\n')
                self._link = self._start(job, repo, env)
                self._key = key
            token = uuid4().hex
            reply = self._link.request(
                dict(request_id=token, args=args, cancel_path=str(cancel_file)), write
            )
            if not reply.get("ok"):
                self._retire("stop" if reply.get("cancelled") else "failure")
                if reply.get("cancelled"):
                    return 130
                raise RuntimeError(reply.get("error") or "Scientific host failed")
            state = check_receipt(reply, Path(job.output) / "receipt.json")
            if (
                state["model"] != job.assay_id
                or state["status"] != "complete"
                or not state["physical_execution"]
                or state["backend"] != "kl720"
                or self.session_id is not None
                and state["session_id"] != self.session_id
            ):
                raise ValueError("Invalid resident host response")
            # Keep the independently checked host digest across a failed
            # retirement or a Stop queued after this export completed.
            self.export_path = Path(job.output)
            self.export_digest = reply["receipt_sha256"]
            self.model, self.session_id = job.assay_id, state["session_id"]
            self._link.session_id = self.session_id
            self._exports.append((self.export_path.resolve(), token, self.export_digest))
            self.submissions += 1
            # A late Stop during export keeps the verified files, but releases
            # the device just like an earlier cancellation. Never retry.
            if cancel_file.exists():
                self._retire("stop")
            elif self.submissions >= MAX_SUBMISSIONS:
                self._retire("rotation")
            return 0
        except BaseException:
            if self._link is not None:
                self._retire("failure")
            raise
        finally:
            self._access.release()


if __name__ == "__main__":
    _serve()
