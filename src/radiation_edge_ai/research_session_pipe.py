"""Private, serial JSON-line pipes between the workspace, assay host and PLUS."""

from __future__ import annotations

import json
import queue
import re
import threading
from pathlib import Path

from .research_child import WindowsChild, finish, spawn
from .research_session_proof import read_json

# Allow the outer link to observe even a failed inner cleanup and its diagnostics.
WORKER_CLOSE_SECONDS = 15
HOST_CLOSE_SECONDS = 24


class Link:
    """A single in-flight request. Hardware links require a correlated close frame."""

    def __init__(self, command, *, cwd=None, env=None, role=None, root=None):
        self.role = role
        self.root = root
        self.session_id = self.device_key = self.last_request = None
        self.shutdown_owner = None
        self._closed_frame = None
        self._frame_lock = threading.Lock()
        self._last_result = self._protocol_error = None
        # Record only checks that actually passed. No lock probe is possible
        # for a request that never acquired a device.
        self.shutdown_observations = dict(
            process_tree_exited=False, reader_stopped=False, close_authenticated=False, lock_free=False,
        )
        self._failure = None
        self._lines = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._busy = threading.Lock()
        self._closing = threading.Lock()
        self.process = spawn(command, cwd, env, worker=role == "worker")
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _consume_close(self, event):
        """Check terminal order at read time. Only a correlated close stays off the queue."""
        token = event.get("request_id")
        with self._frame_lock:
            if self.role is None:
                if event["event"] == "closed":
                    self._closed_frame = event
                    return True
                return False
            if event["event"] == "result":
                if type(event.get("ok")) is not bool:
                    error = "KL720 result requires a boolean ok"
                elif self._closed_frame is not None:
                    error = "KL720 terminal result arrived after close"
                elif token is not None and token == self._last_result:
                    error = "Duplicate KL720 terminal result"
                elif token is None or token != self.last_request:
                    error = "KL720 terminal request ID mismatch"
                else:
                    self._last_result = token
                    return False
            elif self._closed_frame is not None:
                error = f"Duplicate {self.role} shutdown acknowledgement"
            else:
                self._closed_frame = event
                if token is not None and token == self._last_result == self.last_request:
                    return True
                # Queue a stale close too, so the outstanding request wakes up.
                error = "KL720 close arrived before its terminal result"
            self._protocol_error = self._protocol_error or error
            return False

    def _read(self):
        # Continue draining diagnostics after EOF on stdin. The final frame can
        # arrive before close() if a request failed or was cancelled.
        with self.process.stdout as stream:
            while True:
                line = stream.readline(1 << 20)
                try:
                    event = read_json(line)
                except (json.JSONDecodeError, UnicodeError):
                    event = None  # PLUS may also print non-JSON diagnostics.
                except (ValueError, RecursionError) as exc:
                    # A syntactically valid but ambiguous object must never
                    # become a second, silently ignored terminal frame.
                    with self._frame_lock:
                        self._protocol_error = self._protocol_error or f"Invalid KL720 JSON frame: {exc}"
                    event = RuntimeError(self._protocol_error)
                if (isinstance(event, dict) and event.get("event") in ("result", "closed")
                        and self._consume_close(event)):
                    continue
                while not self._stop.is_set():
                    try:
                        self._lines.put((line, event), timeout=0.25)
                        break
                    except queue.Full:
                        continue
                if not line:
                    return

    @property
    def alive(self):
        return (not self._stop.is_set() and not self._protocol_error
                and (self.role is None or self._closed_frame is None) and self.process.poll() is None)

    def request(self, message, emit, *, timeout=300):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("KL720 already has a request in progress")
        try:
            packet = (json.dumps(message, allow_nan=False) + "\n").encode("ascii")
            if len(packet) > 65536:
                raise ValueError("KL720 request is too large")
            # Atomically admit a request or observe the previous close. Never
            # hold the lock across pipe I/O.
            with self._frame_lock:
                if self._protocol_error:
                    raise RuntimeError(self._protocol_error)
                if not self.alive:
                    raise RuntimeError("KL720 child exited. Review the failed job before restarting.")
                self.last_request = message["request_id"]
                self.shutdown_owner = None
            self.process.stdin.write(packet)
            self.process.stdin.flush()
            while True:
                try:
                    line, event = self._lines.get(timeout=timeout)
                except queue.Empty:
                    raise TimeoutError("KL720 worker stopped responding") from None
                if isinstance(event, RuntimeError):
                    raise event
                if not line:
                    raise RuntimeError("KL720 worker exited without a correlated reply")
                if isinstance(event, dict) and event.get("event") == "closed":
                    raise RuntimeError("KL720 close arrived before its terminal result")
                if isinstance(event, dict) and event.get("event") == "result":
                    if event.get("request_id") != message["request_id"]:
                        raise ValueError("KL720 terminal request ID mismatch")
                    if self.role is not None:
                        if type(event.get("ok")) is not bool:
                            raise RuntimeError("KL720 result requires a boolean ok")
                        self._bind_owner(event)
                    return event
                if isinstance(event, dict) and "request_id" in event:
                    if event["request_id"] != message["request_id"]:
                        raise ValueError("KL720 progress request ID mismatch")
                emit(line)
        except BaseException:
            try:
                self.close()
            except RuntimeError:
                # Preserve the original request exception. The owner's mandatory
                # retirement observes the sticky cleanup error on the next close.
                pass
            raise
        finally:
            self._busy.release()

    def _bind_owner(self, event):
        """Bind both successful and failed replies before any cleanup or reuse."""
        owner = event.get("shutdown_owner")
        if not isinstance(owner, dict) or set(owner) != {"session_id", "device_key"}:
            raise RuntimeError("Missing KL720 terminal ownership evidence")
        sid, key = owner["session_id"], owner["device_key"]
        # Before host dispatch there is no worker. Before the worker takes
        # the device lock it has a session ID but no owned device.
        if sid is None:
            if self.role != "host" or key is not None:
                raise RuntimeError("Missing KL720 terminal session identity")
        elif not isinstance(sid, str) or not re.fullmatch("[0-9a-f]{32}", sid):
            raise RuntimeError("Invalid KL720 terminal session identity")
        if key is None:
            if event.get("ok") is not False or self.session_id is not None:
                raise RuntimeError("Missing KL720 terminal device identity")
        elif type(key) is not int or key < 0:
            raise RuntimeError("Invalid KL720 terminal device identity")
        if ((self.session_id is not None and sid != self.session_id)
                or (self.device_key is not None and key != self.device_key)):
            raise RuntimeError("KL720 terminal ownership changed during the session")
        if key is not None:
            self.device_key = key
        self.shutdown_owner = owner

    def _verify_close(self):
        frame = self._closed_frame
        if self.process.returncode != 0:
            raise RuntimeError(f"KL720 child exited with code {self.process.returncode}")
        if self.role is None:
            return
        if self._protocol_error:
            raise RuntimeError(self._protocol_error)
        if (
            not frame or frame.get("role") != self.role
            or frame.get("request_id") != self.last_request
        ):
            raise RuntimeError(f"Missing or inconsistent {self.role} shutdown acknowledgement")
        if frame.get("ok") is not True:
            raise RuntimeError(frame.get("error") or f"KL720 {self.role} cleanup failed")
        owner = self.shutdown_owner
        if owner is None:
            raise RuntimeError("Missing KL720 terminal ownership evidence")
        # Only probe a device named by both messages. Missing fields differ
        # from explicit nulls. In particular, True must not match device 1.
        if any(k not in frame or type(frame[k]) is not type(v) or frame[k] != v
               for k, v in owner.items()):
            raise RuntimeError("KL720 shutdown owner differs from the terminal result")
        if self.session_id is not None and frame["session_id"] != self.session_id:
            raise RuntimeError("KL720 shutdown session differs from the verified receipt")
        key = frame["device_key"]
        if key is not None and (key != self.device_key or self.root is None):
            raise RuntimeError("Missing KL720 shutdown device identity")
        self.shutdown_observations["close_authenticated"] = True
        if key is not None:
            from .research_usb_worker import device_lock

            # The child has exited. Another owner may have acquired the device.
            with device_lock(self.root, key):
                pass
            self.shutdown_observations["lock_free"] = True

    def close(self):
        with self._closing:
            if self._failure:
                raise RuntimeError(self._failure)
            if not self._stop.is_set():
                self._stop.set()
                try:
                    try:
                        self.process.stdin.close()
                    except OSError:
                        pass  # A failed child may already have closed its pipe.
                    worker = self.role == "worker"
                    timeout = WORKER_CLOSE_SECONDS if worker else HOST_CLOSE_SECONDS
                    try:
                        finish(self.process, timeout, worker=worker)
                        self.shutdown_observations["process_tree_exited"] = self.process.returncode == 0
                    finally:
                        self._reader.join(timeout=1)
                        stopped = not self._reader.is_alive()
                        self.shutdown_observations["reader_stopped"] = stopped
                    if not stopped:
                        raise RuntimeError("KL720 child output did not close")
                    self._verify_close()
                except Exception as exc:
                    self._failure = f"Unverified KL720 shutdown: {exc}"
                    raise RuntimeError(self._failure) from exc
                finally:
                    if isinstance(self.process, WindowsChild):
                        self.process.dispose()
            return self._closed_frame


def check_receipt(reply, path):
    """Read the receipt from the caller's directory, never a worker-selected path."""
    import hashlib

    if Path(reply.get("receipt") or "").resolve() != path.resolve():
        raise ValueError("Unexpected worker receipt path")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != reply.get("receipt_sha256"):
        raise ValueError("KL720 worker receipt digest mismatch")
    record = read_json(blob)
    if record.get("request_id") != reply["request_id"]:
        raise ValueError("KL720 receipt request ID mismatch")
    # A successful message must agree with the sealed export before the
    # current owner can be reused. The host receipt pins its transport file.
    if "shutdown_owner" in reply:
        owner = reply["shutdown_owner"]
        worker = record
        if "transport_receipt_sha256" in record:
            data = (path.parent / "transport/receipt.json").read_bytes()
            if hashlib.sha256(data).hexdigest() != record["transport_receipt_sha256"]:
                raise ValueError("KL720 transport receipt changed during export")
            worker = read_json(data)
        if (owner["session_id"] != record["session_id"]
                or owner["session_id"] != worker["session_id"]
                or worker["request_id"] != reply["request_id"]
                or owner["device_key"] != int(str(worker["device"]["kn_number"]), 0)):
            raise ValueError("KL720 terminal owner differs from the verified receipt")
    return record
