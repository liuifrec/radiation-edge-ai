"""Private, serial JSON-line pipes between the workspace, assay host and PLUS."""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

from .research_child import WindowsChild, finish, spawn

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
        self._duplicate = False
        self._failure = None
        self._lines = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._busy = threading.Lock()
        self._closing = threading.Lock()
        self.process = spawn(command, cwd, env, worker=role == "worker")
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        # Continue draining diagnostics after EOF on stdin. The final frame can
        # arrive before close() if a request failed or was cancelled.
        with self.process.stdout as stream:
            while True:
                line = stream.readline(1 << 20)
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    event = None
                if isinstance(event, dict) and event.get("event") == "closed":
                    self._duplicate |= self._closed_frame is not None
                    self._closed_frame = event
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
        return not self._stop.is_set() and self.process.poll() is None

    def request(self, message, emit, *, timeout=300):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("KL720 already has a request in progress")
        try:
            if not self.alive:
                raise RuntimeError("KL720 child exited. Review the failed job before restarting.")
            packet = (json.dumps(message, allow_nan=False) + "\n").encode("ascii")
            if len(packet) > 65536:
                raise ValueError("KL720 request is too large")
            self.last_request = message["request_id"]
            self.shutdown_owner = None
            self.process.stdin.write(packet)
            self.process.stdin.flush()
            while True:
                try:
                    line, event = self._lines.get(timeout=timeout)
                except queue.Empty:
                    raise TimeoutError("KL720 worker stopped responding") from None
                if not line:
                    raise RuntimeError("KL720 worker exited without a correlated reply")
                if isinstance(event, dict) and event.get("event") == "result":
                    if event.get("request_id") != message["request_id"]:
                        raise ValueError("KL720 terminal request ID mismatch")
                    self.shutdown_owner = event.get("shutdown_owner")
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

    def _verify_close(self):
        frame = self._closed_frame
        if self.process.returncode != 0:
            raise RuntimeError(f"KL720 child exited with code {self.process.returncode}")
        if self.role is None:
            return
        if (
            not frame or self._duplicate or frame.get("role") != self.role
            or frame.get("request_id") != self.last_request
            or self.session_id is not None and frame.get("session_id") != self.session_id
        ):
            raise RuntimeError(f"Missing or inconsistent {self.role} shutdown acknowledgement")
        if frame.get("ok") is not True:
            raise RuntimeError(frame.get("error") or f"KL720 {self.role} cleanup failed")
        key = frame.get("device_key")
        if self.device_key is not None and key != self.device_key:
            raise RuntimeError("KL720 shutdown device changed")
        # A first cancellation can precede the first successful receipt. Bind
        # that terminal result to cleanup too, including the no-lock case.
        owner = self.shutdown_owner
        if owner is not None and (
            not isinstance(owner, dict)
            or owner != {"session_id": frame.get("session_id"), "device_key": key}
            or type(owner.get("device_key")) is not type(key)
            or (self.role == "worker" or key is not None) and not owner.get("session_id")
        ):
            raise RuntimeError("KL720 shutdown owner differs from the terminal result")
        if key is not None or self.session_id is not None:
            if type(key) is not int or key < 0 or self.root is None:
                raise RuntimeError("Missing KL720 shutdown device identity")
            from .research_usb_worker import device_lock

            # The child has exited. Another owner may have acquired the device.
            with device_lock(self.root, key):
                pass
        if owner is None:
            raise RuntimeError("Missing KL720 terminal ownership evidence")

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
                    finally:
                        self._reader.join(timeout=1)
                    if self._reader.is_alive():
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
    record = json.loads(blob)
    if record.get("request_id") != reply["request_id"]:
        raise ValueError("KL720 receipt request ID mismatch")
    return record
