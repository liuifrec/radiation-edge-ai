"""Private, serial JSON-line pipes between the workspace, assay host and PLUS."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path


class Link:
    """A single in-flight request; a child is retired after any broken exchange."""

    def __init__(self, command, *, cwd=None, env=None):
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=env,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._lines = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._busy = threading.Lock()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        with self.process.stdout as stream:
            while not self._stop.is_set():
                line = stream.readline(1 << 20)
                while not self._stop.is_set():
                    try:
                        self._lines.put(line, timeout=0.25)
                        break
                    except queue.Full:
                        continue
                if not line:
                    return

    @property
    def alive(self):
        return self.process.poll() is None and not self._stop.is_set()

    def request(self, message, emit, *, timeout=300):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("KL720 already has a request in progress")
        try:
            if not self.alive:
                raise RuntimeError("KL720 child exited. Review the failed job before restarting.")
            packet = (json.dumps(message, allow_nan=False) + "\n").encode("ascii")
            if len(packet) > 65536:
                raise ValueError("KL720 request is too large")
            self.process.stdin.write(packet)
            self.process.stdin.flush()
            while True:
                try:
                    line = self._lines.get(timeout=timeout)
                except queue.Empty:
                    raise TimeoutError("KL720 worker stopped responding") from None
                if not line:
                    raise RuntimeError("KL720 worker exited without a correlated reply")
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    event = None  # Native library diagnostics are not protocol messages.
                if isinstance(event, dict) and event.get("event") == "result":
                    if event.get("request_id") != message["request_id"]:
                        raise ValueError("KL720 terminal request ID mismatch")
                    return event
                if isinstance(event, dict) and "request_id" in event:
                    if event["request_id"] != message["request_id"]:
                        raise ValueError("KL720 progress request ID mismatch")
                emit(line)
        except BaseException:
            self.close()
            raise
        finally:
            self._busy.release()

    def close(self):
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self.process.stdin.close()  # EOF triggers teardown, including PLUS disconnect.
        except OSError:
            pass
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
        self._reader.join(timeout=1)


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
