"""Bound the lifetime of a resident host and its descendants, including venv launchers."""

import ctypes
import os
import signal
import subprocess
import time
from contextlib import ExitStack


class WindowsChild:
    """A pipe child assigned to a private Windows job before its first instruction."""

    def __init__(self, command, cwd, env):
        import _winapi
        import msvcrt

        from .efficiency_accounting import Accounting, Extended, _api, _require

        self.kernel = k = _api()
        self.accounting = Accounting()
        self.returncode = None
        with ExitStack() as owned, ExitStack() as child, ExitStack() as job:
            self.job = k.CreateJobObjectW(None, None)
            _require(self.job)
            job.callback(k.CloseHandle, self.job)
            limit = Extended()
            limit.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _require(k.SetInformationJobObject(self.job, 9, ctypes.byref(limit), ctypes.sizeof(limit)))
            read_in, write_in = os.pipe()
            child.callback(os.close, read_in)
            self.stdin = owned.enter_context(os.fdopen(write_in, "wb"))
            read_out, write_out = os.pipe()
            child.callback(os.close, write_out)
            self.stdout = owned.enter_context(os.fdopen(read_out, "rb"))
            stdin, stdout = (msvcrt.get_osfhandle(fd) for fd in (read_in, write_out))
            si = subprocess.STARTUPINFO()
            si.dwFlags = subprocess.STARTF_USESTDHANDLES
            si.hStdInput, si.hStdOutput, si.hStdError = stdin, stdout, stdout
            si.lpAttributeList = {"handle_list": [stdin, stdout]}
            os.set_handle_inheritable(stdin, True)
            os.set_handle_inheritable(stdout, True)
            self.handle, thread, self.pid, _ = _winapi.CreateProcess(
                None, subprocess.list2cmdline(command), None, None, True,
                0x4 | subprocess.CREATE_NO_WINDOW,  # CREATE_SUSPENDED
                env, str(cwd) if cwd is not None else None, si,
            )
            child.callback(k.CloseHandle, thread)
            owned.callback(k.CloseHandle, self.handle)
            try:
                _require(k.AssignProcessToJobObject(self.job, self.handle))
                _require(k.ResumeThread(thread) != 0xFFFFFFFF)
            except BaseException:
                _winapi.TerminateProcess(self.handle, 1)
                raise
            # Close the job before touching a pipe still held by a stalled child.
            owned.callback(job.pop_all().close)
            self._owned = owned.pop_all()

    def poll(self):
        import _winapi

        if self.returncode is None and _winapi.WaitForSingleObject(self.handle, 0) == 0:
            self.returncode = _winapi.GetExitCodeProcess(self.handle)
        return self.returncode

    def drained(self):
        from .efficiency_accounting import _require

        acct = self.accounting
        _require(self.kernel.QueryInformationJobObject(
            self.job, 1, ctypes.byref(acct), ctypes.sizeof(acct), None
        ))
        return not acct.active and self.poll() is not None

    def terminate_tree(self):
        from .efficiency_accounting import _require

        _require(self.kernel.TerminateJobObject(self.job, 1))

    def dispose(self):
        self._owned.close()


def spawn(command, cwd, env, *, worker):
    if os.name == "nt":
        return WindowsChild(command, cwd, env)
    # The inner PLUS worker stays inside the scientific host's process group.
    return subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        cwd=cwd, env=env, start_new_session=not worker,
    )


def _drained(child, worker):
    if os.name == "nt":
        return child.drained()
    if child.poll() is None:
        return False
    if not worker:
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return True
        return False
    return True


def finish(child, timeout, *, worker):
    """Only terminate this Link's own tree. Forced cleanup is never a clean exit."""
    def wait(seconds):
        until = time.monotonic() + seconds
        while not _drained(child, worker):
            if time.monotonic() >= until:
                return False
            time.sleep(0.02)
        return True

    if not wait(timeout):
        if os.name == "nt":
            child.terminate_tree()
        elif worker:
            child.kill()
        else:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not wait(3):
            raise RuntimeError("KL720 child tree did not exit after forced cleanup")
        raise RuntimeError("KL720 shutdown timed out and required forced cleanup")
