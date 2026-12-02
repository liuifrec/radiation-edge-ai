"""Cumulative Windows job CPU and high-water committed memory for one owned process tree."""

import ctypes
import json
import os
import subprocess
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path


def utc():
    return datetime.now(timezone.utc).isoformat()


class Accounting(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in ("user", "kernel", "period_user", "period_kernel")] + [
        (n, wintypes.DWORD) for n in ("page_faults", "total", "active", "terminated")
    ]


class Limits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD),
        ("schedule", wintypes.DWORD),
    ]


class Extended(ctypes.Structure):
    _fields_ = [
        ("basic", Limits),
        ("io", ctypes.c_uint64 * 6),
        ("process_limit", ctypes.c_size_t),
        ("job_limit", ctypes.c_size_t),
        ("peak_process", ctypes.c_size_t),
        ("peak_job", ctypes.c_size_t),
    ]


def _api():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword, ptr, boolean = wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.BOOL
    for name, result, args in (
        ("CreateJobObjectW", handle, [ptr, wintypes.LPCWSTR]),
        ("AssignProcessToJobObject", boolean, [handle, handle]),
        ("SetInformationJobObject", boolean, [handle, ctypes.c_int, ptr, dword]),
        ("QueryInformationJobObject", boolean, [handle, ctypes.c_int, ptr, dword, ptr]),
        ("ResumeThread", dword, [handle]),
        ("CloseHandle", boolean, [handle]),
        ("TerminateJobObject", boolean, [handle, wintypes.UINT]),
    ):
        fn = getattr(k, name)
        fn.restype = result
        fn.argtypes = args
    return k


def _require(ok):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


def measure(argv, cwd, env, directory, timeout_s, sample_s=0.10, growth_guard_bytes=None):
    """Assign the suspended root before first instruction, then drain all descendants on exit."""
    if os.name != "nt":
        raise OSError("Process-tree measurements require a Windows job object")
    import _winapi
    import msvcrt

    if timeout_s <= 0 or sample_s <= 0:
        raise ValueError("Timeout and sample interval must be positive")
    k = _api()
    sync = Path(env["REAI_EFFICIENCY_SYNC"]) if env.get("REAI_EFFICIENCY_SYNC") else None
    if sync is not None:
        sync.mkdir(exist_ok=False)
    marks = {}
    trend = []
    storage_stopped = False
    job = k.CreateJobObjectW(None, None)
    _require(job)
    proc = thread = None
    assigned = drained = False
    try:
        limit = Extended()
        limit.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        _require(k.SetInformationJobObject(job, 9, ctypes.byref(limit), ctypes.sizeof(limit)))
        with open(os.devnull, "rb") as null, (directory / "console.log").open("xb") as log:
            si = subprocess.STARTUPINFO()
            stdin, stdout = (msvcrt.get_osfhandle(f.fileno()) for f in (null, log))
            si.dwFlags = subprocess.STARTF_USESTDHANDLES
            si.hStdInput, si.hStdOutput, si.hStdError = stdin, stdout, stdout
            si.lpAttributeList = {"handle_list": [stdin, stdout]}
            os.set_handle_inheritable(stdin, True)
            os.set_handle_inheritable(stdout, True)
            start_utc = utc()
            start = time.perf_counter_ns()
            try:
                proc, thread, pid, _ = _winapi.CreateProcess(
                    None,
                    subprocess.list2cmdline([str(s) for s in argv]),
                    None,
                    None,
                    True,
                    0x4 | subprocess.CREATE_NO_WINDOW,
                    env,
                    str(cwd),
                    si,
                )
            finally:
                os.set_handle_inheritable(stdout, False)
                os.set_handle_inheritable(stdin, False)
            _require(k.AssignProcessToJobObject(job, proc))
            assigned = True
            _require(k.ResumeThread(thread) != 0xFFFFFFFF)
            acct = Accounting()
            stats = Extended()
            timed_out = False
            while True:
                _require(
                    k.QueryInformationJobObject(
                        job, 1, ctypes.byref(acct), ctypes.sizeof(acct), None
                    )
                )
                now = time.perf_counter_ns()
                if not trend or now - trend[-1]["monotonic_ns"] >= 5_000_000_000:
                    _require(
                        k.QueryInformationJobObject(
                            job, 9, ctypes.byref(stats), ctypes.sizeof(stats), None
                        )
                    )
                    trend.append(
                        {
                            "monotonic_ns": now,
                            "tree_cpu_core_s": (acct.user + acct.kernel) / 1e7,
                            "peak_job_commit_bytes_to_date": int(stats.peak_job),
                            "active_processes": acct.active,
                        }
                    )
                    if growth_guard_bytes is not None and not storage_stopped:
                        size = 0
                        for p in directory.rglob("*"):
                            try:
                                if p.is_file():
                                    size += p.stat().st_size
                            except FileNotFoundError:
                                continue  # A temporary file was committed between the two observations.
                        if size >= growth_guard_bytes and acct.active:
                            _require(k.TerminateJobObject(job, 122))
                            storage_stopped = True
                if sync:
                    for name in ("start", "end"):
                        if name not in marks and (sync / (name + ".ready")).is_file():
                            marks[name] = {
                                "monotonic_ns": now,
                                "user_core_s": acct.user / 1e7,
                                "kernel_core_s": acct.kernel / 1e7,
                                "tree_cpu_core_s": (acct.user + acct.kernel) / 1e7,
                            }
                            with (sync / (name + ".ack")).open("x", encoding="utf8") as f:
                                json.dump(marks[name], f)
                if not acct.active:
                    drained = True
                    break
                remaining = timeout_s - (time.perf_counter_ns() - start) / 1e9
                if remaining <= 0 and not timed_out:
                    _require(k.TerminateJobObject(job, 124))
                    timed_out = True
                # Wait on the process handle for the common case to avoid polling bias at exit.
                if _winapi.WaitForSingleObject(proc, 0) == _winapi.WAIT_TIMEOUT:
                    interval = 0.010 if sync else sample_s
                    _winapi.WaitForSingleObject(
                        proc, max(1, int(1000 * min(interval, max(remaining, 0.001))))
                    )
                else:
                    time.sleep(min(sample_s, 0.01))
            end = time.perf_counter_ns()
            _require(
                k.QueryInformationJobObject(job, 9, ctypes.byref(stats), ctypes.sizeof(stats), None)
            )
            return {
                "start_utc": start_utc,
                "end_utc": utc(),
                "start_monotonic_ns": start,
                "end_monotonic_ns": end,
                "wall_s": (end - start) / 1e9,
                "root_pid": pid,
                "exit_code": _winapi.GetExitCodeProcess(proc),
                "timed_out": timed_out,
                "storage_stopped": storage_stopped,
                "process_count": acct.total,
                "active_at_end": acct.active,
                "user_core_s": acct.user / 1e7,
                "kernel_core_s": acct.kernel / 1e7,
                "tree_cpu_core_s": (acct.user + acct.kernel) / 1e7,
                "peak_job_commit_bytes": int(stats.peak_job),
                "peak_single_process_commit_bytes": int(stats.peak_process),
                "phase_marks": marks,
                "trend": trend,
                "method": "Windows job BasicAccountingInformation and ExtendedLimitInformation; includes exited descendants",
            }
    finally:
        if proc and not assigned:
            _winapi.TerminateProcess(proc, 125)
        if assigned and not drained:
            k.TerminateJobObject(job, 125)
        for handle in (thread, proc, job):
            if handle:
                k.CloseHandle(handle)
