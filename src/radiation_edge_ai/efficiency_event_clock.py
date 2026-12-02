"""System monotonic timestamps and live Windows counters for the resident processes."""
import ctypes
import os
from ctypes import wintypes
from functools import lru_cache
from time import monotonic_ns


@lru_cache(maxsize=1)
def qpc():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    frequency = ctypes.c_longlong()
    if not kernel.QueryPerformanceFrequency(ctypes.byref(frequency)):
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, frequency.value


def clock_ns():
    if os.name != "nt":
        return monotonic_ns()
    kernel, frequency = qpc()
    value = ctypes.c_longlong()
    if not kernel.QueryPerformanceCounter(ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    return value.value * 1_000_000_000 // frequency


class Memory(ctypes.Structure):
    _fields_ = [("cb",wintypes.DWORD), ("faults",wintypes.DWORD)] + [
        (name,ctypes.c_size_t) for name in ("peak_working_set","working_set","quota_peak_paged",
        "quota_paged","quota_peak_nonpaged","quota_nonpaged","pagefile","peak_pagefile")]


def resources(child_pid=None):
    if os.name != "nt":
        return {"monotonic_ns":clock_ns(), "available":False}
    kernel, _ = qpc()
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
    records = []
    for pid in ([os.getpid(),child_pid] if child_pid else [os.getpid()]):
        handle = kernel.OpenProcess(0x0410,False,pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            timestamps = [wintypes.FILETIME() for _ in range(4)]
            info = Memory()
            info.cb = ctypes.sizeof(info)
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(x) for x in timestamps)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(info),info.cb):
                raise ctypes.WinError(ctypes.get_last_error())
            cpu = sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in timestamps[2:])
            records.append({"pid":pid,"kernel_plus_user_100ns":cpu,"working_set_bytes":info.working_set})
        finally:
            kernel.CloseHandle(handle)
    # PROCESSOR_POWER_INFORMATION is provided by Windows Power Manager. Frequencies
    # describe the logical processors at this sample, independently of NPU activity.
    count = os.cpu_count() or 1
    power = (wintypes.ULONG * (count*6))()
    status = ctypes.WinDLL("powrprof").CallNtPowerInformation(11,None,0,ctypes.byref(power),ctypes.sizeof(power))
    mhz = list(power)[2::6] if status == 0 else []
    return {"monotonic_ns":clock_ns(),"processes":records,"kernel_plus_user_100ns":sum(
        r["kernel_plus_user_100ns"] for r in records),"summed_working_set_bytes":sum(
        r["working_set_bytes"] for r in records),"windows_current_mhz_min_max":[min(mhz),max(mhz)] if mhz else None}
