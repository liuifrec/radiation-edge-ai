"""Per-user Numba code reuse for the pinned DNAi postprocessor in a KL720 job."""

import hashlib
import json
import os
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from weakref import WeakKeyDictionary

from .hardware.deployment_catalogue import DNAI, REFERENCES

# Numba retains compiled overloads even when we restore dispatcher._cache.
_LIVE_KEYS = WeakKeyDictionary()
_GEOMETRY = {"field": [1024, 1024], "um_per_pixel": 0.26, "tile": 512, "stride": 256,
             "sigma_scale": 0.125}
_IMPLEMENTATION = ("research_assay_batch.py", "research_dnai_usb.py", "research_dnai_cache.py")

# Only the dispatchers owned by these two original modules may use this adapter.
_KERNELS = {
    "dnafiber/postprocess/skan.py": "2f1822735467318a7bd59b8840aa95e9fd1a43634553b31b579bed1aa313a087",
    "dnafiber/postprocess/skeletonization.py": "b87d8b5425be57b6cd8022ab0bcd2636e60f0f3bf56c9b6b7200b879385c4efd",
}


def _eligible(identity):
    return (
        identity.get("input_adapter") == "fixed_512_v1"
        and identity.get("versions", {}).get("numba") == "0.67.0"
        and all(identity.get("sources_sha256", {}).get(k) == v for k, v in _KERNELS.items())
    )


def _namespace(identity, config):
    # Numba does not infer changes in other modules called by a compiled function.
    flags = (
        "BOUNDSCHECK",
        "OPT",
        "ENABLE_AVX",
        "DISABLE_INTEL_SVML",
        "USING_SVML",
        "DEBUGINFO_DEFAULT",
        "LOOP_VECTORIZE",
        "SLP_VECTORIZE",
        "CPU_NAME",
        "CPU_FEATURES",
    )
    settings = {name: str(getattr(config, name, None)) for name in flags}
    sources = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in _IMPLEMENTATION
    }
    key = json.dumps(
        [2, sys.version, sys.executable, DNAI, REFERENCES[DNAI]["artifacts"]["nef"][1],
         _GEOMETRY, sources, identity, settings], sort_keys=True
    )
    return hashlib.sha256(key.encode("utf8")).hexdigest()[:32]


def _cache_base():
    # Compiled objects are executable. Never select a cache from a batch, image
    # directory, shared data root, or transport receipt.
    if sys.platform != "win32" or os.environ.get("RADEDGE_DNAI_JIT_CACHE", "1") != "1":
        return None
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return None
    profile = Path.home().resolve(strict=True)
    expected = profile / "AppData" / "Local"
    base = expected / "RadiationEdgeAI" / "Numba"
    if Path(local).resolve(strict=True) != expected or base.resolve() != base:
        return None
    return base


def _targets():
    import numba
    from dnafiber.postprocess import skan, skeletonization
    from numba.core.registry import CPUDispatcher

    dispatchers = [
        f
        for module in (skan, skeletonization)
        for f in vars(module).values()
        if isinstance(f, CPUDispatcher) and f.py_func.__module__ == module.__name__
    ]
    return numba.config, dispatchers


def _enable(config, dispatchers, directory):
    # The isolated host processes one batch at a time. Limit the locator override
    # to construction and prohibit fallback writes into the package or runtime.
    before = config.CACHE_DIR, config.CACHE_LOCATOR_CLASSES
    try:
        config.CACHE_DIR = str(directory)
        config.CACHE_LOCATOR_CLASSES = "UserProvidedCacheLocator"
        for dispatcher in dispatchers:
            dispatcher.enable_caching()
            location = Path(dispatcher._cache.cache_path)
            if location.parent != directory or location.resolve(strict=True) != location:
                raise OSError("Unexpected compiler cache location")
    finally:
        config.CACHE_DIR, config.CACHE_LOCATOR_CLASSES = before


def _counts(dispatchers):
    return tuple(
        sum(sum(getattr(d.stats, key).values()) for d in dispatchers)
        for key in ("cache_hits", "cache_misses")
    )


@contextmanager
def _exclusive(directory):
    # Only our own lock is ever removed. On Windows a killed process releases it too.
    directory.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_TEMPORARY", 0)
    path = directory.with_suffix(".lock")
    descriptor = os.open(path, flags, 0o600)
    try:
        yield
    finally:
        os.close(descriptor)
        if not hasattr(os, "O_TEMPORARY"):
            path.unlink()


def _inventory(directory):
    # Never ask Numba to unpickle an unverified index or overload. This detects
    # accidental corruption within a trusted user directory, not hostile writes.
    files = {}
    for folder in directory.iterdir():
        if folder.resolve(strict=True) != folder or not folder.is_dir():
            raise OSError("Unexpected Numba cache directory")
        for entry in folder.iterdir():
            if (entry.resolve(strict=True) != entry or not entry.is_file()
                    or entry.suffix not in (".nbi", ".nbc")):
                raise OSError("Unexpected Numba cache file")
            files[entry.relative_to(directory).as_posix()] = hashlib.sha256(
                entry.read_bytes()
            ).hexdigest()
    if not files:
        return b""
    return json.dumps({"namespace": directory.name, "files": files}, sort_keys=True).encode()


def _verify(directory, manifest):
    inventory = _inventory(directory)
    if manifest.is_symlink() or manifest.resolve() != manifest:
        raise OSError("Unexpected Numba manifest location")
    if manifest.exists():
        if not inventory or manifest.read_bytes() != inventory:
            raise OSError("Changed Numba cache contents")
    elif inventory:
        raise OSError("Incomplete Numba cache")
    return inventory


def _publish(directory, manifest, before):
    after = _inventory(directory)
    if after and after != before:
        # Interrupted publication leaves a mismatch, forcing uncached execution.
        with manifest.open("wb" if before else "xb") as output:
            output.write(after)


def _compile_timer(report):
    events = sys.modules.get("numba.core.event")
    if events is None:
        return nullcontext()
    report["compile_ms"] = 0.0
    return events.install_timer(
        "numba:compile", lambda seconds: report.update(compile_ms=seconds * 1000)
    )


def _signature_count(dispatchers):
    return sum(len(d.signatures) for d in dispatchers)


@contextmanager
def compilation_cache(identity):
    """Reuse only verified code. Never catch or retry an assay exception."""
    report = {"enabled": False, "cache_state": "disabled"}
    if not _eligible(identity):
        if any(d.signatures for d in _LIVE_KEYS):
            raise ValueError("DNAi processing changed with live code. Restart the host.")
        yield report
        return
    started = perf_counter()
    previous = []
    dispatchers = []
    with ExitStack() as stack:
        try:
            base = _cache_base()
            if base is not None or _LIVE_KEYS:
                config, dispatchers = _targets()
                key = _namespace(identity, config)
                signatures = _signature_count(dispatchers)
                report.update(namespace=key, in_memory_signatures_before=signatures)
                if any(d.signatures and _LIVE_KEYS.get(d, key) != key for d in dispatchers):
                    raise ValueError("DNAi processing changed with live code. Restart the host.")
                if (
                    base is not None
                    and dispatchers
                    and not config.CACHE_DIR
                    and not config.CACHE_LOCATOR_CLASSES
                    and not config.DISABLE_JIT
                    and all(not d.signatures or d in _LIVE_KEYS for d in dispatchers)
                ):
                    # Even if disk setup fails, this job may compile in memory.
                    for dispatcher in dispatchers:
                        _LIVE_KEYS[dispatcher] = key
                    directory = base / key
                    manifest = directory.with_suffix(".json")
                    if directory.resolve() != directory:
                        raise OSError("Unexpected compiler cache root")
                    stack.enter_context(_exclusive(directory))
                    before = _verify(directory, manifest)
                    previous = [(d, d._cache) for d in dispatchers]
                    hits, misses = _counts(dispatchers)
                    _enable(config, dispatchers, directory)
                    report.update(enabled=True, cache_state="verified" if before else "cold")
        except (OSError, RuntimeError, AttributeError, ImportError) as error:
            for dispatcher, original in previous:
                dispatcher._cache = original
            report.update(setup_error=type(error).__name__, cache_state="invalid")
        report["setup_ms"] = (perf_counter() - started) * 1000
        try:
            with _compile_timer(report) if dispatchers else nullcontext():
                yield report
            if dispatchers and "in_memory_signatures_before" in report:
                count = _signature_count(dispatchers)
                report.update(in_memory_signatures_after=count, new_signatures=count - signatures)
            if report["enabled"]:
                after_hits, after_misses = _counts(dispatchers)
                report.update(hits=after_hits - hits, misses=after_misses - misses)
                started = perf_counter()
                try:
                    _publish(directory, manifest, before)
                except OSError as error:
                    report["publish_error"] = type(error).__name__
                report["publish_ms"] = (perf_counter() - started) * 1000
        finally:
            for dispatcher, original in previous:
                dispatcher._cache = original
