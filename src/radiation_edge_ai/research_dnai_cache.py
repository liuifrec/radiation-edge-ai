"""Per-user Numba code reuse for the pinned DNAi postprocessor in a KL720 job."""

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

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
    key = json.dumps([1, sys.version, sys.executable, identity, settings], sort_keys=True)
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
def compilation_cache(identity):
    """Restore original dispatchers on exit and leave all assay exceptions visible."""
    report = {"enabled": False}
    if not _eligible(identity):
        yield report
        return
    started = perf_counter()
    previous = []
    try:
        try:
            base = _cache_base()
            if base is not None:
                config, dispatchers = _targets()
                key = _namespace(identity, config)
                directory = base / key
                if (
                    dispatchers
                    and not config.CACHE_DIR
                    and not config.CACHE_LOCATOR_CLASSES
                    and not config.DISABLE_JIT
                    and directory.resolve() == directory
                    and all(not d.signatures for d in dispatchers)
                ):
                    previous = [(d, d._cache) for d in dispatchers]
                    hits, misses = _counts(dispatchers)
                    _enable(config, dispatchers, directory)
                    report.update(enabled=True, namespace=key)
        except (OSError, RuntimeError, AttributeError, ImportError) as error:
            for dispatcher, original in previous:
                dispatcher._cache = original
            report["setup_error"] = type(error).__name__
        report["setup_ms"] = (perf_counter() - started) * 1000
        yield report
        if report["enabled"]:
            after_hits, after_misses = _counts(dispatchers)
            report.update(hits=after_hits - hits, misses=after_misses - misses)
    finally:
        for dispatcher, original in previous:
            dispatcher._cache = original
