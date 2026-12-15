"""The optional DNAi host cache must never change a measurement or mask an error."""

from types import SimpleNamespace

import numpy as np
import pytest

from radiation_edge_ai import research_assay_batch as assay
from radiation_edge_ai import research_dnai_cache as cache


def identity():
    return {
        "input_adapter": "fixed_512_v1",
        "versions": {"numba": "0.67.0", "torch": "example"},
        "sources_sha256": dict(cache._KERNELS),
    }


def test_three_class_labels_preserve_all_first_index_ties():
    import itertools

    x = np.array(list(itertools.product([0.0, 0.5, 1.0], repeat=3)), dtype=np.float32)
    x = x.T.reshape(1, 3, 3, 9)
    before = x.copy()
    actual = assay._three_class_labels(x)
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, np.argmax(x[0], axis=0))
    np.testing.assert_array_equal(before, x)
    with pytest.raises(ValueError):
        assay._three_class_labels(x[:, :2])
    x[0, 2, 0, 0] = np.nan
    with pytest.raises(ValueError):
        assay._three_class_labels(x)


def test_changed_source_or_abi_never_reuses_kernel_cache(monkeypatch):
    monkeypatch.setattr(cache, "_targets", lambda: pytest.fail("unexpected compiler import"))
    known = identity()
    config = SimpleNamespace(BOUNDSCHECK=None)
    old = cache._namespace(known, config)
    assert cache._namespace(known, SimpleNamespace(BOUNDSCHECK=1)) != old
    for field, value in (
        ("versions", {"numba": "0.68"}),
        ("sources_sha256", {}),
        ("input_adapter", "upstream"),
    ):
        with cache.compilation_cache({**known, field: value}) as info:
            assert not info["enabled"]
    updated = identity()
    updated["sources_sha256"]["dnafiber/postprocess/core.py"] = "changed"
    assert old != cache._namespace(updated, config)
    updated = identity()
    updated["versions"]["torch"] = "new"
    assert old != cache._namespace(updated, config)


@pytest.fixture
def targets(tmp_path, monkeypatch):
    config = SimpleNamespace(CACHE_DIR="", CACHE_LOCATOR_CLASSES="", DISABLE_JIT=False)

    class Fake:
        def __init__(self):
            self._cache = "original"
            self.signatures = []
            self.stats = SimpleNamespace(cache_hits={}, cache_misses={})

        def enable_caching(self):
            assert config.CACHE_LOCATOR_CLASSES == "UserProvidedCacheLocator"
            assert config.CACHE_DIR == str(tmp_path / cache._namespace(identity(), config))
            directory = tmp_path / cache._namespace(identity(), config) / "postprocess"
            directory.mkdir(parents=True, exist_ok=True)
            self._cache = SimpleNamespace(cache_path=str(directory))

    dispatchers = [Fake(), Fake()]
    monkeypatch.setattr(cache, "_cache_base", lambda: tmp_path)
    monkeypatch.setattr(cache, "_targets", lambda: (config, dispatchers))
    return config, dispatchers


def test_config_and_dispatcher_restoration_with_hit_reporting(targets):
    config, pair = targets
    with cache.compilation_cache(identity()) as report:
        assert report["enabled"]
        assert config.CACHE_DIR == config.CACHE_LOCATOR_CLASSES == ""
        assert all(d._cache != "original" for d in pair)
        pair[0].stats.cache_hits["one"] = 2
        pair[1].stats.cache_misses["two"] = 1
    assert report["hits"] == 2 and report["misses"] == 1
    assert all(d._cache == "original" for d in pair)


def test_setup_failure_falls_back_but_assay_failure_propagates(targets, monkeypatch):
    config, pair = targets

    def fail():
        raise OSError("not writable")

    monkeypatch.setattr(pair[1], "enable_caching", fail)
    with pytest.raises(RuntimeError, match="measurement"):
        with cache.compilation_cache(identity()) as report:
            assert not report["enabled"] and report["setup_error"] == "OSError"
            assert all(d._cache == "original" for d in pair)
            assert config.CACHE_DIR == config.CACHE_LOCATOR_CLASSES == ""
            raise RuntimeError("measurement failed")


def test_cache_never_overrides_existing_configuration(targets):
    config, pair = targets
    config.CACHE_DIR = "configured"
    with cache.compilation_cache(identity()) as report:
        assert not report["enabled"]
    assert config.CACHE_DIR == "configured"
    assert all(d._cache == "original" for d in pair)


def test_early_exit_for_disabled_and_missing_user_cache(monkeypatch):
    monkeypatch.setenv("RADEDGE_DNAI_JIT_CACHE", "0")
    assert cache._cache_base() is None
    monkeypatch.delenv("RADEDGE_DNAI_JIT_CACHE")
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert cache._cache_base() is None


def test_local_cache_restores_after_real_assay_exception(targets):
    config, pair = targets
    with pytest.raises(ValueError, match="actual failure"):
        with cache.compilation_cache(identity()) as report:
            assert report["enabled"]
            raise ValueError("actual failure")
    assert all(d._cache == "original" for d in pair)
    assert config.CACHE_DIR == config.CACHE_LOCATOR_CLASSES == ""


def test_refuses_locator_outside_namespace(targets, tmp_path, monkeypatch):
    _, pair = targets

    def redirect():
        pair[0]._cache = SimpleNamespace(cache_path=str(tmp_path))

    monkeypatch.setattr(pair[0], "enable_caching", redirect)
    with cache.compilation_cache(identity()) as info:
        assert not info["enabled"] and info["setup_error"] == "OSError"
        assert all(d._cache == "original" for d in pair)
