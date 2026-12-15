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
    failure = pytest.raises(RuntimeError, match="measurement")
    with failure, cache.compilation_cache(identity()) as report:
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
    failure = pytest.raises(ValueError, match="actual failure")
    with failure, cache.compilation_cache(identity()) as report:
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


def _fake_files(tmp_path, report):
    directory = tmp_path / report["namespace"] / "postprocess"
    index = directory / "skan.example.nbi"
    code = directory / "skan.example.1.nbc"
    index.write_bytes(b"synthetic index")
    code.write_bytes(b"synthetic object")
    return index, code


def test_same_shape_different_images_and_repeat_are_recomputed(targets, tmp_path):
    _, pair = targets
    a = np.zeros((1, 3, 8, 8), dtype=np.float32)
    a[0, 1] = np.eye(8)
    b = a[:, ::-1].copy()
    b[0, 2, :, 1] = 2
    results, reports = [], []
    for number, image in enumerate((a, b, a)):
        with cache.compilation_cache(identity()) as report:
            assert report["enabled"]
            if number == 0:
                pair[0].signatures.append("array")
                pair[0].stats.cache_misses["array"] = 1
                _fake_files(tmp_path, report)
            results.append(assay._three_class_labels(image))
        np.testing.assert_array_equal(results[-1], np.argmax(image[0], axis=0))
        reports.append(report)
    assert not np.array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])
    assert results[0] is not results[2]
    assert [r["cache_state"] for r in reports] == ["cold", "verified", "verified"]
    assert [r["new_signatures"] for r in reports] == [1, 0, 0]
    assert [r["in_memory_signatures_before"] for r in reports] == [0, 1, 1]
    assert [r["in_memory_signatures_after"] for r in reports] == [1, 1, 1]
    assert [r["misses"] for r in reports] == [1, 0, 0]
    assert [r["hits"] for r in reports] == [0, 0, 0]


def test_key_covers_model_geometry_adapter_and_reconstruction(tmp_path, monkeypatch):
    config = SimpleNamespace()
    key = cache._namespace(identity(), config)
    assert cache._namespace({**identity(), "clarity": 2}, config) != key
    with monkeypatch.context() as change:
        change.setitem(cache.REFERENCES[cache.DNAI]["artifacts"], "nef", ("new", "changed"))
        assert cache._namespace(identity(), config) != key
    with monkeypatch.context() as change:
        change.setitem(cache._GEOMETRY, "stride", 128)
        assert cache._namespace(identity(), config) != key
    source = tmp_path / "adapter.py"
    source.write_bytes(b"revision 1")
    monkeypatch.setattr(cache, "__file__", str(source))
    monkeypatch.setattr(cache, "_IMPLEMENTATION", (source.name,))
    before = cache._namespace(identity(), config)
    source.write_bytes(b"revision 2")
    assert cache._namespace(identity(), config) != before


def test_changed_configuration_rejects_loaded_signatures(targets):
    config, pair = targets
    with cache.compilation_cache(identity()):
        pair[0].signatures.append("array")
    config.BOUNDSCHECK = 1
    failure = pytest.raises(ValueError, match="Restart the host")
    with failure, cache.compilation_cache(identity()):
        pytest.fail("Stale signature was accepted")


@pytest.mark.parametrize("change", ["nbi", "nbc", "extra", "missing", "manifest", "unsealed"])
def test_invalid_entries_are_bypassed_without_touching_them(targets, tmp_path, monkeypatch, change):
    _, pair = targets
    with cache.compilation_cache(identity()) as report:
        index, code = _fake_files(tmp_path, report)
    manifest = tmp_path / (report["namespace"] + ".json")
    if change == "nbi":
        index.write_bytes(b"corrupt index")
    elif change == "nbc":
        code.write_bytes(b"truncated")
    elif change == "extra":
        (index.parent / "orphan.nbc").write_bytes(b"extra")
    elif change == "missing":
        code.unlink()
    elif change == "manifest":
        manifest.write_bytes(b"{")
    else:
        manifest.unlink()

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    monkeypatch.setattr(cache, "_enable", lambda *_: pytest.fail("attempted Numba read"))
    before = snapshot()
    with cache.compilation_cache(identity()) as info:
        assert not info["enabled"] and info["cache_state"] == "invalid"
        assert all(d._cache == "original" for d in pair)
    assert snapshot() == before


def test_failed_export_does_not_approve_partial_cache(targets, tmp_path):
    failure = pytest.raises(ValueError, match="algorithm failed")
    with failure, cache.compilation_cache(identity()) as report:
        _fake_files(tmp_path, report)
        raise ValueError("algorithm failed")
    assert not (tmp_path / (report["namespace"] + ".json")).exists()
    with cache.compilation_cache(identity()) as report:
        assert not report["enabled"] and report["cache_state"] == "invalid"


def test_publish_failure_keeps_results_available_but_unverified(targets, tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("read only")

    monkeypatch.setattr(cache, "_publish", fail)
    with cache.compilation_cache(identity()) as report:
        _fake_files(tmp_path, report)
    assert report["publish_error"] == "OSError"
    with cache.compilation_cache(identity()) as retry:
        assert not retry["enabled"] and retry["cache_state"] == "invalid"


def test_busy_namespace_is_not_opened_or_unlocked(targets, tmp_path):
    config, _ = targets
    key = cache._namespace(identity(), config)
    lock = tmp_path / (key + ".lock")
    lock.write_bytes(b"existing lock")
    with cache.compilation_cache(identity()) as report:
        assert not report["enabled"]
    assert lock.read_bytes() == b"existing lock"


def test_unsupported_changed_adapter_cannot_reuse_live_code(targets):
    _, pair = targets
    with cache.compilation_cache(identity()):
        pair[0].signatures.append("array")
    changed = {**identity(), "input_adapter": "upstream"}
    failure = pytest.raises(ValueError, match="Restart the host")
    with failure, cache.compilation_cache(changed):
        pytest.fail("Stale adapter was accepted")
