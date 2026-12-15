"""Small synthetic controls for the single coupled StarDist replay."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_coupled_control as module

    return module


def test_signed_capture_requires_its_own_digest_and_channel_scales(probe, tmp_path):
    path = tmp_path / "tap-87.bin"
    raw = np.array([1, -1, 2, -2], np.int8).tobytes()
    path.write_bytes(raw)
    layer = {"index": 87, "shape": [1, 2, 1, 2]}
    stats = {
        "bits": 8,
        "dtype": "|i1",
        "index": 87,
        "native_signed_sha256": hashlib.sha256(raw).hexdigest(),
        "radix_per_channel": [1, 2],
        "scale_per_channel": [1, 2],
    }
    tap = {"index": 87, "activation": stats}
    words, step = probe.signed(tmp_path, layer, tap)
    np.testing.assert_array_equal(words * step, [[[[0.5, -0.5]], [[0.25, -0.25]]]])
    path.write_bytes(raw[::-1])
    with pytest.raises(ValueError, match="signed activation"):
        probe.signed(tmp_path, layer, tap)


def test_step_distances_exclude_one_and_do_not_overflow_int8(probe):
    step = np.array([[[[1 / 3]]]])
    observed = np.array([[[[0, 1, 2, -128]]]], np.int8)
    rounded = (np.array([[[[0, 0, 0, 127]]]]) * step).astype(np.float32)
    assert probe.distance(rounded, step, observed) == {
        "elements": 4,
        "mean_absolute_steps": 64.5,
        "peak_absolute_steps": 255,
        "outside_one_step_count": 2,
    }
    with pytest.raises(ValueError, match="Off-grid"):
        probe.distance(rounded + np.float32(0.01), step, observed)


@pytest.mark.parametrize("fault", [None, "interior", "clean_heads", "signed_heads"])
def test_only_the_coupled_arm_rounds_at_the_second_boundary(probe, fault):
    clean = np.array([[[[0.5, 1, 2, 3]]]], np.float32)
    measured = np.array([[[[0.25, 0.75, 1.25, 64]]]], np.float32)
    grid = {"bits": 8, "radix_per_channel": [0], "scale_per_channel": [1]}

    def middle(names, feed):
        assert names == [probe.LAST]
        return [feed[probe.FIRST] * 2]

    def endpoints(value):
        return [value, -value]

    def tail(names, feed):
        assert names == ["probability", "distance"]
        return endpoints(feed[probe.LAST])

    def direct(names, feed):
        values = endpoints(feed[probe.FIRST] * 2)
        if fault == "signed_heads":
            values[1] += 1
        return values

    control = endpoints(clean * 2)
    if fault == "clean_heads":
        control[0] += 1
    reference = clean * 2
    if fault == "interior":
        reference.flat[0] += 1
    args = (
        SimpleNamespace(run=middle),
        SimpleNamespace(run=direct),
        SimpleNamespace(run=tail),
        (clean, reference),
        measured,
        ["probability", "distance"],
        control,
        grid,
    )
    if fault:
        with pytest.raises(ValueError, match="interior|bitwise"):
            probe.coupled(*args)
        return
    baseline, joint, rounded = probe.coupled(*args)
    np.testing.assert_array_equal(baseline[0], measured * 2)
    np.testing.assert_array_equal(rounded, [[[[0, 2, 2, 127]]]])
    np.testing.assert_array_equal(joint[0], rounded)
    np.testing.assert_array_equal(joint[1], -rounded)
