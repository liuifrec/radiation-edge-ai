"""Small deterministic contracts for the separate, training-only v4 experiment."""

import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).parents[1] / "scripts/analysis/stardist_stem_equalize.py"
spec = spec_from_file_location("stardist_stem_equalize", path)
v4 = module_from_spec(spec)
spec.loader.exec_module(v4)


def test_old_protocol_and_training_ranges_are_pinned():
    plan = v4.protocol()
    old = path.parents[2] / "docs/STARDIST_ENGINEERING_V1.json"
    assert (
        hashlib.sha256(old.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == plan["engineering_policy_sha256"]
    )
    assert plan["id"].endswith("-v4") and plan["model_id"] == 32806


def test_range_uses_minimum_nonnegative_power_and_refuses_over_budget():
    upper = 127.0 / 512
    peaks = np.array([0, upper, upper * 2, upper * 3] * 8)
    scale, bits = np.ones(32), np.full(32, 9)
    expected = np.tile([0, 0, 1, 2], 8)
    np.testing.assert_array_equal(v4.shifts(peaks, scale, bits), expected)
    peaks[0] = np.nextafter(4 * upper, np.inf)
    with pytest.raises(ValueError, match="budget"):
        v4.shifts(peaks, scale, bits)
    peaks[0] = np.nan
    with pytest.raises(ValueError, match="calibration"):
        v4.shifts(peaks, scale, bits)


def test_dyadic_change_preserves_relu_and_following_conv():
    rng = np.random.default_rng(4)
    weight = rng.standard_normal((32, 9)).astype(np.float32)
    bias = rng.standard_normal(32).astype(np.float32)
    next_weight = rng.standard_normal((32, 32)).astype(np.float32)
    d = np.arange(32, dtype=np.int32) % 3
    x = rng.standard_normal(9).astype(np.float32)
    old = next_weight @ np.maximum(0, weight @ x + bias)
    y = v4.rescale(weight, -d[:, None]) @ x + v4.rescale(bias, -d)
    new = v4.rescale(next_weight, d[None, :]) @ np.maximum(0, y)
    assert v4.exact(old, new)["bitwise"]
    with pytest.raises(ValueError, match="reversible"):
        v4.rescale(np.array([np.finfo(np.float32).max], np.float32), np.array([2]))


def test_bitwise_gate_rejects_sign_bit_and_nan():
    a = np.zeros(3, dtype=np.float32)
    assert not v4.exact(a, -a)["bitwise"]
    with pytest.raises(ValueError, match="Invalid output"):
        v4.exact(a, a + np.nan)


def test_placement_refuses_incomplete_or_changed_training_receipt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    graph = tmp_path / "optimized.onnx"
    graph.write_bytes(b"fixture")
    plan = v4.protocol()
    receipt = tmp_path / "parity.json"
    receipt.write_text(
        json.dumps(
            {
                "protocol_sha256": v4.POLICY,
                "candidate": plan["id"],
                "parent_sha256": plan["ancestor_optimized_sha256"],
                "script_sha256": v4.sha(path),
                "graph_sha256": v4.sha(graph),
                "training_only": True,
                "passed": True,
                "fields": [],
            }
        )
    )
    output = tmp_path / "must-not-launch"
    with pytest.raises(ValueError, match="Incomplete"):
        v4.place(tmp_path, output, v4.sha(receipt))
    with pytest.raises(ValueError, match="changed"):
        v4.place(tmp_path, output, "0" * 64)
    assert not output.exists()
