"""Synthetic checks for the offline Conv43 sensitivity proxy."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_weight_sensitivity

    return stardist_weight_sensitivity


def test_per_output_scales_symmetric_ties_and_zero_filter(probe):
    weights = np.array([[127, 0.5, 1.5, -1.5], [254, 1, 3, -3], [0, 0, 0, 0]], dtype=np.float32)[
        :, None, None, :
    ]
    original = weights.copy()
    np.testing.assert_array_equal(
        probe.rounded(weights, 8)[:, 0, 0], [[127, 0, 2, -2], [254, 0, 4, -4], [0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(weights, original)
    assert np.max(np.abs(probe.rounded(weights, 16) - weights)) < 0.01
    with pytest.raises(ValueError):
        probe.rounded(weights, 15)
    weights[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        probe.rounded(weights, 8)


def test_distances_are_in_local_steps(probe):
    x = np.array([1.0, 1.0], dtype=np.float32)
    stats = probe.difference(x, np.zeros_like(x), np.array([1, 0.25]))
    assert stats["mean_absolute_steps"] == 2.5
    assert stats["outside_one_step_count"] == 1
    with pytest.raises(ValueError):
        probe.difference(x, x, np.array([0, 1]))


def test_hypothesis_requires_material_and_reduced_perturbation(probe):
    low = {"elements": 100, "mean_absolute_steps": 1, "outside_one_step_count": 2}
    high = dict(low, mean_absolute_steps=0.25)
    assert probe.supports_hypothesis(low, high)
    assert not probe.supports_hypothesis(dict(low, outside_one_step_count=1), high)
    assert not probe.supports_hypothesis(low, dict(high, mean_absolute_steps=0.251))
    assert not probe.supports_hypothesis(low, dict(high, outside_one_step_count=3))
