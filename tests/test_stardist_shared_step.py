"""Synthetic checks for the training-only boundary sensitivity calculation."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_shared_step

    return stardist_shared_step


def test_shared_step_fills_positive_range_without_overflow(screen):
    peaks = np.array([127, 63.5, 32, 0] * 8)
    step, shift = screen.aligned_grid(peaks)
    assert step == 1 and shift.tolist() == [0, 1, 1, 0] * 8
    values = peaks.astype(np.float32).reshape(1, 32, 1, 1)
    np.testing.assert_array_equal(screen.project(values, step, shift), values)
    values[0, 1, 0, 0] = 63.51
    with pytest.raises(ValueError, match="clip"):
        screen.project(values, step, shift)


def test_rounding_precedes_inverse_channel_scaling(screen):
    x = np.zeros((1, 32, 1, 4), np.float32)
    x[0, 1] = [0.25, 0.75, 1.25, 1.75]
    actual = screen.project(x, 1, np.ones(32, np.int32))
    np.testing.assert_array_equal(actual[0, 1, 0], [0, 1, 1, 2])
    with pytest.raises(ValueError, match="maxima"):
        screen.aligned_grid(np.zeros(32))
