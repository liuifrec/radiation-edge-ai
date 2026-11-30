import numpy as np
import pytest

from radiation_edge_ai.research_acquisition import prepare_burden


def test_native_pair_is_centered_without_resize():
    fitc = np.arange(15, dtype=np.uint16).reshape(3, 5)
    dapi = np.full_like(fitc, 19)
    result = prepare_burden(fitc, dapi)
    assert result.shape == (1, 3, 256, 256) and result.dtype == np.float32
    assert result[0, 0, 126, 125] == 0 and result[0, 0, 128, 129] == 1
    assert not result[0, 1:].any()
    assert np.count_nonzero(result) == np.count_nonzero(result[0, 0, 126:129, 125:130])


@pytest.mark.parametrize("invalid", [np.zeros((257, 1)), np.zeros((1, 4, 4)), np.empty((0, 2)),
                                     np.array([[float("nan")]]), np.array([[1j]])])
def test_unsupported_inputs_rejected(invalid):
    with pytest.raises(ValueError):
        prepare_burden(invalid, invalid)


def test_mismatched_channels_rejected():
    with pytest.raises(ValueError):
        prepare_burden(np.ones((1, 2)), np.ones((2, 1)))
