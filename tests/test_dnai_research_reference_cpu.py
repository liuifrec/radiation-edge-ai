import numpy as np
import pytest

from radiation_edge_ai.dna_fiber import research_reference_cpu as replay


def test_exact_logits_and_signed_zero_remain_distinct():
    left = np.array([0., -1., 2.], dtype=np.float32)
    assert replay.delta(left, left.copy())["bit_equal"]
    right = np.array([-0., -1., 2.], dtype=np.float32)
    error = replay.delta(left, right)
    assert error == {"bit_equal": False, "mean_abs": 0., "max_abs": 0.}
    right[1] = 2.
    error = replay.delta(left, right)
    assert error["max_abs"] == 3. and error["mean_abs"] == 1.


@pytest.mark.parametrize("bad", [np.array([1], dtype=np.float64), np.ones((2,), dtype=np.float32),
                                np.array([float("nan")], dtype=np.float32)])
def test_incompatible_or_nonfinite_logits_fail(bad):
    with pytest.raises(ValueError):
        replay.delta(np.ones((1,), dtype=np.float32), bad)


def test_archive_rejects_changed_bytes_before_ort(tmp_path):
    import hashlib

    path = tmp_path/"tensor.npy"
    path.write_bytes(b"historical")
    identity = hashlib.sha256(path.read_bytes()).hexdigest()
    assert replay.checked(tmp_path, path.name, identity) == path
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="identity"):
        replay.checked(tmp_path, path.name, identity)
