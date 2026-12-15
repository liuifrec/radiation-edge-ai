"""Offline regression tests for the clean12 StarDist descriptor decision."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import check_stardist_equalize

    return check_stardist_equalize


def node():
    return {
        "output_datapath_bitwidth": [8],
        "output_scale": [[1.0] * 32],
        "output_datapath_radix": [[7] * 32],
    }


def test_direct_consumers_only_and_no_bitwidth_or_topology_drift(gate):
    first, second = gate.v4.STEM, gate.v4.CONSUMER
    before = {
        first: {"input_node_name": ["x"]},
        "relu": {"input_node_name": [first]},
        second: {"input_node_name": ["relu"]},
        "relu2": {"input_node_name": [second]},
        "pool": {"input_node_name": ["relu2"]},
    }
    after = deepcopy(before)
    after[first]["weight_scale"] = [2]
    after["relu2"]["relu_shift"] = [3]
    after["pool"]["input_max_val_per_channel"] = [4]
    assert gate.compare_nodes(before, after, "relu")["review"] == []
    after["pool"]["pconv_shift"] = [5]
    after[second]["working_input_bitwidth"] = [16]
    after["relu"]["input_node_name"] = ["x"]
    actual = gate.compare_nodes(before, after, "relu")["review"]
    assert sorted(actual) == sorted(
        [
            ["pool", "pconv_shift"],
            [second, "working_input_bitwidth"],
            ["relu", "input_node_name"],
        ]
    )
    del after["pool"]
    with pytest.raises(ValueError, match="nodes"):
        gate.compare_nodes(before, after, "relu")


def test_upper_endpoint_inclusive_and_one_pixel_overflow_rejects(gate):
    x = np.zeros((1, 32, 320, 320), np.float32)
    x[0, :, 0, 0] = 127 / 128
    rows = [(str(i), x) for i in range(12)]
    expected = np.full(32, 127 / 128)
    passing = gate.training_range(node(), expected, rows)
    assert passing["predicted_maxima_match"] and passing["outside_channels"] == []
    y = x.copy()
    y[0, 17, 1, 1] = np.nextafter(np.float32(127 / 128), np.float32(1))
    rows[-1] = ("11", y)
    failed = gate.training_range(node(), expected, rows)
    assert failed["outside_channels"] == [17] and failed["above_range"] == 1
    assert not failed["predicted_maxima_match"]
    assert failed["values"] == 39321600
    with pytest.raises(ValueError, match="unique"):
        gate.training_range(node(), expected, [])


@pytest.mark.parametrize(
    "key,bad",
    [
        ("output_scale", [[0] * 32]),
        ("output_datapath_radix", [[0.5] * 32]),
        ("output_datapath_bitwidth", [16]),
        ("output_scale", [[np.nan] * 32]),
    ],
)
def test_bad_codebook_is_rejected_before_reading_inputs(gate, key, bad):
    with pytest.raises(ValueError, match="descriptor"):
        gate.training_range({**node(), key: bad}, np.zeros(32), [])
