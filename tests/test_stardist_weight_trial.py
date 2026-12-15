"""Only weights may change in the final fixed-graph experiment."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
import stardist_weight_trial as experiment  # noqa: E402


def test_wider_weights_leave_external_precision_alone():
    kwargs = {}

    def native(*args, **settings):
        kwargs.update(settings)
        return [1]

    model = SimpleNamespace(onnx_path="frozen")
    experiment.configure(native, model, [0] * 12, ".")
    old = copy.deepcopy(kwargs)
    experiment.previous.analyze(native, model, [0] * 12, ".")
    assert kwargs["weight_bitwidth_mode"] == "int8"
    assert old == dict(kwargs, weight_bitwidth_mode="int16")


def test_no_unverified_weight_widening():
    key = experiment.TARGET
    old = {
        key: {
            "input_node_name": ["input"],
            "cpu_mode": False,
            "weight_bitwidth": [8],
            "output_datapath_bitwidth": [15],
        }
    }
    now = copy.deepcopy(old)
    assert not experiment.precision(old, now, key)["wider_target_weights"]
    now[key]["weight_bitwidth"] = [16]
    assert all(experiment.precision(old, now, key).values())
    now[key]["output_datapath_bitwidth"] = [8]
    assert not experiment.precision(old, now, key)["same_topology_and_datapath_widths"]
