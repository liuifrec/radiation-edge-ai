"""Offline contracts for the synthetic KL720 range probe. No SDK or device is used."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import probe_kl720_named_range

    return probe_kl720_named_range


def test_named_relu_is_four_channel_and_has_the_analytical_output(probe):
    onnx = pytest.importorskip("onnx")
    graph = probe.fixture()
    onnx.checker.check_model(graph)
    assert graph.ir_version == 7 and graph.opset_import[0].version == 11
    shape = {}
    for value in [*graph.graph.input, *graph.graph.output, *graph.graph.value_info]:
        shape[value.name] = [d.dim_value for d in value.type.tensor_type.shape.dim]
    assert shape["probe_input"] == shape["probe_output"] == [1, 1, 32, 32]
    assert shape["hidden"] == shape["after_relu"] == [1, 4, 32, 32]
    nodes = list(graph.graph.node)
    assert [n.op_type for n in nodes] == ["Constant"] * 4 + ["Conv", "Relu", "Conv"]
    assert nodes[-2].name == "probe_relu" and list(nodes[-2].output) == ["after_relu"]

    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    # Dyadic inputs keep every multiply and add exact, including cancellation.
    x = np.arange(-512, 512, dtype=np.float32).reshape(1, 1, 32, 32) / 512
    (actual,) = session.run(["probe_output"], {"probe_input": x})
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, 0.25 * np.maximum(x, 0))


@pytest.mark.parametrize("mode", ["named", "shared", "collapsed"])
def test_probe_uses_equal_effective_steps_and_checks_the_emitted_descriptor(
    probe, monkeypatch, tmp_path, mode
):
    # Stub only the vendor boundary. The actual probe builds each configuration
    # and parses the simulated descriptor files, including a negative control.
    expected = {
        "default": None,
        "named": {"probe_relu": {"scale": [1] * 4, "radix": [7, 6, 5, 4]}},
        "shared": {"probe_relu": {"scale": [8, 4, 2, 1], "radix": [4] * 4}},
    }
    shared = mode == "shared"
    seen = []

    def generate(path, calibration, target, *, quan_config, p_output, **kwargs):
        folder = Path(p_output)
        seen.append(folder.name)
        assert target == 720 and quan_config == expected[folder.name]
        original, flipped = calibration["probe_input"]
        assert original.shape == (1, 1, 32, 32) and original.dtype == np.float32
        np.testing.assert_array_equal(flipped, original[:, :, ::-1, :])
        (folder / "model_fx_report.json").write_text(json.dumps({"kdp720/bie": "fake.bie"}))
        (folder / "fake.bie").write_bytes(b"synthetic test")

    def dump(target, bie, metadata):
        folder = Path(metadata.decode())
        name = folder.parent.name
        shape = {"dp_info": {"after_relu": {"node_name": ["node"]}}}
        (folder / "SnrShapeInfo.json").write_text(json.dumps(shape))
        # Even a control that happens to match must never qualify a request.
        emitted = expected["named" if name == "default" else name]["probe_relu"]
        descriptor = {"output_scale": [emitted["scale"]],
                      "output_datapath_radix": [[4] * 4 if mode == "collapsed" else emitted["radix"]]}
        (folder / "radix.json").write_text(json.dumps({"node": descriptor}))

    def model(model_id, version, target, onnx_model):
        assert (model_id, version, target) == (32805, "0001", "720")
        return SimpleNamespace(onnx_path="fixture.onnx")

    monkeypatch.setattr(probe, "fixture", lambda: object())
    monkeypatch.setitem(sys.modules, "ktc", SimpleNamespace(ModelConfig=model))
    monkeypatch.setitem(sys.modules, "sys_flow.run", SimpleNamespace(gen_fx_model=generate))
    monkeypatch.setattr(probe, "ctypes", SimpleNamespace(
        CDLL=lambda path: SimpleNamespace(dump_radix_json=dump),
        c_int=int, c_char_p=bytes,
    ))
    out = tmp_path / "probe"
    probe.run(out, shared_radix=shared)
    assert seen == (["shared"] if shared else ["default", "named"])
    for name in seen:
        report = json.loads((out / name / "range.json").read_bytes())
        assert report["requested"] == expected[name]
        assert report["distinct_requested_grids"] is (name != "default" and mode != "collapsed")
        if name != "default":
            request = report["requested"]["probe_relu"]
            np.testing.assert_array_equal(
                np.exp2(request["radix"]) * request["scale"], [128, 64, 32, 16]
            )
