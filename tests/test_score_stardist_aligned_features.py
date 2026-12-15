"""Exercise training-only authenticated suffix replay using tiny, synthetic data."""

import hashlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import score_stardist_aligned_features as module

    return module


def test_controls_require_bitwise_equality_on_both_finite_heads(scorer):
    x = np.array([0, 1], np.float32)
    scorer.exact([x.copy(), x.copy()], [x, x])
    signed_zero = np.array([-0.0, 1], np.float32)
    for altered in ([x], [x, signed_zero], [x.astype(float), x], [x, x[None]], [x, x + 1e-6]):
        with pytest.raises(ValueError, match="bitwise"):
            scorer.exact(altered, [x, x])
    with pytest.raises(ValueError, match="bitwise"):
        scorer.exact([x, x + np.nan], [x, x + np.nan])


def test_panel_requires_all_four_historical_fields_in_order_and_both_cuts(scorer):
    rows = [{"id": str(i), "input_sha256": str(i)} for i in range(12)]
    members = [{**rows[i], "training_index": i} for i in (1, 4, 7, 10)]
    layers = [{"index": i, "source_tensor": name} for i, name in scorer.TAPS.items()]
    plan = {"members": members, "layers": layers}
    scorer.panel(plan, rows)
    for changes in (
        {"members": members[:3]},
        {"members": members[::-1]},
        {"members": members[:3] + [{**members[-1], "input_sha256": "unregistered"}]},
        {"layers": layers[:1]},
        {"layers": layers[::-1]},
        {"layers": [layers[0], {**layers[1], "source_tensor": "different"}]},
    ):
        with pytest.raises(ValueError, match="historical"):
            scorer.panel({**plan, **changes}, rows)


def test_projected_and_unprojected_comparisons_keep_the_same_limits(scorer, monkeypatch):
    def measure(heads, target, thresholds, limits):
        assert thresholds == {"prob": 0.45} and limits == {"max": 1}
        return heads - target

    monkeypatch.setattr(scorer, "measure", measure)
    assert scorer.compare(6, 2, 3, {"prob": 0.45}, {"max": 1}) == {
        "vs_unprojected_ancestor": 4,
        "vs_projected_control": 3,
    }


@pytest.mark.parametrize("index", [42, 87])
def test_authenticated_signed_buffer_replayed_only_after_exact_controls(scorer, tmp_path, index):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from score_stardist_features import PUBLIC_HEADS, sessions

    h = onnx.helper
    name = scorer.TAPS[index]
    shape = [1, 1, 2, 2]
    layer = {"index": index, "source_tensor": name, "vendor_tensor": "feature", "shape": shape}

    def tensor(key):
        return h.make_tensor_value_info(key, onnx.TensorProto.FLOAT, shape)

    graph = h.make_graph(
        [
            h.make_node("Relu", ["fluorescence"], [name]),
            h.make_node("Identity", [name], [PUBLIC_HEADS[0]]),
            h.make_node("Neg", [name], [PUBLIC_HEADS[1]]),
        ],
        "two-head-test",
        [tensor("fluorescence")],
        [tensor(k) for k in PUBLIC_HEADS],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    path = tmp_path / "test.onnx"
    onnx.save(model, str(path))
    original, instrumented = sessions(path, [layer])
    context = (
        instrumented,
        *scorer.suffix(onnx.shape_inference.infer_shapes(model), name, PUBLIC_HEADS),
    )
    feed = {"fluorescence": np.array([[[[-1, 0], [1.25, 0.6]]]], np.float32)}
    control = original.run(list(PUBLIC_HEADS), feed)
    signed = np.array([0, 0, 5, 1], np.int8).reshape(shape)
    tap = tmp_path / f"tap-{index:02d}.bin"
    tap.write_bytes(signed.tobytes())
    desc = {
        "output_datapath_bitwidth": [8],
        "output_datapath_radix": [[2]],
        "output_scale": [[1.0]],
    }
    feature = {
        "native_prefix": "layer_feature",
        "dtype": "|i1",
        "index": index,
        "file": tap.name,
        "sha256": hashlib.sha256(tap.read_bytes()).hexdigest(),
        "native_float_max_abs": 0,
        "native_float_sha256": "f" * 64,
    }
    args = (tmp_path, layer, feature, desc, context, feed)
    stats, replay, isolated = scorer.replay(*args, control)
    np.testing.assert_array_equal(isolated[0], [[[[0, 0], [1.25, 0.5]]]])
    np.testing.assert_array_equal(isolated[1], -isolated[0])
    assert stats["outside_one_step_count"] == 1
    np.testing.assert_array_equal(replay[0], signed / 4)
    np.testing.assert_array_equal(replay[1], -signed / 4)
    with pytest.raises(ValueError, match="bitwise"):
        scorer.replay(*args, [control[0], control[1] + 1e-5])
    tap.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unbound"):
        scorer.replay(*args, control)


def test_ideal_grid_uses_per_channel_scale_ties_and_signed_endpoints(scorer):
    x = np.array([[[[0.5, 1.5, 128]], [[0.125, -0.375, -36]]]], np.float32)
    grid = {"bits": 8, "radix_per_channel": [0, 1], "scale_per_channel": [1, 2]}
    observed = scorer.nearest_activation(x, grid)
    np.testing.assert_array_equal(observed, [[[[0, 2, 127]], [[0, -0.5, -32]]]])
    with pytest.raises(ValueError, match="grid"):
        scorer.nearest_activation(x, {**grid, "scale_per_channel": [0, 2]})
