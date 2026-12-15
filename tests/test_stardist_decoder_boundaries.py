"""Synthetic checks for the four-field StarDist complete-cut diagnostic."""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_decoder_boundaries as module

    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected launch"))
    return module


def test_worker_syntax_and_frontier_membership(probe):
    ast.parse(Path(probe.__file__).read_text(encoding="utf-8"), feature_version=7)
    assert len(probe.TAPS) == len(set(probe.TAPS)) == 23
    assert probe.TAPS == tuple(sorted(probe.TAPS))
    assert probe.TAPS[0] == 42 and probe.TAPS[-1] == 87
    for cut in probe.CUTS:
        k = cut[-1]
        assert cut[:-1] == tuple(i for i, end in ((49, 81), (54, 74), (59, 67)) if i < k < end)
    for concat, pair in probe.CONCATS.items():
        previous = probe.CUTS[probe.TAPS.index(concat) - 1]
        assert previous[-2:] == tuple(reversed(pair))


def test_only_four_fields_and_terminal_files_enter_pinned_worker(probe, tmp_path):
    root, out = tmp_path / "root", tmp_path / "out"
    source = probe.source
    model = root / "stem-v5-bie"
    raw = root / "stem-v5-training/raw"
    inputs = tmp_path / source.INPUTS
    for folder in (out, model / "metadata", raw, inputs):
        folder.mkdir(parents=True)
    (out / "mapping.json").write_text("{}")
    (model / source.train.BIE).touch()
    (model / "metadata/radix.json").touch()
    (inputs / "readout.npy").touch()
    members = []
    for i in (1, 4, 7, 10):
        name = f"train-{i:02d}.npy"
        (inputs / name).touch()
        heads = {}
        for head in ("probability", "distance"):
            file = f"{i:02d}-{head}.npy"
            (raw / file).touch()
            heads[head] = {"file": file}
        members.append({"input": name, "training_index": i, "heads": heads})
    plan = {"members": members}
    cmd = probe.command(tmp_path, root, out, plan)
    assert cmd[:13] == [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "3g",
        "--memory-swap",
        "3g",
    ]
    assert cmd[cmd.index(source.IMAGE) + 1 :][:3] == ["-k", "10", "900"]
    mounts = [cmd[i + 1] for i, entry in enumerate(cmd) if entry == "-v"]
    assert [v for v in mounts if not v.endswith(":ro")] == [f"{out.resolve()}:/evidence"]
    assert sum(":/inputs/" in v for v in mounts) == 4
    assert sum(":/training/" in v for v in mounts) == 8
    assert not any("readout.npy" in v for v in mounts)
    assert f"{Path(probe.__file__).resolve()}:/worker.py:ro" in mounts
    assert f"{Path(source.__file__).resolve()}:/stardist_aligned_features.py:ro" in mounts
    members[-1]["input"] = "readout.npy"
    with pytest.raises(ValueError, match="mount"):
        probe.command(tmp_path, root, out, plan)


def test_signed_fifteen_bit_dump_must_agree_with_native_float(probe, tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    layer = {"index": 64, "vendor_tensor": "sample", "shape": [1, 2, 1, 2]}
    descriptor = {
        "output_datapath_bitwidth": [15],
        "output_scale": [[1, 2]],
        "output_datapath_radix": [[1, 2]],
    }
    file = tmp_path / "layer_sample_fx.bin"
    file.write_bytes(np.array([-16384, 16383, 0, 4], dtype="<i2").tobytes())
    (tmp_path / "layer_sample_output_size.csv").write_text("2,2,1,1")
    floats = tmp_path / "layer_sample_fl.txt"
    floats.write_text("-8192 8191.5 0 0.5")
    result = probe.save_tap(tmp_path, case, layer, descriptor)
    assert result["dtype"] == "<i2" and result["native_float_max_abs"] == 0
    assert result["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    floats.write_text("-8192 8191.5 0 0.25")
    with pytest.raises(ValueError, match="native float"):
        probe.save_tap(tmp_path, case, layer, descriptor)
    file.write_bytes(np.array([-16385, 16383, 0, 4], dtype="<i2").tobytes())
    with pytest.raises(ValueError, match="15-bit value"):
        probe.save_tap(tmp_path, case, layer, descriptor)


def test_interval_separates_unavoidable_clipping_from_local_disagreement(probe):
    prediction = np.array([[[[0, 128, 129, 3]]]], np.float32)
    captured = np.array([[[[0, 127, 127, 1]]]], np.float32)
    stats = {"scale_per_channel": [1], "radix_per_channel": [0], "bits": 8}
    delta = probe.interval(prediction, captured, stats)
    assert delta["outside_one_step_count"] == 2
    assert delta["unavoidable_over_one_step"] == 1
    assert delta["outside_one_step_in_range"] == delta["nearest_code_mismatches"] == 1
    signed_zero = prediction.copy()
    signed_zero.flat[0] = -0.0
    with pytest.raises(ValueError, match="Unmodified"):
        probe.exact_feature(signed_zero, prediction)


def test_first_drift_is_independent_of_head_and_instance_failure(probe):
    def row(k):
        return {
            "index": k,
            "activation": {"outside_one_step_count": 1},
            "interval": None if k == 42 else {"outside_one_step_count": int(k == 49)},
            "vs_unprojected_ancestor": {
                "checks": {"probability_max_abs": k != 47, "radial_mae_px": True},
                "nuclei": {"tp": int(k != 44), "reference": 1, "predicted": 1},
            },
        }

    result = probe.summarize([row(k) for k in (42, 44, 47, 49)])
    assert result["first_over_one_step"] == 42
    assert result["first_unmatched_instance"] == 44
    assert result["first_failed_limit"] == {"probability_max_abs": 47, "radial_mae_px": None}
    assert result["first_interval_over_one_step"] == 49


def test_onnx_suffix_uses_the_skip_and_decoder_input_together(probe):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h = onnx.helper

    def tensor(name):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])

    graph = h.make_graph(
        [
            h.make_node("Relu", ["x"], ["skip"]),
            h.make_node("Neg", ["skip"], ["decoder"]),
            h.make_node("Add", ["skip", "decoder"], ["merged"]),
            h.make_node("Identity", ["merged"], ["probability"]),
            h.make_node("Neg", ["merged"], ["distance"]),
        ],
        "skip",
        [tensor("x")],
        [tensor("probability"), tensor("distance")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    outputs = ["probability", "distance", "merged"]
    session, digest = probe.cut_session(
        onnx.shape_inference.infer_shapes(model), ["skip", "decoder"], outputs
    )
    assert len(digest) == 64
    heads = session.run(
        outputs,
        {
            "skip": np.array([3], np.float32),
            "decoder": np.array([-2], np.float32),
        },
    )
    np.testing.assert_array_equal(heads, [[1], [-1], [1]])
